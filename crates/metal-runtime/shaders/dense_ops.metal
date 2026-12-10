#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Dense BF16 GEMV / GEMM (Metal 3 portable + Metal 4 NAX fast path)
// ============================================================================

/// BF16 matrix-vector multiply: y[n] = dot(x[0..K], W[n, 0..K]) + bias[n] (optional).
/// Grid: (ceil(N / 4), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups = 4 rows/tg).
kernel void bf16_gemv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const bfloat* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;

    bool vec_aligned = ((k_dim & 3u) == 0u) &&
        ((((ulong)x | (ulong)w_row) & 7ul) == 0ul);
    if (vec_aligned) {
        uint k4 = k_dim / 4;
        for (uint i = tiisg; i < k4; i += 32) {
            uint base = i * 4;
            bfloat4 xb = *reinterpret_cast<device const bfloat4*>(x + base);
            bfloat4 wb = *reinterpret_cast<device const bfloat4*>(w_row + base);
            acc += dot(float4(xb), float4(wb));
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32) {
            acc = fma(float(x[i]), float(w_row[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        if (has_bias != 0) acc += float(bias[row]);
        y[row] = bfloat(acc);
    }
}

/// Portable Metal 3 BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (optional).
kernel void bf16_gemm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= m_dim || col >= n_dim) return;

    device const bfloat* x_row = x + (ulong)row * (ulong)k_dim;
    device const bfloat* w_row = w + (ulong)col * (ulong)k_dim;
    float acc = 0.0f;
    uint k4 = k_dim / 4;
    for (uint i = 0; i < k4; ++i) {
        uint b = i * 4;
        float4 xv = float4(float(x_row[b]), float(x_row[b + 1]), float(x_row[b + 2]), float(x_row[b + 3]));
        float4 wv = float4(float(w_row[b]), float(w_row[b + 1]), float(w_row[b + 2]), float(w_row[b + 3]));
        acc += dot(xv, wv);
    }
    for (uint i = k4 * 4; i < k_dim; ++i) {
        acc += float(x_row[i]) * float(w_row[i]);
    }
    if (has_bias != 0) acc += float(bias[col]);
    y[(ulong)row * (ulong)n_dim + (ulong)col] = bfloat(acc);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Tiled Metal 4 NAX BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`) using
/// `mpp::tensor_ops::matmul2d` for interior 32x32 tiles and boundary-safe edge fallback.
kernel void bf16_gemm_nax(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    if ((k_dim % BK) == 0) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gc < n_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) =
                        *reinterpret_cast<device const bfloat4*>(w + ulong(gc) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sC[BM * BN];
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN; idx += 128) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gr = row0 + r;
            uint gc = col0 + c;
            if (gr < m_dim && gc < n_dim) {
                float v = sC[idx];
                if (has_bias != 0) {
                    v += float(bias[gc]);
                }
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
            }
        }
        return;
    }

    uint sg_row = sgitg * 8;
    uint c = lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
            uint gc = col0 + r;
            sB[idx] = (gc < n_dim && gk < k_dim) ? w[ulong(gc) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col0 + c < n_dim) {
            for (uint k = 0; k < BK; ++k) {
                float bv = float(sB[c * BK + k]);
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; ++r) {
                    acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col0 + c < n_dim) {
        float bval = (has_bias != 0) ? float(bias[col0 + c]) : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < m_dim) {
                y[ulong(gr) * ulong(n_dim) + ulong(col0 + c)] = bfloat(acc[r] + bval);
            }
        }
    }
}
#endif

// ============================================================================
// MLX Affine Quantized QMV / QMM (4-bit and 8-bit, group_size in {32, 64, 128})
// ============================================================================

/// M == 1 8-bit MLX affine quantized matvec: y[n] = dot(x, dequant(W[n])) + bias[n].
/// Vectorized uchar4/bfloat4 loads + 4 rows/simdgroup (`NR = 4`, 16 rows/TG) reading `x` once.
/// Grid: (ceil(N / 16), 1, 1), Threadgroup: (128, 1, 1).
kernel void qmv_affine_8b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4 + sgitg) * 4;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim / group_size;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint r0 = row0;
    uint r1 = min(row0 + 1, n_dim - 1);
    uint r2 = min(row0 + 2, n_dim - 1);
    uint r3 = min(row0 + 3, n_dim - 1);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)k_dim;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)k_dim;
    device const uchar* w2_row = wq + (ulong)r2 * (ulong)k_dim;
    device const uchar* w3_row = wq + (ulong)r3 * (ulong)k_dim;

    device const bfloat* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bfloat* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bfloat* s2_row = scales + (ulong)r2 * (ulong)num_groups;
    device const bfloat* s3_row = scales + (ulong)r3 * (ulong)num_groups;

    device const bfloat* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bfloat* z1_row = zeros + (ulong)r1 * (ulong)num_groups;
    device const bfloat* z2_row = zeros + (ulong)r2 * (ulong)num_groups;
    device const bfloat* z3_row = zeros + (ulong)r3 * (ulong)num_groups;

    for (uint g = 0; g < num_groups; ++g) {
        float sc0 = float(s0_row[g]), zr0 = float(z0_row[g]);
        float sc1 = float(s1_row[g]), zr1 = float(z1_row[g]);
        float sc2 = float(s2_row[g]), zr2 = float(z2_row[g]);
        float sc3 = float(s3_row[g]), zr3 = float(z3_row[g]);
        uint k0 = g * group_size;
        if (group_size >= 64) {
            for (uint kk = tiisg * 4; kk < group_size; kk += 128) {
                uint idx = k0 + kk;
                float4 xv = float4(*reinterpret_cast<device const bfloat4*>(x + idx));
                float xsum = xv.x + xv.y + xv.z + xv.w;
                float4 q0 = float4(*reinterpret_cast<device const uchar4*>(w0_row + idx));
                float4 q1 = float4(*reinterpret_cast<device const uchar4*>(w1_row + idx));
                float4 q2 = float4(*reinterpret_cast<device const uchar4*>(w2_row + idx));
                float4 q3 = float4(*reinterpret_cast<device const uchar4*>(w3_row + idx));
                acc0 = fma(dot(xv, q0), sc0, fma(xsum, zr0, acc0));
                acc1 = fma(dot(xv, q1), sc1, fma(xsum, zr1, acc1));
                acc2 = fma(dot(xv, q2), sc2, fma(xsum, zr2, acc2));
                acc3 = fma(dot(xv, q3), sc3, fma(xsum, zr3, acc3));
            }
        } else {
            // group_size == 32: 1 element per lane
            uint idx = k0 + tiisg;
            float xv = float(x[idx]);
            acc0 = fma(xv, fma(float(w0_row[idx]), sc0, zr0), acc0);
            acc1 = fma(xv, fma(float(w1_row[idx]), sc1, zr1), acc1);
            acc2 = fma(xv, fma(float(w2_row[idx]), sc2, zr2), acc2);
            acc3 = fma(xv, fma(float(w3_row[idx]), sc3, zr3), acc3);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0) {
        if (has_bias != 0) {
            acc0 += float(bias[r0]);
            acc1 += float(bias[r1]);
            acc2 += float(bias[r2]);
            acc3 += float(bias[r3]);
        }
        y[row0] = bfloat(acc0);
        if (row0 + 1 < n_dim) y[row0 + 1] = bfloat(acc1);
        if (row0 + 2 < n_dim) y[row0 + 2] = bfloat(acc2);
        if (row0 + 3 < n_dim) y[row0 + 3] = bfloat(acc3);
    }
}

/// M == 1 4-bit MLX affine quantized matvec: y[n] = dot(x, dequant(W[n])) + bias[n].
/// Vectorized uint/bfloat4 loads + 4 rows/simdgroup (`NR = 4`, 16 rows/TG) reading `x` once.
/// Grid: (ceil(N / 16), 1, 1), Threadgroup: (128, 1, 1).
kernel void qmv_affine_4b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4 + sgitg) * 4;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;
    uint packed_group = group_size >> 1;

    uint r0 = row0;
    uint r1 = min(row0 + 1, n_dim - 1);
    uint r2 = min(row0 + 2, n_dim - 1);
    uint r3 = min(row0 + 3, n_dim - 1);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)packed_cols;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)packed_cols;
    device const uchar* w2_row = wq + (ulong)r2 * (ulong)packed_cols;
    device const uchar* w3_row = wq + (ulong)r3 * (ulong)packed_cols;

    device const bfloat* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bfloat* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bfloat* s2_row = scales + (ulong)r2 * (ulong)num_groups;
    device const bfloat* s3_row = scales + (ulong)r3 * (ulong)num_groups;

    device const bfloat* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bfloat* z1_row = zeros + (ulong)r1 * (ulong)num_groups;
    device const bfloat* z2_row = zeros + (ulong)r2 * (ulong)num_groups;
    device const bfloat* z3_row = zeros + (ulong)r3 * (ulong)num_groups;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint g = 0; g < num_groups; ++g) {
        float sc0 = float(s0_row[g]), zr0 = float(z0_row[g]);
        float sc1 = float(s1_row[g]), zr1 = float(z1_row[g]);
        float sc2 = float(s2_row[g]), zr2 = float(z2_row[g]);
        float sc3 = float(s3_row[g]), zr3 = float(z3_row[g]);
        uint p0 = g * packed_group;
        for (uint pp = tiisg; pp < packed_group; pp += 32) {
            uint p_idx = p0 + pp;
            uint k_idx = p_idx << 1;
            float x0 = float(x[k_idx]);
            float x1 = float(x[k_idx + 1]);
            float xsum = x0 + x1;
            uchar b0 = w0_row[p_idx];
            uchar b1 = w1_row[p_idx];
            uchar b2 = w2_row[p_idx];
            uchar b3 = w3_row[p_idx];
            acc0 = fma(fma(x0, float(b0 & 0xFu), x1 * float(b0 >> 4)), sc0, fma(xsum, zr0, acc0));
            acc1 = fma(fma(x0, float(b1 & 0xFu), x1 * float(b1 >> 4)), sc1, fma(xsum, zr1, acc1));
            acc2 = fma(fma(x0, float(b2 & 0xFu), x1 * float(b2 >> 4)), sc2, fma(xsum, zr2, acc2));
            acc3 = fma(fma(x0, float(b3 & 0xFu), x1 * float(b3 >> 4)), sc3, fma(xsum, zr3, acc3));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0) {
        if (has_bias != 0) {
            acc0 += float(bias[r0]);
            acc1 += float(bias[r1]);
            acc2 += float(bias[r2]);
            acc3 += float(bias[r3]);
        }
        y[row0] = bfloat(acc0);
        if (row0 + 1 < n_dim) y[row0 + 1] = bfloat(acc1);
        if (row0 + 2 < n_dim) y[row0 + 2] = bfloat(acc2);
        if (row0 + 3 < n_dim) y[row0 + 3] = bfloat(acc3);
    }
}

/// Portable Metal 3 8-bit MLX affine quantized GEMM.
kernel void qmm_affine_8b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= m_dim || col >= n_dim) return;

    uint num_groups = k_dim / group_size;
    device const bfloat* x_row = x + (ulong)row * (ulong)k_dim;
    device const uchar* w_row = wq + (ulong)col * (ulong)k_dim;
    device const bfloat* s_row = scales + (ulong)col * (ulong)num_groups;
    device const bfloat* z_row = zeros + (ulong)col * (ulong)num_groups;

    float acc = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
        float sc = float(s_row[g]);
        float zr = float(z_row[g]);
        uint k0 = g * group_size;
        for (uint kk = 0; kk < group_size; ++kk) {
            uint k = k0 + kk;
            acc = fma(float(x_row[k]), fma(float(w_row[k]), sc, zr), acc);
        }
    }
    if (has_bias != 0) acc += float(bias[col]);
    y[(ulong)row * (ulong)n_dim + (ulong)col] = bfloat(acc);
}

/// Portable Metal 3 4-bit MLX affine quantized GEMM.
kernel void qmm_affine_4b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= m_dim || col >= n_dim) return;

    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;
    uint packed_group = group_size >> 1;
    device const bfloat* x_row = x + (ulong)row * (ulong)k_dim;
    device const uchar* w_row = wq + (ulong)col * (ulong)packed_cols;
    device const bfloat* s_row = scales + (ulong)col * (ulong)num_groups;
    device const bfloat* z_row = zeros + (ulong)col * (ulong)num_groups;

    float acc = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
        float sc = float(s_row[g]);
        float zr = float(z_row[g]);
        uint p0 = g * packed_group;
        for (uint pp = 0; pp < packed_group; ++pp) {
            uchar bv = w_row[p0 + pp];
            uint k = (p0 + pp) << 1;
            acc = fma(float(x_row[k]), fma(float(bv & 0xFu), sc, zr), acc);
            acc = fma(float(x_row[k + 1]), fma(float(bv >> 4), sc, zr), acc);
        }
    }
    if (has_bias != 0) acc += float(bias[col]);
    y[(ulong)row * (ulong)n_dim + (ulong)col] = bfloat(acc);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX 8-bit affine quantized GEMM (32x32x32 tiles, dequantized into threadgroup BF16).
kernel void qmm_nax_8b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint num_groups = k_dim / group_size;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    if ((k_dim % BK) == 0) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            uint g = k0 / group_size;
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gc < n_dim) {
                    float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    uchar4 qv = *reinterpret_cast<device const uchar4*>(wq + ulong(gc) * ulong(k_dim) + ulong(k0 + c));
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(float4(
                        fma(float(qv.x), sc, zr),
                        fma(float(qv.y), sc, zr),
                        fma(float(qv.z), sc, zr),
                        fma(float(qv.w), sc, zr)
                    ));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sC[BM * BN];
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN; idx += 128) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gr = row0 + r;
            uint gc = col0 + c;
            if (gr < m_dim && gc < n_dim) {
                float v = sC[idx];
                if (has_bias != 0) v += float(bias[gc]);
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
            }
        }
        return;
    }

    // Boundary-safe fallback for trailing partial M/N tiles.
    uint sg_row = sgitg * 8;
    uint c = lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        uint g = k0 / group_size;
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
            uint gc = col0 + r;
            if (gc < n_dim && gk < k_dim) {
                float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                sB[idx] = bfloat(fma(float(wq[ulong(gc) * ulong(k_dim) + ulong(gk)]), sc, zr));
            } else {
                sB[idx] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col0 + c < n_dim) {
            for (uint k = 0; k < BK; ++k) {
                float bv = float(sB[c * BK + k]);
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; ++r) {
                    acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col0 + c < n_dim) {
        float bval = (has_bias != 0) ? float(bias[col0 + c]) : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < m_dim) {
                y[ulong(gr) * ulong(n_dim) + ulong(col0 + c)] = bfloat(acc[r] + bval);
            }
        }
    }
}

/// Metal 4 NAX 4-bit affine quantized GEMM (32x32x32 tiles).
kernel void qmm_nax_4b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    if ((k_dim % BK) == 0) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            uint g = k0 / group_size;
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gc < n_dim) {
                    float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    device const uchar* wp = wq + ulong(gc) * ulong(packed_cols) + ulong((k0 + c) >> 1);
                    uchar b0 = wp[0];
                    uchar b1 = wp[1];
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(float4(
                        fma(float(b0 & 0xFu), sc, zr),
                        fma(float(b0 >> 4), sc, zr),
                        fma(float(b1 & 0xFu), sc, zr),
                        fma(float(b1 >> 4), sc, zr)
                    ));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sC[BM * BN];
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN; idx += 128) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gr = row0 + r;
            uint gc = col0 + c;
            if (gr < m_dim && gc < n_dim) {
                float v = sC[idx];
                if (has_bias != 0) v += float(bias[gc]);
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
            }
        }
        return;
    }

    uint sg_row = sgitg * 8;
    uint c = lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        uint g = k0 / group_size;
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
            uint gc = col0 + r;
            if (gc < n_dim && gk < k_dim) {
                float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                uchar bv = wq[ulong(gc) * ulong(packed_cols) + ulong(gk >> 1)];
                uint q = ((gk & 1u) == 0u) ? uint(bv & 0xFu) : uint(bv >> 4);
                sB[idx] = bfloat(fma(float(q), sc, zr));
            } else {
                sB[idx] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col0 + c < n_dim) {
            for (uint k = 0; k < BK; ++k) {
                float bv = float(sB[c * BK + k]);
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; ++r) {
                    acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col0 + c < n_dim) {
        float bval = (has_bias != 0) ? float(bias[col0 + c]) : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < m_dim) {
                y[ulong(gr) * ulong(n_dim) + ulong(col0 + c)] = bfloat(acc[r] + bval);
            }
        }
    }
}
#endif

// ============================================================================
// Embedding Lookups (Dense BF16 + MLX Affine 8-bit / 4-bit)
// ============================================================================

kernel void embed_lookup_bf16(
    device const int* ids [[buffer(0)]],
    device const bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& embed_dim [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    float v = float(table[(ulong)id * (ulong)embed_dim + (ulong)col]) * scale;
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = bfloat(v);
}

kernel void embed_lookup_q8(
    device const int* ids [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& embed_dim [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint g = col / group_size;
    float sc = float(scales[(ulong)id * (ulong)num_groups + (ulong)g]);
    float zr = float(zeros[(ulong)id * (ulong)num_groups + (ulong)g]);
    uchar q = wq[(ulong)id * (ulong)embed_dim + (ulong)col];
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = bfloat(fma(float(q), sc, zr) * scale);
}

kernel void embed_lookup_q4(
    device const int* ids [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& embed_dim [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint packed_cols = embed_dim >> 1;
    uint g = col / group_size;
    float sc = float(scales[(ulong)id * (ulong)num_groups + (ulong)g]);
    float zr = float(zeros[(ulong)id * (ulong)num_groups + (ulong)g]);
    uchar bv = wq[(ulong)id * (ulong)packed_cols + (ulong)(col >> 1)];
    uint q = ((col & 1u) == 0u) ? uint(bv & 0xFu) : uint(bv >> 4);
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = bfloat(fma(float(q), sc, zr) * scale);
}

// ============================================================================
// Normalization, Activations, Elementwise, Layout & CFM Helpers
// ============================================================================

/// Per-row RMSNorm: y = weight * (x * rsqrt(mean(x^2) + eps)).
kernel void rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& d_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float partial[8];
    uint sg = tid / 32;
    uint lane = tid % 32;

    device const bfloat* xr = x + (ulong)row * (ulong)d_dim;
    device bfloat* yr = y + (ulong)row * (ulong)d_dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = float(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) partial[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31) / 32;
    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrt(total / float(d_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];

    for (uint i = tid; i < d_dim; i += tg_size) {
        yr[i] = bfloat(float(weight[i]) * (float(xr[i]) * inv_rms));
    }
}

kernel void swiglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = float(gate[gid]);
    // Clamp negative exponent input so exp(-g) never overflows to +inf under -ffast-math.
    float s = (g >= -80.0f) ? (g / (1.0f + precise::exp(-g))) : 0.0f;
    out[gid] = bfloat(s * float(up[gid]));
}

kernel void silu_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = float(x[gid]);
    float s = (v >= -80.0f) ? (v / (1.0f + precise::exp(-v))) : 0.0f;
    out[gid] = bfloat(s);
}

/// Finite Scalar Quantization nonlinearity: round(tanh(x) * scale) / scale.
kernel void fsq_tanh_round_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    // Clamp to [-20, 20] before tanh: tanh(+-20) == +-1.0f in IEEE FP32, avoiding inf/inf = NaN
    // under -ffast-math when |x| > 44.36.
    float v = clamp(float(x[gid]), -20.0f, 20.0f);
    float h = precise::tanh(v);
    float q = rint(h * scale) / scale;
    out[gid] = bfloat(q);
}

kernel void add_scaled_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bfloat(fma(scale, float(b[gid]), float(a[gid])));
}

/// Row-wise masked blend: dst[r, c] = mask_a[r] * a[r, c] + mask_b[r] * b[r, c].
kernel void masked_blend_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const float* mask_a [[buffer(2)]],
    device const float* mask_b [[buffer(3)]],
    device bfloat* dst [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cols || gid.y >= rows) return;
    ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;
    float va = float(a[idx]) * mask_a[gid.y];
    float vb = float(b[idx]) * mask_b[gid.y];
    dst[idx] = bfloat(va + vb);
}

/// Row-wise mask scale: dst[r, c] = mask[r] * a[r, c].
kernel void mask_rows_bf16(
    device const bfloat* a [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cols || gid.y >= rows) return;
    ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;
    dst[idx] = bfloat(float(a[idx]) * mask[gid.y]);
}

/// Concatenates A[rows, d1] and B[rows, d2] along the last dimension -> dst[rows, d1 + d2].
kernel void concat_last_dim_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& d1 [[buffer(4)]],
    constant uint& d2 [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint total = d1 + d2;
    if (gid.x >= total || gid.y >= rows) return;
    ulong dst_idx = (ulong)gid.y * (ulong)total + (ulong)gid.x;
    if (gid.x < d1) {
        dst[dst_idx] = a[(ulong)gid.y * (ulong)d1 + (ulong)gid.x];
    } else {
        dst[dst_idx] = b[(ulong)gid.y * (ulong)d2 + (ulong)(gid.x - d1)];
    }
}

/// Prepends `cls[H]` token to each of `B` sequences of `P` tokens: `[B, P, H] -> [B, P+1, H]`.
kernel void prepend_cls_token_bf16(
    device const bfloat* cls_tok [[buffer(0)]],
    device const bfloat* body [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& body_len [[buffer(4)]],
    constant uint& hidden [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint pos = gid.y;
    uint b = gid.z;
    uint out_len = body_len + 1;
    if (h >= hidden || pos >= out_len || b >= batch) return;
    ulong out_idx = ((ulong)b * (ulong)out_len + (ulong)pos) * (ulong)hidden + (ulong)h;
    if (pos == 0) {
        dst[out_idx] = cls_tok[h];
    } else {
        ulong in_idx = ((ulong)b * (ulong)body_len + (ulong)(pos - 1)) * (ulong)hidden + (ulong)h;
        dst[out_idx] = body[in_idx];
    }
}

/// Extracts position `pos_idx` from each batch item: `[B, L, H] -> [B, H]`.
kernel void gather_seq_pos_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    constant uint& pos_idx [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= hidden || b >= batch) return;
    dst[(ulong)b * (ulong)hidden + (ulong)h] =
        src[((ulong)b * (ulong)seq_len + (ulong)pos_idx) * (ulong)hidden + (ulong)h];
}

/// Casts F32 to BF16.
kernel void f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bfloat(src[gid]);
}

/// Casts BF16 to F32.
kernel void bf16_to_f32(
    device const bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = float(src[gid]);
}

/// Transposes `[B, D1, D2]` -> `[B, D2, D1]` in BF16.
kernel void transpose_3d_12_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& d1 [[buffer(3)]],
    constant uint& d2 [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint i = gid.y;
    uint b = gid.z;
    if (j >= d2 || i >= d1 || b >= batch) return;
    ulong src_idx = ((ulong)b * (ulong)d1 + (ulong)i) * (ulong)d2 + (ulong)j;
    ulong dst_idx = ((ulong)b * (ulong)d2 + (ulong)j) * (ulong)d1 + (ulong)i;
    dst[dst_idx] = src[src_idx];
}

/// F32 Euler step: `x[i] = x[i] - dt * v[i]`.
kernel void f32_euler_step(
    device float* x [[buffer(0)]],
    device const float* v [[buffer(1)]],
    constant float& dt [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    x[gid] = fma(-dt, v[gid], x[gid]);
}

/// F32 CFG-Zero* (or standard CFG) + Euler step fused into a single pass per batch item.
/// `pos` and `neg` are `[B, count_per_batch]` in BF16 (directly from DiT out_proj).
/// `x` is `[B, count_per_batch]` in F32, updated in-place: `x -= dt * guided`.
/// Grid: (B, 1, 1), Threadgroup: (256, 1, 1).
kernel void cfm_cfg_euler_step(
    device float* x [[buffer(0)]],
    device const bfloat* pos [[buffer(1)]],
    device const bfloat* neg [[buffer(2)]],
    constant uint& count_per_batch [[buffer(3)]],
    constant float& cfg_value [[buffer(4)]],
    constant float& dt [[buffer(5)]],
    constant uint& use_cfg_zero_star [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float p_dot[8];
    threadgroup float p_sq[8];

    device float* xb = x + (ulong)b * (ulong)count_per_batch;
    device const bfloat* pb = pos + (ulong)b * (ulong)count_per_batch;
    device const bfloat* nb = neg + (ulong)b * (ulong)count_per_batch;

    float st_star = 1.0f;
    if (use_cfg_zero_star != 0) {
        float d = 0.0f;
        float sq = 0.0f;
        for (uint i = tid; i < count_per_batch; i += tg_size) {
            float pv = float(pb[i]);
            float nv = float(nb[i]);
            d = fma(pv, nv, d);
            sq = fma(nv, nv, sq);
        }
        d = simd_sum(d);
        sq = simd_sum(sq);
        uint sg = tid / 32;
        uint lane = tid % 32;
        if (lane == 0) {
            p_dot[sg] = d;
            p_sq[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint num_sg = (tg_size + 31) / 32;
        if (tid == 0) {
            float tot_d = 0.0f;
            float tot_sq = 0.0f;
            for (uint s = 0; s < num_sg; ++s) {
                tot_d += p_dot[s];
                tot_sq += p_sq[s];
            }
            p_dot[0] = tot_d / (tot_sq + 1e-8f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        st_star = p_dot[0];
    }

    for (uint i = tid; i < count_per_batch; i += tg_size) {
        float pv = float(pb[i]);
        float nv = float(nb[i]) * st_star;
        float guided = fma(cfg_value, pv - nv, nv);
        xb[i] = fma(-dt, guided, xb[i]);
    }
}

/// Assembles `LocDiT V2` input sequence `[B, num_mu + 1 + prefix_len + x_len, H]` in BF16:
/// - For `b == 0` (positive / single branch): `[mu[0..num_mu], t_comb, cond[0..prefix], x[0..x_len]]`
/// - For `b == 1` (CFG negative branch):      `[0..0,          t_comb, cond[0..prefix], x[0..x_len]]`
/// Grid: `(H, total_seq, B)`.
kernel void assemble_dit_tokens_bf16(
    device const bfloat* mu [[buffer(0)]],
    device const bfloat* t_comb [[buffer(1)]],
    device const bfloat* cond_proj [[buffer(2)]],
    device const bfloat* x_proj [[buffer(3)]],
    device bfloat* dst [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& num_mu [[buffer(6)]],
    constant uint& prefix_len [[buffer(7)]],
    constant uint& x_len [[buffer(8)]],
    constant uint& hidden [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint pos = gid.y;
    uint b = gid.z;
    uint total = num_mu + 1 + prefix_len + x_len;
    if (h >= hidden || pos >= total || b >= batch) return;

    ulong out_idx = ((ulong)b * (ulong)total + (ulong)pos) * (ulong)hidden + (ulong)h;
    if (pos < num_mu) {
        dst[out_idx] = (b == 0) ? mu[(ulong)pos * (ulong)hidden + (ulong)h] : bfloat(0.0f);
    } else if (pos == num_mu) {
        dst[out_idx] = t_comb[h];
    } else if (pos < num_mu + 1 + prefix_len) {
        uint p = pos - (num_mu + 1);
        dst[out_idx] = cond_proj[(ulong)p * (ulong)hidden + (ulong)h];
    } else {
        uint p = pos - (num_mu + 1 + prefix_len);
        dst[out_idx] = x_proj[(ulong)p * (ulong)hidden + (ulong)h];
    }
}

/// Slices trailing positions `[start_pos .. start_pos + take_len)` from each batch item of
/// `src[B, seq_len, H]` -> `dst[B, take_len, H]`.
/// Grid: `(H, take_len, B)`.
kernel void slice_seq_tail_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& start_pos [[buffer(4)]],
    constant uint& take_len [[buffer(5)]],
    constant uint& hidden [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint p = gid.y;
    uint b = gid.z;
    if (h >= hidden || p >= take_len || b >= batch) return;
    ulong src_idx = ((ulong)b * (ulong)seq_len + (ulong)(start_pos + p)) * (ulong)hidden + (ulong)h;
    ulong dst_idx = ((ulong)b * (ulong)take_len + (ulong)p) * (ulong)hidden + (ulong)h;
    dst[dst_idx] = src[src_idx];
}

//! Core `objc2-metal` wrappers: [`MetalContext`], [`MetalResidencySet`], [`MetalBuffer`],
//! [`BufferSlice`], [`ScratchArena`], and single-command-buffer [`CommandBatch`].

use std::{
    collections::HashMap,
    ffi::c_void,
    ptr::NonNull,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use dispatch2::DispatchData;
use half::{bf16, f16};
use objc2::{rc::Retained, runtime::ProtocolObject, sel};
use objc2_foundation::{NSObjectProtocol, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResidencySet, MTLResidencySetDescriptor, MTLResource, MTLResourceOptions,
    MTLSize,
};

use crate::{
    EMBEDDED_METALLIB_METAL2, EMBEDDED_METALLIB_METAL3, EMBEDDED_METALLIB_METAL4, MetalError,
};

/// Active embedded AOT Metal shader tier selected at runtime for the host GPU and macOS version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetalTier {
    /// Metal 4.0 NAX tensor matmul fast path (Apple M5+, macOS 26.0+).
    Metal4Nax,
    /// Metal 3.1 native `bfloat` + `simdgroup_matrix` acceleration (Apple M1–M5, macOS 14.0+).
    Metal3,
    /// Metal 2.4 software BF16 + `simdgroup_matrix` compatibility path (Apple M1–M5, macOS 12.0+).
    Metal2Compat,
}

impl MetalTier {
    /// Human-readable description of the active shader tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal4Nax => "Metal 4 NAX",
            Self::Metal3 => "Metal 3.1 (simdgroup_matrix + native BF16)",
            Self::Metal2Compat => "Metal 2.4 (macOS 12/13 compat + simdgroup_matrix)",
        }
    }
}

impl std::fmt::Display for MetalTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for f32 {}
    impl Sealed for half::bf16 {}
    impl Sealed for half::f16 {}
}

/// Sealed marker trait for plain-old-data GPU element types that have no uninitialized padding
/// bytes and accept any bit pattern safely.
pub trait PodElement: sealed::Sealed + Copy + Default + 'static {}

impl PodElement for u8 {}
impl PodElement for u16 {}
impl PodElement for u32 {}
impl PodElement for u64 {}
impl PodElement for i32 {}
impl PodElement for i64 {}
impl PodElement for f32 {}
impl PodElement for bf16 {}
impl PodElement for f16 {}

struct LoadedLibrary {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    bytes: usize,
    tier: MetalTier,
}

/// Shared Metal GPU device, command queue, embedded AOT shader library, and pipeline cache.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipelines: Mutex<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    metallib_bytes: usize,
    tier: MetalTier,
    supports_nax: bool,
    supports_residency_sets: bool,
}

impl std::fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.device_name())
            .field("tier", &self.tier)
            .field("metallib_kb", &(self.metallib_bytes / 1024))
            .field("supports_nax", &self.supports_nax)
            .field("supports_residency_sets", &self.supports_residency_sets)
            .finish()
    }
}

// SAFETY: MTLDevice, MTLCommandQueue, and MTLLibrary are thread-safe Apple Metal protocol objects.
unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    /// Initializes the default Apple Silicon Metal GPU device and loads the best compatible
    /// embedded `.metallib`:
    /// 1. Metal 4.0 NAX on M5+/macOS 26.0+
    /// 2. Metal 3.1 (`simdgroup_matrix` + native BF16) on M1–M5 / macOS 14.0+
    /// 3. Metal 2.4 (`simdgroup_matrix` + software BF16) on M1–M5 / macOS 12.0–13.x
    ///
    /// Honors an optional `VOXCPM_METAL_TIER` environment override (`metal4`, `metal3`, `metal2`)
    /// for diagnostics and cross-tier benchmarking.
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new() -> Result<Self, MetalError> {
        let max_tier = match std::env::var("VOXCPM_METAL_TIER")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("metal3" | "3") => MetalTier::Metal3,
            Some("metal2" | "2") => MetalTier::Metal2Compat,
            _ => MetalTier::Metal4Nax,
        };
        Self::new_with_max_tier(max_tier)
    }

    /// Initializes the default Metal GPU device forcing the portable Metal 3.1 shader library
    /// (falling back to Metal 2.4 on macOS 12–13).
    ///
    /// Primarily useful for regression-testing the Metal 3 code paths on M5+ hosts.
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new_metal3() -> Result<Self, MetalError> {
        Self::new_with_max_tier(MetalTier::Metal3)
    }

    /// Initializes the default Metal GPU device forcing the Metal 2.4 compatibility shader library
    /// (`macOS 12.0+` deployment target, software BF16 + `simdgroup_matrix`).
    ///
    /// Primarily useful for regression-testing older-macOS compatibility on newer hosts.
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new_metal2() -> Result<Self, MetalError> {
        Self::new_with_max_tier(MetalTier::Metal2Compat)
    }

    fn new_with_max_tier(max_tier: MetalTier) -> Result<Self, MetalError> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| MetalError::Init("failed to create MTLCommandQueue".to_owned()))?;

        let name = device.name().to_string();
        let prefer_metal4 =
            max_tier == MetalTier::Metal4Nax && (name.contains("M5") || name.contains("M6"));
        let allow_metal3 = max_tier != MetalTier::Metal2Compat;

        let loaded = Self::load_compatible_library(&device, prefer_metal4, allow_metal3)?;

        let has_nax_fn = loaded
            .library
            .newFunctionWithName(&NSString::from_str("bf16_gemm_nax"))
            .is_some();
        let supports_nax = loaded.tier == MetalTier::Metal4Nax && has_nax_fn;

        // `MTLResidencySet` was introduced in macOS 15.0; gate dynamically so macOS 12.0+ works.
        let supports_residency_sets = device
            .respondsToSelector(sel!(newResidencySetWithDescriptor:error:))
            && queue.respondsToSelector(sel!(addResidencySet:));

        Ok(Self {
            device,
            queue,
            library: loaded.library,
            pipelines: Mutex::new(HashMap::new()),
            metallib_bytes: loaded.bytes,
            tier: loaded.tier,
            supports_nax,
            supports_residency_sets,
        })
    }

    fn load_compatible_library(
        device: &ProtocolObject<dyn MTLDevice>,
        prefer_metal4: bool,
        allow_metal3: bool,
    ) -> Result<LoadedLibrary, MetalError> {
        if prefer_metal4 && let Some(m4_bytes) = EMBEDDED_METALLIB_METAL4 {
            let data = DispatchData::from_bytes(m4_bytes);
            if let Ok(library) = device.newLibraryWithData_error(&data) {
                return Ok(LoadedLibrary {
                    library,
                    bytes: m4_bytes.len(),
                    tier: MetalTier::Metal4Nax,
                });
            }
        }
        let mut m3_err: Option<String> = None;
        if allow_metal3 {
            let data = DispatchData::from_bytes(EMBEDDED_METALLIB_METAL3);
            match device.newLibraryWithData_error(&data) {
                Ok(library) => {
                    return Ok(LoadedLibrary {
                        library,
                        bytes: EMBEDDED_METALLIB_METAL3.len(),
                        tier: MetalTier::Metal3,
                    });
                }
                Err(e) => m3_err = Some(e.to_string()),
            }
        }
        let data = DispatchData::from_bytes(EMBEDDED_METALLIB_METAL2);
        let library = device.newLibraryWithData_error(&data).map_err(|e| {
            let m3_detail = m3_err
                .map(|msg| format!(" (Metal 3 error: {msg})"))
                .unwrap_or_default();
            MetalError::Init(format!(
                "failed to load embedded Metal 2.4 compatibility metallib: {e}{m3_detail}"
            ))
        })?;
        Ok(LoadedLibrary {
            library,
            bytes: EMBEDDED_METALLIB_METAL2.len(),
            tier: MetalTier::Metal2Compat,
        })
    }

    /// Active embedded AOT Metal shader tier.
    #[must_use]
    pub const fn tier(&self) -> MetalTier {
        self.tier
    }

    /// Human-readable GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Recommended maximum GPU working set in MiB.
    #[must_use]
    pub fn recommended_max_working_set_mib(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize() / (1024 * 1024)
    }

    /// Current GPU allocated bytes reported by `MTLDevice::currentAllocatedSize`.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    /// Embedded AOT `.metallib` size in KiB.
    #[must_use]
    pub const fn aot_metallib_kb(&self) -> usize {
        self.metallib_bytes / 1024
    }

    /// Whether Metal 4 NAX tensor matmul acceleration is active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.supports_nax
    }

    /// Whether `MTLResidencySet` (macOS 15+) is available on this host.
    #[must_use]
    pub const fn supports_residency_sets(&self) -> bool {
        self.supports_residency_sets
    }

    /// Allocates a unified-memory `MTLBuffer` (`StorageModeShared`) of at least `byte_len` bytes
    /// (minimum 16 bytes, zero-initialized by Metal).
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<MetalBuffer, MetalError> {
        let size = byte_len.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| MetalError::Init(format!("failed to allocate {size}-byte MTLBuffer")))?;
        Ok(MetalBuffer {
            raw,
            byte_len: size,
        })
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `bytes`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] or [`MetalError::Shape`] if allocation or write fails.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<MetalBuffer, MetalError> {
        let mut buf = self.alloc_buffer(bytes.len())?;
        if !bytes.is_empty() {
            buf.write_bytes(0, bytes)?;
        }
        Ok(buf)
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `slice` of [`PodElement`].
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] or [`MetalError::Shape`] if allocation or write fails.
    pub fn buffer_from_slice<T: PodElement>(&self, slice: &[T]) -> Result<MetalBuffer, MetalError> {
        let byte_len = std::mem::size_of_val(slice);
        let mut buf = self.alloc_buffer(byte_len)?;
        if byte_len > 0 {
            // SAFETY: `T: PodElement` has no uninitialized padding bytes.
            let src = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) };
            buf.write_bytes(0, src)?;
        }
        Ok(buf)
    }

    /// Creates a new [`MetalResidencySet`].
    ///
    /// On macOS 14.x where `MTLResidencySet` is unavailable, gracefully degrades to a byte-tracking
    /// handle while keeping buffers resident via `StorageModeShared`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if descriptor/set creation fails on a supported host.
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        if !self.supports_residency_sets {
            return Ok(MetalResidencySet {
                set: None,
                requested: AtomicBool::new(false),
                total_bytes: 0,
            });
        }
        let desc = MTLResidencySetDescriptor::new();
        unsafe {
            desc.setInitialCapacity(initial_capacity.max(16));
        }
        let set = self
            .device
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|e| MetalError::Init(format!("failed to create MTLResidencySet: {e}")))?;
        Ok(MetalResidencySet {
            set: Some(set),
            requested: AtomicBool::new(false),
            total_bytes: 0,
        })
    }

    /// Attaches a committed [`MetalResidencySet`] to the command queue.
    pub fn attach_residency_set(&self, residency: &MetalResidencySet) {
        if let Some(set) = &residency.set {
            self.queue.addResidencySet(set);
        }
    }

    /// Detaches a [`MetalResidencySet`] from the command queue.
    pub fn detach_residency_set(&self, residency: &MetalResidencySet) {
        if let Some(set) = &residency.set {
            self.queue.removeResidencySet(set);
        }
    }

    /// Compiles/retrieves a cached `MTLComputePipelineState` for `name`.
    ///
    /// # Errors
    /// Returns [`MetalError::MissingKernel`] or [`MetalError::Init`].
    pub fn pipeline(
        &self,
        name: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
        let mut guard = self
            .pipelines
            .lock()
            .map_err(|_| MetalError::Init("pipeline mutex poisoned".to_owned()))?;
        if let Some(p) = guard.get(name) {
            return Ok(p.clone());
        }
        let func = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| MetalError::MissingKernel(name.to_owned()))?;
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| MetalError::Init(format!("pipeline compile failed for '{name}': {e}")))?;
        guard.insert(name.to_owned(), pso.clone());
        Ok(pso)
    }

    /// Starts a new [`CommandBatch`] encoding multiple compute dispatches into one
    /// `MTLCommandBuffer`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if command buffer or encoder creation fails.
    pub fn begin_batch(&self) -> Result<CommandBatch, MetalError> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| MetalError::Init("failed to create MTLCommandBuffer".to_owned()))?;
        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
            MetalError::Init("failed to create MTLComputeCommandEncoder".to_owned())
        })?;
        Ok(CommandBatch {
            cmd,
            enc,
            ended: false,
        })
    }
}

/// Unified-memory Metal buffer wrapper with bounds-checked typed read/write helpers.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    byte_len: usize,
}

impl std::fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

// SAFETY: `MTLBuffer` with `StorageModeShared` is safe to send/share across threads when callers
// synchronize GPU command buffer completion before CPU reads/writes.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    /// Total allocated size in bytes.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns a [`BufferSlice`] spanning the entire buffer.
    #[must_use]
    pub const fn as_slice(&self) -> BufferSlice<'_> {
        BufferSlice::whole(self)
    }

    /// Exposes the raw `MTLBuffer` protocol reference inside this crate.
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    /// Exposes a mutable byte slice over `[0..byte_len]` for zero-copy `pread` inside this crate.
    pub(crate) fn as_mut_bytes(&mut self) -> &mut [u8] {
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `&mut self` guarantees exclusive CPU access; `raw` owns `self.byte_len` bytes.
        unsafe { std::slice::from_raw_parts_mut(ptr, self.byte_len) }
    }

    /// Zero-fills `len` bytes starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `byte_offset + len > self.byte_len`.
    pub fn zero_range(&mut self, byte_offset: usize, len: usize) -> Result<(), MetalError> {
        let end = byte_offset
            .checked_add(len)
            .ok_or_else(|| MetalError::Shape("zero_range offset overflow".to_owned()))?;
        if end > self.byte_len {
            return Err(MetalError::Shape(format!(
                "zero_range out of bounds: offset={byte_offset} len={len} capacity={}",
                self.byte_len
            )));
        }
        if len > 0 {
            let ptr = self.raw.contents().as_ptr().cast::<u8>();
            // SAFETY: `&mut self` guarantees exclusive CPU access and bounds are verified above.
            unsafe {
                std::ptr::write_bytes(ptr.add(byte_offset), 0, len);
            }
        }
        Ok(())
    }

    /// Writes `data` at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `byte_offset + data.len() > byte_len`.
    pub fn write_bytes(&mut self, byte_offset: usize, data: &[u8]) -> Result<(), MetalError> {
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| MetalError::Shape("write_bytes offset overflow".to_owned()))?;
        if end > self.byte_len {
            return Err(MetalError::Shape(format!(
                "write out of bounds: offset={byte_offset} len={} capacity={}",
                data.len(),
                self.byte_len
            )));
        }
        if !data.is_empty() {
            let ptr = self.raw.contents().as_ptr().cast::<u8>();
            // SAFETY: `&mut self` guarantees exclusive CPU access; `data` and `self` do not alias.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(byte_offset), data.len());
            }
        }
        Ok(())
    }

    /// Copies `byte_len` bytes from `src` at `src_offset` into `self` at `dst_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn copy_from(
        &mut self,
        dst_offset: usize,
        src: &MetalBuffer,
        src_offset: usize,
        byte_len: usize,
    ) -> Result<(), MetalError> {
        let dst_end = dst_offset
            .checked_add(byte_len)
            .ok_or_else(|| MetalError::Shape("copy_from dst overflow".to_owned()))?;
        let src_end = src_offset
            .checked_add(byte_len)
            .ok_or_else(|| MetalError::Shape("copy_from src overflow".to_owned()))?;
        if dst_end > self.byte_len || src_end > src.byte_len {
            return Err(MetalError::Shape(format!(
                "copy_from out of bounds: dst={dst_offset}+{byte_len}/{} \
                 src={src_offset}+{byte_len}/{}",
                self.byte_len, src.byte_len
            )));
        }
        if byte_len > 0 {
            let dst_ptr = self.raw.contents().as_ptr().cast::<u8>();
            let src_ptr = src.raw.contents().as_ptr().cast::<u8>();
            // SAFETY: `&mut self` prevents aliasing with `src`; bounds are verified above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(src_offset),
                    dst_ptr.add(dst_offset),
                    byte_len,
                );
            }
        }
        Ok(())
    }

    /// Reads `count` elements of [`PodElement`] `T` into a new `Vec<T>` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn read_vec<T: PodElement>(
        &self,
        byte_offset: usize,
        count: usize,
    ) -> Result<Vec<T>, MetalError> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::Shape("read_vec size overflow".to_owned()))?;
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| MetalError::Shape("read_vec offset overflow".to_owned()))?;
        if end > self.byte_len {
            return Err(MetalError::Shape(format!(
                "read out of bounds: offset={byte_offset} bytes={bytes} capacity={}",
                self.byte_len
            )));
        }
        let mut out = vec![T::default(); count];
        if bytes > 0 {
            let ptr = self.raw.contents().as_ptr().cast::<u8>();
            // SAFETY: Bounds verified above; `T: PodElement` accepts any bit pattern.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ptr.add(byte_offset),
                    out.as_mut_ptr().cast::<u8>(),
                    bytes,
                );
            }
        }
        Ok(out)
    }

    /// Writes a typed slice of [`PodElement`] `T` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn write_slice<T: PodElement>(
        &mut self,
        byte_offset: usize,
        slice: &[T],
    ) -> Result<(), MetalError> {
        let bytes = std::mem::size_of_val(slice);
        // SAFETY: `T: PodElement` has no uninitialized padding bytes.
        let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), bytes) };
        self.write_bytes(byte_offset, raw)
    }
}

/// Manages GPU residency (`MTLResidencySet`) for persistent model weights and static KV caches.
pub struct MetalResidencySet {
    set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    requested: AtomicBool,
    total_bytes: u64,
}

impl std::fmt::Debug for MetalResidencySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalResidencySet")
            .field("active", &self.set.is_some())
            .field("total_mib", &(self.total_bytes / (1024 * 1024)))
            .finish()
    }
}

unsafe impl Send for MetalResidencySet {}
unsafe impl Sync for MetalResidencySet {}

impl Drop for MetalResidencySet {
    fn drop(&mut self) {
        if *self.requested.get_mut()
            && let Some(set) = &self.set
        {
            set.endResidency();
        }
    }
}

impl MetalResidencySet {
    /// Adds `buf` to the residency set.
    pub fn add_buffer(&mut self, buf: &MetalBuffer) {
        if let Some(set) = &self.set {
            let res: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(buf.raw());
            let alloc: &ProtocolObject<dyn objc2_metal::MTLAllocation> =
                ProtocolObject::from_ref(res);
            set.addAllocation(alloc);
        }
        self.total_bytes = self.total_bytes.saturating_add(buf.byte_len() as u64);
    }

    /// Commits residency and requests GPU pages.
    pub fn commit(&self) {
        if let Some(set) = &self.set {
            set.commit();
            set.requestResidency();
            self.requested.store(true, Ordering::Release);
        }
    }

    /// Releases GPU residency for this set (also called automatically on drop).
    pub fn end_residency(&self) {
        if self.requested.swap(false, Ordering::AcqRel)
            && let Some(set) = &self.set
        {
            set.endResidency();
        }
    }

    /// Total resident bytes tracked in this set.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Total resident MiB tracked in this set.
    #[must_use]
    pub const fn total_mib(&self) -> u64 {
        self.total_bytes / (1024 * 1024)
    }
}

/// A bounds-validated borrowed view (`buffer`, `offset`, `len`) into a [`ScratchArena`] or
/// standalone [`MetalBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct BufferSlice<'a> {
    buffer: &'a MetalBuffer,
    offset: usize,
    len: usize,
}

impl<'a> BufferSlice<'a> {
    /// Wraps an entire [`MetalBuffer`] at offset 0.
    #[must_use]
    pub const fn whole(buffer: &'a MetalBuffer) -> Self {
        Self {
            buffer,
            offset: 0,
            len: buffer.byte_len(),
        }
    }

    /// Underlying [`MetalBuffer`].
    #[must_use]
    pub const fn buffer(&self) -> &'a MetalBuffer {
        self.buffer
    }

    /// Byte offset inside the backing buffer.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Logical byte length of this slice.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this slice has zero byte length.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Creates a bounds-checked sub-slice starting at `rel_offset` with length `len`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if the requested range exceeds `self.len`.
    pub fn subslice(&self, rel_offset: usize, len: usize) -> Result<Self, MetalError> {
        let end = rel_offset
            .checked_add(len)
            .ok_or_else(|| MetalError::Shape("subslice overflow".to_owned()))?;
        if end > self.len {
            return Err(MetalError::Shape(format!(
                "subslice out of bounds: rel_offset={rel_offset} len={len} parent_len={}",
                self.len
            )));
        }
        let abs_offset = self
            .offset
            .checked_add(rel_offset)
            .ok_or_else(|| MetalError::Shape("subslice abs offset overflow".to_owned()))?;
        Ok(Self {
            buffer: self.buffer,
            offset: abs_offset,
            len,
        })
    }

    /// Reads `count` elements of [`PodElement`] `T` from this slice starting at relative byte
    /// offset 0.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn read_vec<T: PodElement>(&self, count: usize) -> Result<Vec<T>, MetalError> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::Shape("slice read_vec size overflow".to_owned()))?;
        if bytes > self.len {
            return Err(MetalError::Shape(format!(
                "slice read_vec out of bounds: need {bytes} bytes, slice has {} bytes",
                self.len
            )));
        }
        self.buffer.read_vec(self.offset, count)
    }
}

/// Pre-allocated bump-reset scratch arena inside a single `MTLBuffer` (zero runtime allocations).
///
/// Uses an interior atomic bump cursor with CAS synchronization so multiple [`BufferSlice`] views
/// into the same fixed backing buffer can coexist cleanly across nested layer dispatches without
/// reallocating.
#[derive(Debug)]
pub struct ScratchArena {
    buf: MetalBuffer,
    cursor: AtomicUsize,
}

impl ScratchArena {
    /// Allocates a static GPU scratch arena of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn new(ctx: &MetalContext, byte_len: usize) -> Result<Self, MetalError> {
        Ok(Self {
            buf: ctx.alloc_buffer(byte_len)?,
            cursor: AtomicUsize::new(0),
        })
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&self) {
        self.cursor.store(0, Ordering::Release);
    }

    /// Current cursor offset (for scoped save/restore).
    #[must_use]
    pub fn mark(&self) -> usize {
        self.cursor.load(Ordering::Acquire)
    }

    /// Restores the bump cursor to a previously saved mark.
    pub fn restore(&self, mark: usize) {
        self.cursor.store(mark, Ordering::Release);
    }

    /// Allocates a 256-byte-aligned region of `byte_len` bytes and returns its byte offset.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if the arena capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> Result<usize, MetalError> {
        let mut aligned_out = 0usize;
        let alloc_size = byte_len.max(16);
        let cap = self.buf.byte_len();
        self.cursor
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let aligned = cur.checked_add(255)? & !255;
                let end = aligned.checked_add(alloc_size)?;
                if end > cap {
                    return None;
                }
                aligned_out = aligned;
                Some(end)
            })
            .map_err(|cur| {
                MetalError::Shape(format!(
                    "ScratchArena overflow: cursor={cur} req={byte_len} capacity={cap} bytes"
                ))
            })?;
        Ok(aligned_out)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] of `byte_len` bytes directly from the arena.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if the arena capacity would be exceeded.
    pub fn alloc_slice(&self, byte_len: usize) -> Result<BufferSlice<'_>, MetalError> {
        let offset = self.alloc(byte_len)?;
        Ok(BufferSlice {
            buffer: &self.buf,
            offset,
            len: byte_len,
        })
    }

    /// Builds a [`BufferSlice`] for a previously allocated `(offset, byte_len)` pair.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if out of bounds.
    pub fn slice(&self, offset: usize, byte_len: usize) -> Result<BufferSlice<'_>, MetalError> {
        BufferSlice::whole(&self.buf).subslice(offset, byte_len)
    }

    /// Returns the underlying buffer.
    #[must_use]
    pub const fn buffer(&self) -> &MetalBuffer {
        &self.buf
    }

    /// Total byte capacity of the arena.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buf.byte_len()
    }
}

/// Encodes many compute dispatches into a single `MTLCommandBuffer` and commits once.
///
/// Automatically ends compute encoding on drop if an early error prevents calling
/// [`Self::commit_and_wait`], upholding Apple Metal's command-encoder lifecycle contract.
pub struct CommandBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    ended: bool,
}

impl std::fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandBatch")
            .field("ended", &self.ended)
            .finish()
    }
}

impl Drop for CommandBatch {
    fn drop(&mut self) {
        if !self.ended {
            self.enc.endEncoding();
            self.ended = true;
        }
    }
}

impl CommandBatch {
    /// Binds a compute pipeline state.
    pub fn set_pipeline(&self, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
        self.enc.setComputePipelineState(pso);
    }

    /// Binds a buffer at `index` with validated `offset`.
    pub(crate) fn set_buffer(&self, index: usize, buf: &MetalBuffer, offset: usize) {
        debug_assert!(
            offset <= buf.byte_len(),
            "set_buffer offset {offset} > byte_len {}",
            buf.byte_len()
        );
        let safe_offset = offset.min(buf.byte_len());
        unsafe {
            self.enc
                .setBuffer_offset_atIndex(Some(buf.raw()), safe_offset, index);
        }
    }

    /// Binds a [`BufferSlice`] at `index`.
    pub fn set_slice(&self, index: usize, slice: BufferSlice<'_>) {
        self.set_buffer(index, slice.buffer, slice.offset);
    }

    /// Binds inline scalar bytes (`constant T&`) at `index`.
    pub fn set_bytes<T: PodElement>(&self, index: usize, val: &T) {
        let ptr = NonNull::from(val).cast::<c_void>();
        unsafe {
            self.enc
                .setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
        }
    }

    /// Dispatches exact thread grid (`dispatchThreads`).
    pub fn dispatch_threads(&self, grid: (usize, usize, usize), tg: (usize, usize, usize)) {
        let g = MTLSize {
            width: grid.0.max(1),
            height: grid.1.max(1),
            depth: grid.2.max(1),
        };
        let t = MTLSize {
            width: tg.0.max(1),
            height: tg.1.max(1),
            depth: tg.2.max(1),
        };
        self.enc.dispatchThreads_threadsPerThreadgroup(g, t);
    }

    /// Dispatches explicit threadgroup count (`dispatchThreadgroups`).
    pub fn dispatch_threadgroups(&self, groups: (usize, usize, usize), tg: (usize, usize, usize)) {
        let g = MTLSize {
            width: groups.0.max(1),
            height: groups.1.max(1),
            depth: groups.2.max(1),
        };
        let t = MTLSize {
            width: tg.0.max(1),
            height: tg.1.max(1),
            depth: tg.2.max(1),
        };
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(g, t);
    }

    /// Ends encoding, commits the command buffer, waits until completion, and checks GPU status.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] if Metal reports a GPU execution error.
    pub fn commit_and_wait(mut self) -> Result<(), MetalError> {
        self.ended = true;
        self.enc.endEncoding();
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
        if self.cmd.status() == MTLCommandBufferStatus::Error {
            let msg = self
                .cmd
                .error()
                .map_or_else(|| "unknown Metal GPU error".to_owned(), |e| e.to_string());
            return Err(MetalError::CommandBuffer(msg));
        }
        Ok(())
    }
}

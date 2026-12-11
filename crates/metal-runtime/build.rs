//! AOT-compiles native Apple Metal compute shaders (`.metal`) into embedded multi-tier `.metallib`
//! binaries at build time (`clade:DES-418`), stamping explicit `-mmacos-version-min` deployment
//! targets so a single universal Apple Silicon binary runs at peak performance across M1–M5 and
//! macOS 12.0 through macOS 27+:
//! - `voxcpm_metal2.metallib`: Metal 2.4 + `simdgroup_matrix` + software BF16 (`macOS 12.0+`)
//! - `voxcpm_metal3.metallib`: Metal 3.1 + `simdgroup_matrix` + native BF16 (`macOS 14.0+`)
//! - `voxcpm_metal4.metallib`: optional Metal 4.0 NAX tensor matmul fast path (`M5+`, `macOS
//!   26.0+`)
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{
    env,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn tool_command(env_var: &str, xcrun_tool: &str) -> Command {
    println!("cargo:rerun-if-env-changed={env_var}");
    if let Ok(bin) = env::var(env_var)
        && !bin.trim().is_empty()
    {
        return Command::new(bin.trim());
    }
    let mut cmd = Command::new("xcrun");
    cmd.arg(xcrun_tool);
    cmd
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let shaders_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap_or_default());
    let module_cache_dir = out_dir.join("metal-module-cache");
    let _ = fs::create_dir_all(&module_cache_dir);

    println!("cargo:rerun-if-changed={}", shaders_dir.display());
    println!("cargo:rustc-check-cfg=cfg(has_metal4_metallib)");

    let mut shader_files = Vec::new();
    let mut header_files = Vec::new();
    for entry in fs::read_dir(&shaders_dir)
        .expect("failed to read crates/metal-runtime/shaders directory")
        .filter_map(Result::ok)
    {
        let path = entry.path();
        match path.extension().and_then(OsStr::to_str) {
            Some("metal") => shader_files.push(path),
            Some("h") => header_files.push(path),
            _ => {}
        }
    }
    shader_files.sort();
    header_files.sort();
    for header in &header_files {
        println!("cargo:rerun-if-changed={}", header.display());
    }

    assert!(
        !shader_files.is_empty(),
        "no .metal shader files found in {}",
        shaders_dir.display()
    );

    let cache_flag = format!("-fmodules-cache-path={}", module_cache_dir.display());

    // Tier 3 (maximum compatibility): Metal 2.4 (`macos-metal2.4`) targeting macOS 12.0+
    // with `simdgroup_matrix` hardware GEMM/QMM and software BF16 conversion.
    let (metal2_std, metal2_min_os) = if probe_metal_flags(
        "-std=macos-metal2.4",
        "-mmacos-version-min=12.0",
        &cache_flag,
    ) {
        ("-std=macos-metal2.4", "-mmacos-version-min=12.0")
    } else {
        ("-std=metal3.0", "-mmacos-version-min=13.0")
    };
    build_metallib(
        &shader_files,
        &shaders_dir,
        &out_dir,
        metal2_std,
        metal2_min_os,
        &cache_flag,
        "metal2",
        &out_dir.join("voxcpm_metal2.metallib"),
    );

    // Tier 2 (portable modern default): Metal 3.1 targeting macOS 14.0+ with native hardware
    // `bfloat` + `simdgroup_matrix` acceleration across M1–M5.
    let (metal3_std, metal3_min_os) =
        if probe_metal_flags("-std=metal3.1", "-mmacos-version-min=14.0", &cache_flag) {
            ("-std=metal3.1", "-mmacos-version-min=14.0")
        } else {
            ("-std=metal3.2", "-mmacos-version-min=15.0")
        };
    build_metallib(
        &shader_files,
        &shaders_dir,
        &out_dir,
        metal3_std,
        metal3_min_os,
        &cache_flag,
        "metal3",
        &out_dir.join("voxcpm_metal3.metallib"),
    );

    // Tier 1 (M5+ NAX fast path): Metal 4.0 targeting macOS 26.0+ when host SDK supports it.
    if probe_metal_flags("-std=metal4.0", "-mmacos-version-min=26.0", &cache_flag) {
        build_metallib(
            &shader_files,
            &shaders_dir,
            &out_dir,
            "-std=metal4.0",
            "-mmacos-version-min=26.0",
            &cache_flag,
            "metal4",
            &out_dir.join("voxcpm_metal4.metallib"),
        );
        println!("cargo:rustc-cfg=has_metal4_metallib");
    }
}

fn probe_metal_flags(std_flag: &str, min_os_flag: &str, cache_flag: &str) -> bool {
    tool_command("VOXCPM_METAL_BIN", "metal")
        .args([std_flag, min_os_flag, cache_flag, "-x", "metal", "-E", "-"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[allow(clippy::too_many_arguments)]
fn build_metallib(
    shader_files: &[PathBuf],
    shaders_dir: &Path,
    out_dir: &Path,
    std_flag: &str,
    min_os_flag: &str,
    cache_flag: &str,
    suffix: &str,
    metallib_path: &Path,
) {
    let mut air_files = Vec::with_capacity(shader_files.len());
    for shader in shader_files {
        println!("cargo:rerun-if-changed={}", shader.display());
        let stem = shader
            .file_stem()
            .and_then(OsStr::to_str)
            .expect("invalid shader filename");
        let air_path = out_dir.join(format!("{stem}_{suffix}.air"));
        compile_metal_to_air(
            shader,
            shaders_dir,
            &air_path,
            std_flag,
            min_os_flag,
            cache_flag,
        );
        air_files.push(air_path);
    }

    let status = tool_command("VOXCPM_METALLIB_BIN", "metallib")
        .args(&air_files)
        .arg("-o")
        .arg(metallib_path)
        .status()
        .expect("failed to invoke metallib");
    assert!(
        status.success(),
        "metallib ({std_flag} {min_os_flag}) failed while linking {}",
        metallib_path.display()
    );
}

fn compile_metal_to_air(
    shader: &Path,
    include_dir: &Path,
    air_path: &Path,
    std_flag: &str,
    min_os_flag: &str,
    cache_flag: &str,
) {
    let status = tool_command("VOXCPM_METAL_BIN", "metal")
        .args([
            std_flag,
            min_os_flag,
            "-O2",
            "-ffast-math",
            cache_flag,
            "-I",
            include_dir.to_str().unwrap_or("."),
            "-c",
        ])
        .arg(shader)
        .arg("-o")
        .arg(air_path)
        .status()
        .expect("failed to invoke metal compiler");
    assert!(
        status.success(),
        "metal ({std_flag} {min_os_flag}) failed for {}",
        shader.display()
    );
}

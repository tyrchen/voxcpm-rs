//! AOT-compiles native Apple Metal compute shaders (`.metal`) into embedded `.metallib`
//! binaries at build time (`clade:DES-418`):
//! - `voxcpm_metal3.metallib`: portable Metal 3.1/3.2 (M1–M5, macOS 14.4+)
//! - `voxcpm_metal4.metallib`: optional Metal 4 NAX fast path (M5+, macOS 26+)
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

    let mut shader_files: Vec<PathBuf> = fs::read_dir(&shaders_dir)
        .expect("failed to read crates/metal-runtime/shaders directory")
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension() == Some(OsStr::new("metal")))
        .collect();
    shader_files.sort();

    assert!(
        !shader_files.is_empty(),
        "no .metal shader files found in {}",
        shaders_dir.display()
    );

    let cache_flag = format!("-fmodules-cache-path={}", module_cache_dir.display());

    // Always compile a portable Metal 3 library (`-std=metal3.1` for macOS 14.4+, falling back
    // to `-std=metal3.2`) so binaries built on macOS 26 / M5 still run cleanly on M1–M4 Macs.
    let metal3_std = if probe_metal_std("-std=metal3.1", &cache_flag) {
        "-std=metal3.1"
    } else {
        "-std=metal3.2"
    };
    build_metallib(
        &shader_files,
        &shaders_dir,
        &out_dir,
        metal3_std,
        &cache_flag,
        "metal3",
        &out_dir.join("voxcpm_metal3.metallib"),
    );

    // Additionally compile the Metal 4 NAX fast-path library when the host SDK supports it.
    if probe_metal_std("-std=metal4.0", &cache_flag) {
        build_metallib(
            &shader_files,
            &shaders_dir,
            &out_dir,
            "-std=metal4.0",
            &cache_flag,
            "metal4",
            &out_dir.join("voxcpm_metal4.metallib"),
        );
        println!("cargo:rustc-cfg=has_metal4_metallib");
    }
}

fn probe_metal_std(std_flag: &str, cache_flag: &str) -> bool {
    tool_command("VOXCPM_METAL_BIN", "metal")
        .args([std_flag, cache_flag, "-x", "metal", "-E", "-"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn build_metallib(
    shader_files: &[PathBuf],
    shaders_dir: &Path,
    out_dir: &Path,
    std_flag: &str,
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
        compile_metal_to_air(shader, shaders_dir, &air_path, std_flag, cache_flag);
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
        "metallib ({std_flag}) failed while linking {}",
        metallib_path.display()
    );
}

fn compile_metal_to_air(
    shader: &Path,
    include_dir: &Path,
    air_path: &Path,
    std_flag: &str,
    cache_flag: &str,
) {
    let status = tool_command("VOXCPM_METAL_BIN", "metal")
        .args([
            std_flag,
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
        "metal ({std_flag}) failed for {}",
        shader.display()
    );
}

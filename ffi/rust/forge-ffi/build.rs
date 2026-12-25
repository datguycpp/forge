// build.rs — standalone `cargo test` linkage (ADR 0007 §6, greg's verified
// mechanism): FORGE_CORE_LIB_DIR points at a directory containing
// libforge_core.a; CMake sets it in-tree, CI sets it after the C++ build.
// Without it the Rust half cannot link the C++ core (the spike's
// "undefined symbol" failure), so the absence is an error, not a fallback.
use std::env;
use std::path::PathBuf;

/// The C++ runtime the static core links against, chosen from the TARGET's
/// cfg values (CARGO_CFG_TARGET_*, per Cargo's build-script docs). `cfg!()`
/// here would describe the host running the build script, which is wrong for
/// cross builds. Apple platforms (macOS, iOS, ...) ship libc++, so the name is
/// `c++`; Linux GNU uses libstdc++. Any other target panics: linking the wrong
/// runtime fails late and obscurely, so an explicit error here is better than a
/// guess. Add a mapping here when a new target is supported.
fn cxx_runtime(os: &str, vendor: &str, env_abi: &str) -> &'static str {
    if vendor == "apple" {
        return "c++";
    }
    match (os, env_abi) {
        ("linux", "gnu") => "stdc++",
        _ => panic!(
            "forge-ffi build.rs: no C++ runtime mapping for target os={os:?} \
             vendor={vendor:?} env={env_abi:?}; add one in cxx_runtime() before \
             linking the C++ core for this target"
        ),
    }
}

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").expect("cargo sets CARGO_CFG_TARGET_OS");
    let target_vendor = env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    // Empty for targets without an ABI suffix (e.g. Apple), so default to "".
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let cxx_lib = cxx_runtime(&target_os, &target_vendor, &target_env);

    let lib_dir = env::var("FORGE_CORE_LIB_DIR").unwrap_or_else(|_| {
        panic!(
            "FORGE_CORE_LIB_DIR is not set: build the C++ core first \
             (cmake --build), then set FORGE_CORE_LIB_DIR=<dir containing libforge_core.a>"
        )
    });
    let dir = PathBuf::from(lib_dir);
    println!("cargo:rustc-link-search=native={}", dir.display());
    // Dependency order matters for static archives: each one before those it
    // calls.
    for lib in [
        "forge_ffi",
        "forge_accelerators",
        "forge_models",
        "forge_formats",
        "forge_core",
    ] {
        let archive = dir.join(format!("lib{lib}.a"));
        assert!(
            archive.exists(),
            "FORGE_CORE_LIB_DIR ({}) does not contain lib{lib}.a (build the CMake forge_ffi target)",
            dir.display()
        );
        println!("cargo:rustc-link-lib=static={lib}");
        // Re-link when the C++ archives change, not just when the env var does
        // (local incremental correctness; CI builds fresh).
        println!("cargo:rerun-if-changed={}", archive.display());
    }
    if target_vendor == "apple" {
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=objc");
    }
    println!("cargo:rustc-link-lib={cxx_lib}");
    println!("cargo:rerun-if-env-changed=FORGE_CORE_LIB_DIR");
}

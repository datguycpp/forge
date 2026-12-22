// build.rs — standalone `cargo test` linkage (ADR 0007 §6, greg's verified
// mechanism): FORGE_CORE_LIB_DIR points at a directory containing
// libforge_core.a; CMake sets it in-tree, CI sets it after the C++ build.
// Without it the Rust half cannot link the C++ core (the spike's
// "undefined symbol" failure), so the absence is an error, not a fallback.
use std::env;
use std::path::PathBuf;

fn main() {
    let lib_dir = env::var("FORGE_CORE_LIB_DIR").unwrap_or_else(|_| {
        panic!(
            "FORGE_CORE_LIB_DIR is not set: build the C++ core first \
             (cmake --build), then set FORGE_CORE_LIB_DIR=<dir containing libforge_core.a>"
        )
    });
    let dir = PathBuf::from(lib_dir);
    assert!(
        dir.join("libforge_core.a").exists(),
        "FORGE_CORE_LIB_DIR ({}) does not contain libforge_core.a",
        dir.display()
    );
    assert!(
        dir.join("libforge_ffi.a").exists(),
        "FORGE_CORE_LIB_DIR ({}) does not contain libforge_ffi.a (build the CMake forge_ffi target)",
        dir.display()
    );
    println!("cargo:rustc-link-search=native={}", dir.display());
    // Dependency order matters for static archives: the FFI layer first,
    // then the core it calls.
    println!("cargo:rustc-link-lib=static=forge_ffi");
    println!("cargo:rustc-link-lib=static=forge_core");
    println!("cargo:rustc-link-lib=stdc++");
    // Re-link when the C++ archives change, not just when the env var does
    // (local incremental correctness; CI builds fresh).
    println!(
        "cargo:rerun-if-changed={}",
        dir.join("libforge_ffi.a").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        dir.join("libforge_core.a").display()
    );
    println!("cargo:rerun-if-env-changed=FORGE_CORE_LIB_DIR");
}

extern crate cmake;

#[cfg(all(feature = "metal", feature = "cuda"))]
compile_error!("the `metal` and `cuda` native backends are mutually exclusive");

mod build_support;

use build_support::apple_mobile_target;
use cmake::Config;
use std::{env, path::Path, path::PathBuf};

#[cfg(feature = "cuda")]
fn define_from_env(config: &mut Config, name: &str) {
    println!("cargo:rerun-if-env-changed={name}");
    if let Some(value) = env::var_os(name) {
        config.define(name, value);
    }
}

#[cfg(feature = "cuda")]
fn toolkit_root_from_compiler(compiler: &Path) -> Option<PathBuf> {
    let bin_dir = compiler.parent()?;
    if bin_dir.file_name().is_some_and(|name| name == "x64") {
        return bin_dir
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
    }
    bin_dir.parent().map(Path::to_path_buf)
}

#[cfg(feature = "cuda")]
fn compiler_in_toolkit(root: &Path, target_os: &str) -> Option<PathBuf> {
    let names: &[&str] = if target_os == "windows" {
        &["bin/nvcc.exe", "bin/x64/nvcc.exe"]
    } else {
        &["bin/nvcc"]
    };
    names
        .iter()
        .map(|name| root.join(name))
        .find(|path| path.is_file())
}

#[cfg(feature = "cuda")]
fn cuda_toolkit_root(target_os: &str) -> Option<PathBuf> {
    if let Some(compiler) = env::var_os("CMAKE_CUDA_COMPILER").map(PathBuf::from) {
        if compiler.is_file() {
            return toolkit_root_from_compiler(&compiler);
        }
    }

    for name in ["CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"] {
        if let Some(path) = env::var_os(name).map(PathBuf::from) {
            if compiler_in_toolkit(&path, target_os).is_some() {
                return Some(path);
            }
        }
    }

    if let Some(path) = env::var_os("PATH") {
        let compiler_name = if target_os == "windows" {
            "nvcc.exe"
        } else {
            "nvcc"
        };
        if let Some(root) = env::split_paths(&path)
            .map(|path| path.join(compiler_name))
            .find(|path| path.is_file())
            .and_then(|path| toolkit_root_from_compiler(&path))
        {
            return Some(root);
        }
    }

    if target_os == "windows" {
        for variable in ["ProgramW6432", "ProgramFiles"] {
            let Some(program_files) = env::var_os(variable).map(PathBuf::from) else {
                continue;
            };
            let parent = program_files.join("NVIDIA GPU Computing Toolkit/CUDA");
            let Ok(entries) = std::fs::read_dir(parent) else {
                continue;
            };
            let mut roots = entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| compiler_in_toolkit(path, target_os).is_some())
                .collect::<Vec<_>>();
            roots.sort();
            if let Some(root) = roots.pop() {
                return Some(root);
            }
        }
    }

    None
}

#[cfg(feature = "cuda")]
fn add_cuda_link_search_paths(target_os: &str, target_arch: &str) {
    let mut roots = Vec::new();
    if let Some(root) = cuda_toolkit_root(target_os) {
        let cuda_target = match target_arch {
            "aarch64" => "sbsa-linux",
            "x86_64" => "x86_64-linux",
            other => other,
        };
        roots.push(root.join("lib64"));
        roots.push(root.join("lib64").join("stubs"));
        roots.push(root.join("lib"));
        roots.push(root.join("lib").join("stubs"));
        roots.push(root.join("targets").join(cuda_target).join("lib"));
        roots.push(
            root.join("targets")
                .join(cuda_target)
                .join("lib")
                .join("stubs"),
        );
    }
    if let Some(path) = env::var_os("CUDNN_LIBRARY_PATH") {
        roots.extend(env::split_paths(&path));
    }
    if let Some(path) = env::var_os("NCCL_LIB_DIR") {
        roots.extend(env::split_paths(&path));
    }
    if let Some(root) = env::var_os("NCCL_ROOT_DIR").map(PathBuf::from) {
        roots.push(root.join("lib"));
        roots.push(root.join("lib64"));
    }

    roots.sort();
    roots.dedup();
    for path in roots.into_iter().filter(|path| path.is_dir()) {
        println!("cargo:rustc-link-search=native={}", path.display());
    }
}

#[cfg(feature = "cuda")]
fn link_cuda_dependencies(target_os: &str, target_arch: &str) {
    // Windows uses shared mlx/mlxc libraries so CMake retains responsibility
    // for CUDA's import libraries and delay-load linker options.
    if target_os != "linux" {
        return;
    }

    add_cuda_link_search_paths(target_os, target_arch);

    // Keep this list aligned with MLX's CUDA CMake target. CUDA's runtime is
    // selected as shared below so Rust consumers do not need to reproduce
    // nvcc's static-runtime link group.
    for library in [
        "cublasLt",
        "cufft",
        "cusolver",
        "nvrtc",
        "cuda",
        "cudart",
        "cudnn",
        "cudnn_graph",
        "cudnn_engines_runtime_compiled",
        "cudnn_ops",
        "cudnn_cnn",
        "cudnn_adv",
        "cudnn_engines_precompiled",
        "cudnn_heuristic",
    ] {
        println!("cargo:rustc-link-lib=dylib={library}");
    }

    #[cfg(feature = "nccl")]
    println!("cargo:rustc-link-lib=dylib=nccl");
}

#[cfg(feature = "metal")]
fn find_metal_compiler() -> PathBuf {
    // Respect an explicit installed toolchain before the generic Metal alias.
    // Xcode can resolve that alias to its placeholder even after the separately
    // downloaded compiler is installed.
    let mut candidates = Vec::new();
    if env::var_os("TOOLCHAINS").is_some() {
        candidates.push(&["-find", "metal"][..]);
    }
    candidates.extend([
        &["--toolchain", "Metal", "-find", "metal"][..],
        &["-find", "metal"][..],
    ]);
    for arguments in candidates {
        let output = std::process::Command::new("xcrun")
            .args(arguments)
            // An SDKROOT for a mobile SDK can make xcrun select the placeholder
            // compiler in XcodeDefault.xctoolchain instead of the separately
            // installed Metal toolchain.
            .env_remove("SDKROOT")
            .output()
            .expect("Couldn't run xcrun to locate the Metal compiler");
        if output.status.success() {
            let path = String::from_utf8(output.stdout)
                .expect("xcrun returned a non-UTF-8 Metal compiler path");
            let path = PathBuf::from(path.trim());
            if path.is_file()
                && std::process::Command::new(&path)
                    .arg("--version")
                    .env_remove("SDKROOT")
                    .output()
                    .is_ok_and(|output| output.status.success())
            {
                return path;
            }
        }
    }

    panic!(
        "Couldn't locate an executable Metal compiler. Install it with `xcodebuild -downloadComponent MetalToolchain`; if Xcode still resolves a placeholder, set TOOLCHAINS to the installed toolchainIdentifier from `xcodebuild -showComponent MetalToolchain -json`."
    );
}

fn is_docs_rs() -> bool {
    env::var_os("DOCS_RS").is_some()
}

fn should_generate_bindings() -> bool {
    env::var_os("SAFEMLX_SYS_GENERATE_BINDINGS").is_some()
}

fn copy_pregenerated_bindings(out_path: PathBuf) {
    println!("cargo:rerun-if-changed=src/bindings.rs");
    std::fs::copy("src/bindings.rs", out_path.join("bindings.rs"))
        .expect("Couldn't copy pregenerated bindings!");
}

fn cargo_profile_dir(out_path: &Path) -> PathBuf {
    // Cargo places the package name and build hash in either one or two
    // directories below the profile's build directory.
    out_path
        .ancestors()
        .find(|path| path.file_name().is_some_and(|name| name == "build"))
        .and_then(Path::parent)
        .expect("Cargo OUT_DIR did not contain a profile build directory")
        .to_path_buf()
}

#[cfg(feature = "metal")]
fn profile_output_dir(out_path: &Path) -> PathBuf {
    cargo_profile_dir(out_path).join("safemlx-resources")
}

fn stage_windows_runtime_dlls(dst: &Path, out_path: &Path) {
    let mut dlls = Vec::new();
    for directory in [
        dst.to_path_buf(),
        dst.join("bin"),
        dst.join("build"),
        dst.join("build/bin"),
    ] {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("dll"))
            {
                println!("cargo:rustc-link-search=native={}", directory.display());
                dlls.push(path);
            }
        }
    }

    for required in ["mlx.dll", "mlxc.dll"] {
        if !dlls.iter().any(|path| {
            path.file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case(required))
        }) {
            panic!(
                "MLX's Windows build did not install {required}; checked {}, {}, {}, and {}",
                dst.display(),
                dst.join("bin").display(),
                dst.join("build").display(),
                dst.join("build/bin").display()
            );
        }
    }

    let profile_dir = cargo_profile_dir(out_path);
    for output_dir in [
        profile_dir.clone(),
        profile_dir.join("deps"),
        profile_dir.join("examples"),
    ] {
        std::fs::create_dir_all(&output_dir)
            .expect("Couldn't create the Windows runtime DLL output directory");
        for source in &dlls {
            let destination = output_dir.join(source.file_name().expect("DLL had no filename"));
            std::fs::copy(source, destination).expect("Couldn't stage a Windows runtime DLL");
        }
    }
    println!("cargo:metadata=runtime_dir={}", profile_dir.display());
}

#[cfg(feature = "metal")]
fn export_metallib(dst: &Path, out_path: &Path) -> PathBuf {
    let source_candidates = [
        dst.join("lib/mlx.metallib"),
        dst.join("build/lib/mlx.metallib"),
        dst.join("build/_deps/mlx-build/mlx/backend/metal/kernels/mlx.metallib"),
    ];
    let source = source_candidates
        .iter()
        .find(|path| path.is_file())
        .unwrap_or_else(|| {
            panic!(
                "MLX built with Metal but did not produce mlx.metallib; checked: {}",
                source_candidates
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        });
    let output_dir = env::var_os("SAFEMLX_METALLIB_OUTPUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| profile_output_dir(out_path));
    std::fs::create_dir_all(&output_dir).expect("Couldn't create Metal resource output dir");
    let output = output_dir.join("mlx.metallib");
    std::fs::copy(source, &output).expect("Couldn't export mlx.metallib");
    output
}

#[cfg(feature = "metal")]
fn compress_metallib(metallib: &Path, out_path: &Path) -> (PathBuf, u64) {
    let uncompressed_size = std::fs::metadata(metallib)
        .expect("Couldn't inspect mlx.metallib")
        .len();
    let compressed = out_path.join("mlx.metallib.lzfse");
    if compressed.exists() {
        std::fs::remove_file(&compressed).expect("Couldn't replace compressed mlx.metallib");
    }
    let status = std::process::Command::new("/usr/bin/compression_tool")
        .args(["-encode", "-a", "lzfse", "-i"])
        .arg(metallib)
        .arg("-o")
        .arg(&compressed)
        .status()
        .expect("Couldn't run compression_tool to compress mlx.metallib");
    assert!(
        status.success(),
        "compression_tool failed to compress mlx.metallib"
    );
    (compressed, uncompressed_size)
}

fn write_embedded_metallib_module(out_path: &Path, metallib: Option<(&Path, u64)>) {
    let source = match metallib {
        Some((path, uncompressed_size)) => {
            let path = path
                .to_str()
                .expect("compressed metallib path is not valid UTF-8");
            format!(
                "#[doc(hidden)]\npub static MLX_METALLIB_LZFSE: &[u8] = include_bytes!({path:?});\n\
                 #[doc(hidden)]\npub const MLX_METALLIB_UNCOMPRESSED_SIZE: usize = {uncompressed_size};\n"
            )
        }
        None => "#[doc(hidden)]\npub static MLX_METALLIB_LZFSE: &[u8] = &[];\n\
                 #[doc(hidden)]\npub const MLX_METALLIB_UNCOMPRESSED_SIZE: usize = 0;\n"
            .to_owned(),
    };
    std::fs::write(out_path.join("embedded_metallib.rs"), source)
        .expect("Couldn't write embedded metallib metadata");
}

fn build_and_link_mlx_c(out_path: &Path) {
    #[cfg(not(feature = "metal"))]
    let _ = out_path;
    let target = env::var("TARGET").expect("TARGET was not set by Cargo");
    let target_os = env::var("CARGO_CFG_TARGET_OS").expect("target OS was not set by Cargo");
    let target_arch =
        env::var("CARGO_CFG_TARGET_ARCH").expect("target architecture was not set by Cargo");
    let target_vendor =
        env::var("CARGO_CFG_TARGET_VENDOR").expect("target vendor was not set by Cargo");
    let target_env = env::var("CARGO_CFG_TARGET_ENV").expect("target environment was not set");
    let is_apple = target_vendor == "apple";

    #[cfg(feature = "cuda")]
    if target_os != "linux"
        && !(target_os == "windows" && target_arch == "x86_64" && target_env == "msvc")
    {
        panic!(
            "the safemlx `cuda` feature supports Linux and Windows x86-64 MSVC targets; \
             target {target} is unsupported"
        );
    }

    #[cfg(feature = "nccl")]
    if target_os != "linux" {
        panic!("the safemlx `nccl` feature is currently supported only on Linux targets");
    }

    let mobile_target = apple_mobile_target(&target, &target_os, &target_arch)
        .unwrap_or_else(|error| panic!("{error}"));

    let mut config = Config::new("src/mlx-c");
    println!("cargo:rerun-if-env-changed=SAFEMLX_NATIVE_BUILD_ROOT");
    if let Some(root) = env::var_os("SAFEMLX_NATIVE_BUILD_ROOT") {
        let root = PathBuf::from(root);
        assert!(
            root.is_absolute(),
            "SAFEMLX_NATIVE_BUILD_ROOT must be absolute"
        );
        // Opt-in CI cache: Cargo's OUT_DIR changes with Rust dependency versions.
        // Keep CMake's tree stable across those changes, with separate trees for
        // native configurations. CMake still configures every invocation and
        // rebuilds when sources, patches, compilers, or flags change.
        let configuration = if target_os == "windows" {
            // nvcc still uses Windows APIs with MAX_PATH limits. Leave room
            // for the content-identified MLX source tree and CUDA filenames.
            format!(
                "m0a0c{}n{}",
                u8::from(cfg!(feature = "cuda")),
                u8::from(cfg!(feature = "nccl")),
            )
        } else {
            format!(
                "metal{}-accelerate{}-cuda{}-nccl{}",
                is_apple && cfg!(feature = "metal"),
                is_apple && cfg!(feature = "accelerate"),
                cfg!(feature = "cuda"),
                cfg!(feature = "nccl"),
            )
        };
        config.out_dir(
            root.join(&target)
                .join(config.get_profile())
                .join(configuration),
        );
    }
    config.very_verbose(true);
    if target_os == "windows" && target_env == "msvc" {
        // Cargo supplies CMAKE_CXX_FLAGS, replacing CMake's default /EHsc.
        // Native recovery requires destructors to run across exception frames.
        config.cxxflag("/EHsc");
    }
    config.define("CMAKE_INSTALL_PREFIX", ".");
    // The CMake crate derives optimization and debug information from Cargo's
    // OPT_LEVEL and DEBUG, including optimized custom profiles.
    // On Windows, a DLL boundary lets CMake preserve MLX's transitive native
    // dependencies and its CUDA delay-load behavior. Other platforms retain
    // the existing static-library integration.
    config.define(
        "BUILD_SHARED_LIBS",
        if target_os == "windows" { "ON" } else { "OFF" },
    );
    config.define("MLX_C_BUILD_EXAMPLES", "OFF");
    config.define("MLX_BUILD_GGUF", "OFF");

    if let Some(platform) = mobile_target {
        config.define("CMAKE_TRY_COMPILE_TARGET_TYPE", "STATIC_LIBRARY");
        println!(
            "cargo:rerun-if-env-changed={}",
            platform.deployment_target_env
        );
        let deployment_target = env::var(platform.deployment_target_env)
            .unwrap_or_else(|_| platform.default_deployment_target.into());
        if env::var_os(platform.deployment_target_env).is_none() {
            // The cmake crate asks cc-rs for the target compiler and flags.
            // Make its deployment target agree with the CMake and Metal builds.
            env::set_var(platform.deployment_target_env, &deployment_target);
        }
        config.define("CMAKE_OSX_SYSROOT", platform.sdk);
        config.define("CMAKE_OSX_ARCHITECTURES", platform.cmake_architecture);
        config.define("CMAKE_OSX_DEPLOYMENT_TARGET", &deployment_target);
        config.define("MLX_METAL_SDK", platform.sdk);
        config.define(
            "MLX_METAL_MIN_VERSION_FLAG",
            platform.metal_minimum_version_arg(&deployment_target),
        );
    }

    config.define("MLX_BUILD_METAL", "OFF");
    config.define("MLX_BUILD_ACCELERATE", "OFF");
    config.define("MLX_BUILD_CUDA", "OFF");

    #[cfg(feature = "metal")]
    if is_apple {
        config.define("MLX_METAL_COMPILER", find_metal_compiler());
        config.define("MLX_BUILD_METAL", "ON");
        // Compile only MLX's baseline library. Most kernels are embedded as
        // source and compiled lazily by Metal, whose persistent cache absorbs
        // the one-time cost while keeping the distributable library small.
        config.define("MLX_METAL_JIT", "ON");
    }

    #[cfg(feature = "accelerate")]
    if is_apple {
        config.define("MLX_BUILD_ACCELERATE", "ON");
    }

    #[cfg(feature = "cuda")]
    {
        let toolkit_root = cuda_toolkit_root(&target_os);
        if target_os == "windows"
            && toolkit_root.is_none()
            && env::var_os("CMAKE_CUDA_COMPILER").is_none()
        {
            panic!(
                "could not find nvcc.exe for the Windows CUDA build; set CUDA_PATH, CUDA_HOME, \
                 CUDAToolkit_ROOT, or CMAKE_CUDA_COMPILER to a CUDA 12.9 or 13.0 toolkit"
            );
        }
        config.define("MLX_BUILD_CUDA", "ON");
        config.define("CMAKE_CUDA_RUNTIME_LIBRARY", "Shared");
        config.define(
            "CMAKE_DISABLE_FIND_PACKAGE_NCCL",
            if cfg!(feature = "nccl") { "OFF" } else { "ON" },
        );
        for name in [
            "CMAKE_CUDA_COMPILER",
            "CUDAToolkit_ROOT",
            "CUDNN_INCLUDE_PATH",
            "CUDNN_LIBRARY_PATH",
            "MLX_CUDA_ARCHITECTURES",
            "NCCL_INCLUDE_DIR",
            "NCCL_LIB_DIR",
            "NCCL_ROOT_DIR",
        ] {
            define_from_env(&mut config, name);
        }
        if env::var_os("CUDAToolkit_ROOT").is_none() {
            if let Some(toolkit_root) = toolkit_root {
                config.define("CUDAToolkit_ROOT", toolkit_root);
            }
        }
        println!("cargo:rerun-if-env-changed=SAFEMLX_CUDA_ARCHITECTURES");
        if let Some(architectures) = env::var_os("SAFEMLX_CUDA_ARCHITECTURES") {
            config.define("MLX_CUDA_ARCHITECTURES", architectures);
        }
    }

    // build the mlx-c project
    let dst = config.build();

    println!("cargo:rustc-link-search=native={}/lib", dst.display());
    println!("cargo:rustc-link-search=native={}/build/lib", dst.display());
    if target_os == "windows" {
        println!("cargo:rustc-link-lib=dylib=mlxc");
        println!("cargo:rustc-link-lib=dylib=mlx");
        stage_windows_runtime_dlls(&dst, out_path);
    } else {
        println!("cargo:rustc-link-lib=static=mlxc");
        println!("cargo:rustc-link-lib=static=mlx");
        // MLX builds JACCL as a separate static archive when the host SDK and
        // deployment target support it. CMake propagates that dependency to
        // CMake consumers, but Cargo links the installed archives directly.
        // Only request it when CMake actually produced it so older Apple SDKs
        // and non-Apple targets keep using MLX's no-JACCL implementation.
        if is_apple
            && [dst.join("lib/libjaccl.a"), dst.join("build/lib/libjaccl.a")]
                .iter()
                .any(|path| path.is_file())
        {
            println!("cargo:rustc-link-lib=static=jaccl");
        }
    }

    if is_apple {
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=dylib=objc");
        println!("cargo:rustc-link-lib=framework=Foundation");
    } else if target_os == "linux" {
        println!("cargo:rustc-link-lib=dylib=lapack");
        println!("cargo:rustc-link-lib=dylib=blas");
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=m");
    }

    #[cfg(feature = "metal")]
    if is_apple {
        println!("cargo:rustc-link-lib=dylib=compression");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=QuartzCore");
    }

    if is_apple {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }

    #[cfg(feature = "cuda")]
    link_cuda_dependencies(&target_os, &target_arch);

    #[cfg(feature = "metal")]
    if is_apple {
        let metallib = export_metallib(&dst, out_path);
        let (compressed, uncompressed_size) = compress_metallib(&metallib, out_path);
        write_embedded_metallib_module(out_path, Some((&compressed, uncompressed_size)));
        println!("cargo:metadata=metallib_path={}", metallib.display());
        println!(
            "cargo:rustc-env=SAFEMLX_METALLIB_PATH={}",
            metallib.display()
        );
    }
}

#[cfg(feature = "generate-bindings")]
fn generate_bindings(out_path: PathBuf) {
    let bindings = bindgen::Builder::default()
        .rust_target("1.73.0".parse().expect("rust-version"))
        .header("src/mlx-c/mlx/c/mlx.h")
        .header("src/mlx-c/mlx/c/fast.h")
        .header("src/mlx-c/mlx/c/linalg.h")
        .header("src/mlx-c/mlx/c/error.h")
        .header("src/mlx-c/mlx/c/transforms_impl.h")
        .clang_arg("-Isrc/mlx-c")
        .allowlist_function("^mlx_.*")
        .allowlist_function("^_mlx_array_is_available$")
        .blocklist_function("^mlx_export_to_dot$")
        .blocklist_function("^mlx_print_graph$")
        .allowlist_type("^mlx_.*")
        .allowlist_type("^float16_t$")
        .allowlist_type("^bfloat16_t$")
        .blocklist_type("^FILE$")
        .blocklist_type("^__int64_t$")
        .blocklist_type("^__sbuf$")
        .blocklist_type("^__sFILE.*")
        .blocklist_type("^fpos_t$")
        .blocklist_type("^__darwin_.*")
        .allowlist_var("^mlx_.*")
        .allowlist_var("^MLX_.*")
        .layout_tests(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate bindings");

    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("Couldn't write bindings!");
}

fn main() {
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    println!("cargo:rerun-if-env-changed=SAFEMLX_SYS_GENERATE_BINDINGS");
    println!("cargo:rerun-if-env-changed=SAFEMLX_METALLIB_OUTPUT_DIR");
    println!("cargo:rerun-if-env-changed=TOOLCHAINS");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-changed=src/mlx-c");
    println!("cargo:rerun-if-changed=vendor");
    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    write_embedded_metallib_module(&out_path, None);

    if is_docs_rs() {
        println!("cargo:warning=Using pregenerated bindings on docs.rs");
        copy_pregenerated_bindings(out_path);
        return;
    }

    build_and_link_mlx_c(&out_path);

    if should_generate_bindings() {
        #[cfg(feature = "generate-bindings")]
        generate_bindings(out_path);

        #[cfg(not(feature = "generate-bindings"))]
        panic!("enable the safemlx-sys `generate-bindings` feature to regenerate bindings");
    } else {
        copy_pregenerated_bindings(out_path);
    }
}

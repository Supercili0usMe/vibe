use std::env;
use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let native = root.join("native");
    let include = env::var_os("DEP_GGML_INCLUDE")
        .map(PathBuf::from)
        .expect("ggml-rs-sys did not provide its shared GGML include directory");
    println!("cargo:rerun-if-changed={}", native.display());
    println!("cargo:rerun-if-changed={}", include.display());
    println!("cargo:rerun-if-env-changed=DEP_GGML_INCLUDE");

    let mut sources = std::fs::read_dir(&native)
        .expect("missing GigaAM native sources")
        .map(|entry| entry.expect("failed to read GigaAM native source directory").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "cpp"))
        .collect::<Vec<_>>();
    sources.sort();
    assert!(!sources.is_empty(), "no GigaAM native C++ sources found");

    // Compile only the engine adapter. GGML and its CPU/GPU backends are linked
    // by ggml-rs-sys; no second GGML or model download belongs in this build.
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .cpp_link_stdlib(None)
        .include(&native)
        .include(include)
        .files(sources)
        .warnings(true);
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        build.flag("/EHsc").flag("/utf-8");
    }
    build.compile("vibe-gigaam-native");
}

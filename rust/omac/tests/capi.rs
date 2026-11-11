//! Compiles and runs `tests/capi/test.c` against the static library
//! (needs `--features capi` and a C compiler; skipped without one).
#![cfg(feature = "capi")]

use std::path::Path;
use std::process::Command;

#[test]
fn c_program_links_and_passes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    if Command::new(&cc).arg("--version").output().is_err() {
        eprintln!("skipped: no C compiler");
        return;
    }
    // The static library of this very build: next to the test's deps directory.
    let exe = std::env::current_exe().unwrap();
    let profile = exe.parent().unwrap().parent().unwrap();
    let lib = profile.join("libomac.a");
    assert!(lib.exists(), "{} not found: build with `cargo build --features capi` (same profile) first", lib.display());
    let bin = Path::new(env!("CARGO_TARGET_TMPDIR")).join("capi_test");
    let out = Command::new(&cc)
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O1", "-I"])
        .arg(root.join("include"))
        .arg(root.join("tests/capi/test.c"))
        .arg(&lib)
        .args(["-lpthread", "-ldl", "-lm", "-o"])
        .arg(&bin)
        .output()
        .unwrap();
    assert!(out.status.success(), "cc failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success() && String::from_utf8_lossy(&run.stdout).trim() == "ok",
        "C test failed:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

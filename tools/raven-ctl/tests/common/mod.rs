#![allow(dead_code)]
use raven_ctl::release::{self, Manifest};
use std::path::{Path, PathBuf};

/// Temp dir whose root is canonicalized (macOS /var -> /private/var).
pub struct Tmp { _d: tempfile::TempDir, p: PathBuf }
impl Tmp { pub fn path(&self) -> &Path { &self.p } }
pub fn tmp() -> Tmp {
    let d = tempfile::tempdir().unwrap();
    let p = std::fs::canonicalize(d.path()).unwrap();
    Tmp { _d: d, p }
}

/// Supported platforms: publish must succeed. Others: must fail closed (Unsupported); returns None.
pub fn build_ok(root: &Path, v: &str, venv: &Path, sp: Option<&Path>) -> Option<Manifest> {
    let r = release::build(root, v, venv, sp);
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    { Some(r.unwrap()) }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let e = r.unwrap_err();
        assert!(e.contains("atomic no-replace directory rename unavailable"), "{e}");
        None
    }
}

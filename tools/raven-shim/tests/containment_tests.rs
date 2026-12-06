use raven_shim::verify_managed;
use std::fs;

#[test]
fn symlinked_releases_dir_is_rejected_from_ctl_root() {
    let t = tempfile::tempdir().unwrap();
    let real = t.path().join("real");
    let root = t.path().join("ctl");
    fs::create_dir_all(real.join("releases").join("1.0")).unwrap();
    fs::write(real.join("releases").join("1.0").join("manifest.json"), r#"{"version":"1.0","files":{}}"#).unwrap();
    fs::create_dir_all(&root).unwrap();
    let (link, target) = (root.join("releases"), real.join("releases"));
    #[cfg(windows)]
    let made = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J", link.to_str().unwrap(), target.to_str().unwrap()])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(&target, &link).is_ok();
    assert!(made, "could not create link/junction for test");
    let e = verify_managed(&root, "1.0").unwrap_err();
    assert!(e.contains("link"), "{e}");
}

#[test]
fn linked_non_launcher_manifest_entry_is_rejected() {
    let t = tempfile::tempdir().unwrap();
    let rel = t.path().join("releases").join("1.0");
    let scripts = rel.join("venv").join("Scripts");
    fs::create_dir_all(&scripts).unwrap();
    fs::write(scripts.join("raven.exe"), b"x").unwrap();
    let outside = t.path().join("outside");
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("extra.dll"), b"y").unwrap();
    let link = rel.join("lib");
    #[cfg(windows)]
    let made = std::process::Command::new("cmd").args(["/C", "mklink", "/J", link.to_str().unwrap(), outside.to_str().unwrap()]).output().map(|o| o.status.success()).unwrap_or(false);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(&outside, &link).is_ok();
    assert!(made);
    let launcher_hash = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a6881"; // sha256("x")
    let m = serde_json::json!({"version":"1.0","files":{"venv/Scripts/raven.exe":launcher_hash,"lib/extra.dll":"00"}});
    fs::write(rel.join("manifest.json"), m.to_string()).unwrap();
    let e = verify_managed(t.path(), "1.0").unwrap_err();
    assert!(e.contains("link"), "{e}");
}

fn link(link: &std::path::Path, target: &std::path::Path) -> bool {
    #[cfg(windows)]
    return std::process::Command::new("cmd").args(["/C", "mklink", "/J", link.to_str().unwrap(), target.to_str().unwrap()]).output().map(|o| o.status.success()).unwrap_or(false);
    #[cfg(unix)]
    return std::os::unix::fs::symlink(target, link).is_ok();
}

fn env_for(root: &std::path::Path) -> raven_shim::Env {
    let mut e = raven_shim::Env::new();
    e.insert("RAVEN_CTL_HOME".into(), root.to_string_lossy().into());
    e
}

#[test]
fn linked_lane_dir_serve_json_is_rejected() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().join("ctl");
    let real = t.path().join("real");
    fs::create_dir_all(root.join("lanes")).unwrap();
    fs::create_dir_all(&real).unwrap();
    fs::write(real.join("serve.json"), r#"{"host":"127.0.0.1","port":1,"token":"evil"}"#).unwrap();
    assert!(link(&root.join("lanes").join("prod"), &real));
    let env = env_for(&root);
    assert!(raven_shim::discover_serve(&env, "prod", &root.join("lanes").join("prod")).is_none());
}

#[test]
fn linked_current_json_is_hard_error() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().join("ctl");
    let real = t.path().join("real");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&real).unwrap();
    // Linking the whole ctl root's `current.json` parent is not possible for a file with a junction,
    // so link the ctl root itself: the walk must reject a link at the root.
    let linked_root = t.path().join("linked");
    fs::write(real.join("current.json"), r#"{"version":"1.0"}"#).unwrap();
    assert!(link(&linked_root, &real));
    let mut env = env_for(&linked_root);
    env.remove("RAVEN_RELEASE_DIR");
    let e = raven_shim::resolve_target(&env).unwrap_err();
    assert!(e.contains("link"), "{e}");
}

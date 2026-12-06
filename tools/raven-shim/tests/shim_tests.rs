use raven_shim::*;
use std::fs;

fn env(pairs: &[(&str, &str)]) -> Env {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}
fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

fn sha(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

/// Stage `<root>/releases/<ver>` with a manifest covering the launcher; point current.json at it.
fn stage(root: &std::path::Path, ver: &str) -> std::path::PathBuf {
    let rel = root.join("releases").join(ver);
    fs::create_dir_all(rel.join("venv").join("Scripts")).unwrap();
    fs::write(rel.join("venv").join("Scripts").join("raven.exe"), b"x").unwrap();
    fs::write(
        rel.join("manifest.json"),
        serde_json::json!({"version": ver, "files": {"venv/Scripts/raven.exe": sha(b"x")}}).to_string(),
    )
    .unwrap();
    fs::write(root.join("current.json"), serde_json::json!({"version": ver}).to_string()).unwrap();
    rel
}

#[test]
fn release_dir_env_wins_and_missing_exe_is_error() {
    let t = tempfile::tempdir().unwrap();
    let rd = t.path().join("r1");
    fs::create_dir_all(rd.join("venv").join("Scripts")).unwrap();
    fs::write(rd.join("venv").join("Scripts").join("raven.exe"), b"x").unwrap();
    let e = env(&[("RAVEN_RELEASE_DIR", rd.to_str().unwrap()), ("RAVEN_LEGACY_EXE", "x.exe")]);
    assert!(resolve_target(&e).unwrap().ends_with("raven.exe"));
    let e = env(&[("RAVEN_RELEASE_DIR", "Z:\nope"), ("RAVEN_LEGACY_EXE", "x.exe")]);
    assert!(resolve_target(&e).is_err());
}

#[test]
fn current_json_resolves_verified_release() {
    let t = tempfile::tempdir().unwrap();
    let rel = stage(t.path(), "1.0");
    let e = env(&[("RAVEN_CTL_HOME", t.path().to_str().unwrap())]);
    assert!(resolve_target(&e).unwrap().starts_with(&rel));
}

#[test]
fn tampered_launcher_hash_is_rejected_without_legacy_fallback() {
    let t = tempfile::tempdir().unwrap();
    let rel = stage(t.path(), "1.0");
    fs::write(rel.join("venv").join("Scripts").join("raven.exe"), b"evil").unwrap();
    let e = env(&[("RAVEN_CTL_HOME", t.path().to_str().unwrap()), ("RAVEN_LEGACY_EXE", "l.exe")]);
    assert!(resolve_target(&e).unwrap_err().contains("hash mismatch"));
}

#[test]
fn bad_versions_and_stale_pointer_are_rejected() {
    let t = tempfile::tempdir().unwrap();
    let e = env(&[("RAVEN_CTL_HOME", t.path().to_str().unwrap()), ("RAVEN_LEGACY_EXE", "l.exe")]);
    for v in ["..", ".", "../x", "a/b", ""] {
        fs::write(t.path().join("current.json"), serde_json::json!({"version": v}).to_string()).unwrap();
        assert!(resolve_target(&e).is_err(), "{v:?}");
    }
    fs::write(t.path().join("current.json"), r#"{"version":"gone"}"#).unwrap();
    assert!(resolve_target(&e).is_err(), "stale pointer must not fall back");
}

#[test]
fn escaping_link_in_release_is_rejected() {
    let t = tempfile::tempdir().unwrap();
    let rel = stage(t.path(), "1.0");
    let outside = t.path().join("outside");
    fs::create_dir_all(outside.join("Scripts")).unwrap();
    fs::write(outside.join("Scripts").join("raven.exe"), b"x").unwrap();
    fs::remove_dir_all(rel.join("venv")).unwrap();
    #[cfg(windows)]
    let made = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J", rel.join("venv").to_str().unwrap(), outside.to_str().unwrap()])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(&outside, rel.join("venv")).is_ok();
    if !made {
        eprintln!("skip: cannot create link/junction");
        return;
    }
    let e = env(&[("RAVEN_CTL_HOME", t.path().to_str().unwrap())]);
    assert!(resolve_target(&e).unwrap_err().contains("link"));
}

#[test]
fn falls_back_to_legacy_only_when_current_json_absent() {
    let t = tempfile::tempdir().unwrap();
    let e = env(&[("RAVEN_CTL_HOME", t.path().to_str().unwrap()), ("RAVEN_LEGACY_EXE", "legacy.exe")]);
    assert_eq!(resolve_target(&e).unwrap().to_str().unwrap(), "legacy.exe");
    let e2 = env(&[("RAVEN_CTL_HOME", t.path().to_str().unwrap())]);
    assert!(resolve_target(&e2).is_err());
}

#[test]
fn lane_flag_extracted_and_resolved() {
    let e = env(&[("RAVEN_CTL_HOME", "C:\\ctl")]);
    let la = extract_lane(&s(&["tui", "--lane", "prod", "-x"]), &e).unwrap();
    assert_eq!(la.args, s(&["tui", "-x"]));
    assert_eq!(la.lane.as_deref(), Some("prod"));
    assert!(la.lane_dir.unwrap().to_string_lossy().ends_with("prod"));
    let la2 = extract_lane(&s(&["--lane=canary", "status"]), &e).unwrap();
    assert_eq!(la2.lane.as_deref(), Some("canary"));
}

#[test]
fn no_lane_leaves_env_untouched_and_rejects_bad_names() {
    let e = env(&[("RAVEN_CTL_HOME", "C:\\ctl")]);
    let la = extract_lane(&s(&["tui"]), &e).unwrap();
    assert!(la.lane_dir.is_none());
    assert!(extract_lane(&s(&["--lane", "../x"]), &e).is_err());
    assert!(extract_lane(&s(&["--lane"]), &e).is_err());
}

#[test]
fn serve_json_discovery() {
    let t = tempfile::tempdir().unwrap();
    let mut env = Env::new();
    env.insert("RAVEN_CTL_HOME".into(), t.path().to_string_lossy().into());
    let ld = t.path().join("lanes").join("prod");
    fs::create_dir_all(&ld).unwrap();
    fs::write(ld.join("serve.json"), r#"{"host":"127.0.0.1","port":18790,"token":"t"}"#).unwrap();
    assert_eq!(discover_serve(&env, "prod", &ld), Some(("127.0.0.1".into(), 18790, "t".into())));
    assert!(discover_serve(&env, "none", &t.path().join("lanes").join("none")).is_none());
}

#[test]
fn double_dash_stops_lane_parsing_and_lane_rules_match_proxy() {
    let env = Env::new();
    let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let r = raven_shim::extract_lane(&a(&["x", "--", "--lane", "other"]), &env).unwrap();
    assert_eq!(r.lane, None);
    assert_eq!(r.args, a(&["x", "--", "--lane", "other"]));
    for bad in ["A", "a_b", "-a", "a-"] {
        assert!(raven_shim::extract_lane(&a(&["--lane", bad]), &env).is_err(), "{bad}");
    }
    assert!(raven_shim::extract_lane(&a(&["--lane", "ok-1"]), &env).is_ok());
}

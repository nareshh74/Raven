//! Round-10 fixes: held rollback restore, missing-active refusal, no-replace claim, no-follow copy.
mod common;
use raven_ctl::ctl::Ctl;
use raven_ctl::everos::Everos;
use raven_ctl::fsm::*;
use raven_ctl::release;
use raven_ctl::state::*;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Log = Arc<Mutex<Vec<String>>>;

fn slot(rel: &str, role: Role, epoch: u64) -> Slot {
    Slot { pid: 7, boot_id: format!("boot-{rel}"), port: 9000 + rel.as_bytes()[0] as u16 * 10, slot_dir: "s".into(), lane_dir: "l".into(), release: rel.into(), role, epoch, process_start_id: Some(1) }
}
fn cfg() -> Config {
    Config { ready_attempts: 2, drain_attempts: 2, poll: Duration::from_millis(1) }
}

#[derive(Default)]
struct Mock {
    roles: Mutex<std::collections::HashMap<String, (String, u64)>>,
    fail_demote: bool,
}
impl Slots for Mock {
    fn spawn(&self, _: &str, rel: &str, role: Role, e: u64) -> Result<Slot, String> { Ok(slot(rel, role, e)) }
    fn health(&self, s: &Slot) -> Result<String, String> { Ok(format!("boot-{}", s.release)) }
    fn drain_status(&self, _: &Slot) -> Result<DrainStatus, String> { Ok(DrainStatus::default()) }
    fn demote(&self, s: &Slot) -> Result<DemoteReply, String> {
        if let Some(r) = self.roles.lock().unwrap().get_mut(&s.release) { r.0 = "draining".into(); }
        if self.fail_demote { return Err("demote reply lost".into()); }
        Ok(DemoteReply { ok: true, busy: false })
    }
    fn promote(&self, s: &Slot, e: u64) -> Result<(), String> {
        self.roles.lock().unwrap().insert(s.release.clone(), ("active".into(), e));
        Ok(())
    }
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> {
        let (role, epoch) = self.roles.lock().unwrap().get(&s.release).cloned().ok_or("unknown")?;
        Ok(SlotIdentity { boot_id: format!("boot-{}", s.release), role, epoch, pid: 7, ready: true })
    }
    fn stop(&self, _: &Slot) -> Result<(), String> { Ok(()) }
}

#[derive(Default)]
struct Px {
    log: Log,
    fail_flip_port: Option<u16>,
    fail_release: bool,
}
impl Proxy for Px {
    fn hold(&self, _: &str) -> Result<(), String> { self.log.lock().unwrap().push("hold".into()); Ok(()) }
    fn release(&self, _: &str) -> Result<(), String> {
        self.log.lock().unwrap().push("release".into());
        if self.fail_release { Err("ambiguous".into()) } else { Ok(()) }
    }
    fn flip(&self, _: &str, p: u16) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("flip:{p}"));
        if self.fail_flip_port == Some(p) { Err("lost reply".into()) } else { Ok(()) }
    }
    fn flip_held(&self, _: &str, p: u16) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("flip_held:{p}"));
        Ok(())
    }
    fn disconnect_streams(&self, _: &str) -> Result<(), String> { Ok(()) }
}

fn lane_old_new() -> LaneState {
    LaneState {
        lane: "prod".into(),
        active: Some(slot("1.0", Role::Active, 3)),
        standby: Some(slot("2.0", Role::Standby, 3)),
        epoch: 3,
        ..Default::default()
    }
}
fn mock() -> Mock {
    let m = Mock::default();
    m.roles.lock().unwrap().insert("1.0".into(), ("active".into(), 3));
    m.roles.lock().unwrap().insert("2.0".into(), ("standby".into(), 3));
    m
}
fn restore_px(log: &Log, fail_release: bool) -> Px {
    // candidate flip fails -> rollback path restores the old slot
    Px { log: log.clone(), fail_flip_port: Some(slot("2.0", Role::Active, 1).port), fail_release }
}
fn pos(l: &[String], w: &str) -> usize {
    l.iter().position(|x| x == w).unwrap_or_else(|| panic!("{w} not in {l:?}"))
}

#[test]
fn rollback_restores_old_upstream_while_held_then_releases() {
    let log: Log = Default::default();
    let o = rollback_with(&mock(), &restore_px(&log, false), &lane_old_new(), &cfg(), &|_| Ok(()));
    let l = log.lock().unwrap().clone();
    let old = slot("1.0", Role::Active, 3).port;
    assert!(pos(&l, &format!("flip_held:{old}")) < pos(&l, "release"), "{l:?}");
    assert!(!l.contains(&format!("flip:{old}")), "unheld restore flip: {l:?}");
    assert_eq!(o.result, ResultKind::RolledBack, "{o:?}");
}

#[test]
fn ambiguous_release_reasserts_hold_and_keeps_intent() {
    let log: Log = Default::default();
    let o = rollback_with(&mock(), &restore_px(&log, true), &lane_old_new(), &cfg(), &|_| Ok(()));
    let l = log.lock().unwrap().clone();
    assert!(l.iter().rposition(|x| x == "hold").unwrap() > pos(&l, "release"), "{l:?}");
    assert_eq!(o.result, ResultKind::RecoveryFailed, "{o:?}");
    assert!(o.lane.cutover_in_progress);
}

#[test]
fn demote_error_restores_old_while_held_then_releases() {
    let m = Mock { fail_demote: true, ..mock() };
    let px = Px::default();
    let o = rollback_with(&m, &px, &lane_old_new(), &cfg(), &|_| Ok(()));
    let old = slot("1.0", Role::Active, 3).port;
    assert_eq!(*px.log.lock().unwrap(), vec!["hold".into(), format!("flip_held:{old}"), "release".into()]);
    assert_eq!(o.result, ResultKind::SafeAbort, "{o:?}");
    assert!(!o.lane.cutover_in_progress);
}

#[test]
fn demote_error_and_ambiguous_release_reasserts_hold_and_keeps_intent() {
    let m = Mock { fail_demote: true, ..mock() };
    let px = Px { fail_release: true, ..Default::default() };
    let o = rollback_with(&m, &px, &lane_old_new(), &cfg(), &|_| Ok(()));
    let old = slot("1.0", Role::Active, 3).port;
    assert_eq!(*px.log.lock().unwrap(), vec!["hold".into(), format!("flip_held:{old}"), "release".into(), "hold".into()]);
    assert_eq!(o.result, ResultKind::RecoveryFailed, "{o:?}");
    assert!(o.lane.cutover_in_progress);
    assert!(o.error.unwrap().contains("release hold"));
}

fn ctl_with(root: &Path, lane: LaneState) -> Ctl {
    let mut st = State::default();
    st.lanes.insert("prod".into(), lane);
    Ctl {
        root: root.into(), token: "t".into(), proxy_host: "127.0.0.1".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(mock()), proxy: Box::new(Px::default()),
        everos: Everos::new(1, None), cfg: cfg(), state: Mutex::new(st), cutover_lock: Mutex::new(()),
    }
}

#[test]
fn cutover_without_active_slot_is_refused_before_intent_is_set() {
    let t = common::tmp();
    let mut lane = lane_old_new();
    lane.active = None;
    let ctl = ctl_with(t.path(), lane);
    let e = ctl.rollback("prod").unwrap_err();
    assert!(e.contains("no active"), "{e}");
    assert!(!ctl.lane("prod").cutover_in_progress);
}

fn mk_venv(p: &Path) {
    std::fs::create_dir_all(p.join("Scripts")).unwrap();
    std::fs::write(p.join("Scripts").join("raven.exe"), b"x").unwrap();
}
#[cfg(windows)]
fn link_dir(link: &Path, target: &Path) {
    let o = std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(link).arg(target).output().unwrap();
    assert!(o.status.success());
}
#[cfg(not(windows))]
fn link_dir(link: &Path, target: &Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

#[test]
fn claim_never_replaces_an_existing_version_dir() {
    let t = common::tmp();
    let (stage, dir) = (t.path().join("stage"), t.path().join("1.0"));
    std::fs::create_dir(&stage).unwrap();
    std::fs::write(stage.join("f"), b"x").unwrap();
    std::fs::create_dir(&dir).unwrap(); // empty: POSIX rename would silently replace it
    assert!(release::claim_version_dir(&stage, &dir).is_err());
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none(), "existing dir was replaced");
    assert!(stage.join("f").exists());
}

#[test]
fn copy_rejects_link_swapped_in_after_verification() {
    let t = common::tmp();
    let (src, outside) = (t.path().join("src"), t.path().join("outside"));
    mk_venv(&src);
    mk_venv(&outside);
    link_dir(&src.join("swapped"), &outside);
    let e = release::copy_tree(&src, &t.path().join("dst")).unwrap_err();
    assert!(e.to_string().contains("link") || e.raw_os_error().is_some(), "{e}");
    assert!(!t.path().join("dst").join("swapped").join("Scripts").exists(), "followed link");
}

#[test]
fn copy_walks_real_multilevel_source_and_nested_entries() {
    let t = common::tmp();
    let root = std::fs::canonicalize(t.path()).unwrap();
    let src = root.join("ancestor").join("parent").join("venv");
    mk_venv(&src);
    let nested = src.join("Lib").join("site-packages").join("package");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(nested.join("module.py"), b"package contents").unwrap();
    let dst = root.join("dst");
    release::copy_tree(&src, &dst).unwrap();
    assert_eq!(std::fs::read(dst.join("Scripts").join("raven.exe")).unwrap(), b"x");
    assert_eq!(std::fs::read(dst.join("Lib").join("site-packages").join("package").join("module.py")).unwrap(), b"package contents");
}

#[test]
fn copy_rejects_junction_or_symlink_ancestor() {
    let t = common::tmp();
    let root = std::fs::canonicalize(t.path()).unwrap();
    let outside = root.join("outside");
    mk_venv(&outside.join("parent").join("venv"));
    let linked = root.join("linked");
    link_dir(&linked, &outside);
    let dst = root.join("dst");
    assert!(release::copy_tree(&linked.join("parent").join("venv"), &dst).is_err());
    assert!(!dst.join("Scripts").join("raven.exe").exists());
}

#[test]
#[cfg_attr(windows, ignore = "requires Windows symlink privilege or Developer Mode")]
fn copy_rejects_symlink_leaf_file() {
    let t = common::tmp();
    let src = t.path().join("src");
    std::fs::create_dir(&src).unwrap();
    let outside = t.path().join("outside.exe");
    std::fs::write(&outside, b"outside contents").unwrap();
    #[cfg(windows)]
    std::os::windows::fs::symlink_file(&outside, src.join("raven.exe")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, src.join("raven.exe")).unwrap();
    let dst = t.path().join("dst");
    assert!(release::copy_tree(&src, &dst).is_err());
    assert!(!dst.join("raven.exe").exists());
}

#[cfg(windows)]
#[test]
fn copy_rejects_reparse_leaf_file_without_symlink_privilege() {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    #[link(name = "kernel32")]
    extern "system" {
        fn DeviceIoControl(device: *mut c_void, code: u32, input: *const c_void, input_len: u32,
            output: *mut c_void, output_len: u32, returned: *mut u32, overlapped: *mut c_void) -> i32;
    }
    let t = common::tmp();
    let src = t.path().join("src");
    std::fs::create_dir(&src).unwrap();
    let file = std::fs::File::create(src.join("raven.exe")).unwrap();
    // A non-Microsoft GUID reparse tag exercises the file-attribute rejection without symlink privilege.
    let mut reparse = [0u8; 24];
    reparse[..4].copy_from_slice(&0x42u32.to_le_bytes());
    reparse[8..].copy_from_slice(&[1; 16]);
    let mut returned = 0;
    let ok = unsafe {
        DeviceIoControl(file.as_raw_handle(), 0x900A4, reparse.as_ptr().cast(), reparse.len() as u32,
            std::ptr::null_mut(), 0, &mut returned, std::ptr::null_mut())
    };
    assert_ne!(ok, 0, "set file reparse point: {}", std::io::Error::last_os_error());
    drop(file);
    let dst = t.path().join("dst");
    let error = release::copy_tree(&src, &dst).unwrap_err();
    assert!(error.to_string().contains("link"), "{error}");
    assert!(!dst.join("raven.exe").exists());
}

#[test]
fn duplicate_version_build_keeps_existing_release_intact() {
    let t = common::tmp();
    let root = std::fs::canonicalize(t.path()).unwrap();
    let src = root.join("src");
    let root = root.join("ctl");
    mk_venv(&src);
    if common::build_ok(&root, "1.0", &src, None).is_none() { return; }
    let dir = release::release_dir(&root, "1.0");
    let manifest = std::fs::read(dir.join("manifest.json")).unwrap();
    std::fs::write(src.join("Scripts").join("raven.exe"), b"replacement").unwrap();
    assert!(release::build(&root, "1.0", &src, None).unwrap_err().contains("immutable"));
    assert_eq!(std::fs::read(dir.join("manifest.json")).unwrap(), manifest);
    assert_eq!(std::fs::read(dir.join("venv").join("Scripts").join("raven.exe")).unwrap(), b"x");
    assert!(release::verify(&root, "1.0").unwrap().is_empty());
}

#[cfg(unix)]
#[test]
fn release_preserves_venv_and_skillpack_executable_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let t = common::tmp();
    let root = std::fs::canonicalize(t.path()).unwrap();
    let src = root.join("src");
    mk_venv(&src);
    let executable = src.join("Scripts").join("raven.exe");
    let skillpack = root.join("skillpack");
    std::fs::write(&skillpack, b"skillpack").unwrap();
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o751)).unwrap();
    std::fs::set_permissions(&skillpack, std::fs::Permissions::from_mode(0o711)).unwrap();
    let ctl = root.join("ctl");
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let e = release::build(&ctl, "1.0", &src, Some(&skillpack)).unwrap_err();
        assert!(e.contains("atomic no-replace directory rename unavailable"), "{e}");
        return;
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
    if common::build_ok(&ctl, "1.0", &src, Some(&skillpack)).is_none() { return; }
    let dir = release::release_dir(&ctl, "1.0");
    assert_eq!(std::fs::metadata(dir.join("venv").join("Scripts").join("raven.exe")).unwrap().permissions().mode() & 0o777, 0o751);
    assert_eq!(std::fs::metadata(dir.join("bin").join("raven-skillpack.exe")).unwrap().permissions().mode() & 0o777, 0o711);
    }
}

#[test]
fn concurrent_version_claim_publishes_exactly_one_complete_tree() {
    let t = common::tmp();
    let dest = t.path().join("1.0");
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let mut builds = Vec::new();
    for version in ["first", "second"] {
        let stage = t.path().join(version);
        std::fs::create_dir(&stage).unwrap();
        std::fs::write(stage.join(version), version).unwrap();
        let (dest, barrier) = (dest.clone(), barrier.clone());
        builds.push(std::thread::spawn(move || {
            barrier.wait();
            (release::claim_version_dir(&stage, &dest), stage, version)
        }));
    }
    let results: Vec<_> = builds.into_iter().map(|b| b.join().unwrap()).collect();
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    {
        assert_eq!(results.iter().filter(|(r, _, _)| r.is_ok()).count(), 1);
        let (_, winner_stage, winner) = results.iter().find(|(r, _, _)| r.is_ok()).unwrap();
        let (error, loser_stage, loser) = results.iter().find(|(r, _, _)| r.is_err()).unwrap();
        assert_eq!(error.as_ref().unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
        assert!(!winner_stage.exists());
        assert_eq!(std::fs::read(dest.join(winner)).unwrap(), winner.as_bytes());
        assert!(loser_stage.join(loser).exists());
        assert!(!dest.join(loser).exists());
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        for (result, stage, version) in &results {
            assert_eq!(result.as_ref().unwrap_err().kind(), std::io::ErrorKind::Unsupported);
            assert!(stage.join(version).exists());
        }
        assert!(!dest.exists());
    }
}

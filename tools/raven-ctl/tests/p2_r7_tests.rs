//! Round-7 fixes: Job-Object worker adoption, verify_active gates, held-proxy recovery,
//! source-link rejection, re-adopted stop strictness, all-dead clear, persist-before-flip.
mod common;
use raven_ctl::ctl::Ctl;
use raven_ctl::everos::Everos;
use raven_ctl::fsm::*;
use raven_ctl::real::{await_worker, stop_slot};
use raven_ctl::state::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Log = Arc<Mutex<Vec<String>>>;

fn slot(rel: &str, role: Role, epoch: u64) -> Slot {
    Slot { pid: 7, boot_id: format!("boot-{rel}"), port: 9000 + rel.as_bytes()[0] as u16 * 10, slot_dir: "s".into(), lane_dir: "l".into(), release: rel.into(), role, epoch, process_start_id: Some(1) }
}
fn cfg() -> Config {
    Config { ready_attempts: 2, drain_attempts: 2, poll: Duration::from_millis(1) }
}
fn id(boot: &str, role: &str, epoch: u64, pid: u32) -> SlotIdentity {
    SlotIdentity { boot_id: boot.into(), role: role.into(), epoch, pid, ready: true }
}

#[derive(Default, Clone)]
struct K {
    old_never_active: bool, // promote(1.0) "succeeds" but identity never becomes active
    demote_busy: bool,
    new_low_epoch: bool, // promote(2.0) "ok" but reports a lower epoch
    new_not_active: bool, // promote(2.0) "ok" but never becomes active
    alive: Option<bool>,
}
struct Mock {
    roles: Mutex<HashMap<String, (String, u64)>>,
    log: Log,
    k: K,
}
impl Slots for Mock {
    fn spawn(&self, _: &str, rel: &str, role: Role, e: u64) -> Result<Slot, String> {
        let shown = if self.k.new_not_active { "standby" } else { role.as_str() };
        self.roles.lock().unwrap().insert(rel.into(), (shown.into(), e));
        Ok(slot(rel, role, e))
    }
    fn health(&self, s: &Slot) -> Result<String, String> { Ok(format!("boot-{}", s.release)) }
    fn drain_status(&self, _: &Slot) -> Result<DrainStatus, String> { Ok(DrainStatus::default()) }
    fn demote(&self, s: &Slot) -> Result<DemoteReply, String> {
        if self.k.demote_busy {
            return Ok(DemoteReply { ok: false, busy: true });
        }
        self.roles.lock().unwrap().get_mut(&s.release).unwrap().0 = "draining".into();
        Ok(DemoteReply { ok: true, busy: false })
    }
    fn promote(&self, s: &Slot, e: u64) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("promote:{}:{e}", s.release));
        if (s.release == "1.0" && self.k.old_never_active) || (s.release == "2.0" && self.k.new_not_active) {
            return Ok(());
        }
        let e = if s.release == "2.0" && self.k.new_low_epoch { e - 1 } else { e };
        self.roles.lock().unwrap().insert(s.release.clone(), ("active".into(), e));
        Ok(())
    }
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> {
        let (role, epoch) = self.roles.lock().unwrap().get(&s.release).cloned().ok_or("unknown")?;
        Ok(id(&format!("boot-{}", s.release), &role, epoch, 7)) // the real process is pid 7
    }
    fn stop(&self, s: &Slot) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("stop:{}", s.release));
        Ok(())
    }
    fn is_alive(&self, _: &Slot) -> Result<bool, String> { self.k.alive.ok_or_else(|| "unknown".into()) }
}
struct Px {
    log: Log,
    fail_clear: bool,
    disk: Option<PathBuf>,
}
impl Proxy for Px {
    fn hold(&self, _: &str) -> Result<(), String> { self.log.lock().unwrap().push("hold".into()); Ok(()) }
    fn release(&self, _: &str) -> Result<(), String> { self.log.lock().unwrap().push("release".into()); Ok(()) }
    fn flip(&self, _: &str, p: u16) -> Result<(), String> {
        let tag = match &self.disk {
            Some(root) => {
                let l = State::load(root).lanes.get("prod").cloned().unwrap_or_default();
                format!("flip:{p}:disk_cutover={}:cand={}", l.cutover_in_progress, l.candidate.is_some())
            }
            None => format!("flip:{p}"),
        };
        self.log.lock().unwrap().push(tag);
        Ok(())
    }
    fn flip_held(&self, _: &str, p: u16) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("flip_held:{p}"));
        Ok(())
    }
    fn disconnect_streams(&self, _: &str) -> Result<(), String> { Ok(()) }
    fn clear(&self, _: &str) -> Result<(), String> {
        if self.fail_clear { Err("clear boom".into()) } else { Ok(()) }
    }
}
fn ctl_with(root: &Path, lane: Option<LaneState>, roles: &[(&str, &str, u64)], k: K, fail_clear: bool) -> (Ctl, Log) {
    let log: Log = Default::default();
    let mut st = State::default();
    if let Some(l) = lane {
        st.lanes.insert("prod".into(), l);
    }
    let _ = st.save(root);
    let map = roles.iter().map(|(r, role, e)| (r.to_string(), (role.to_string(), *e))).collect();
    let ctl = Ctl {
        root: root.into(), token: "t".into(), proxy_host: "127.0.0.1".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(Mock { roles: Mutex::new(map), log: log.clone(), k }),
        proxy: Box::new(Px { log: log.clone(), fail_clear, disk: Some(root.into()) }),
        everos: Everos::new(1, None), cfg: cfg(), state: Mutex::new(st), cutover_lock: Mutex::new(()),
    };
    (ctl, log)
}
fn lane1() -> LaneState {
    LaneState { lane: "prod".into(), active: Some(slot("1.0", Role::Active, 3)), epoch: 3, ..Default::default() }
}
fn mock(log: &Log, k: K, roles: &[(&str, &str, u64)]) -> Mock {
    Mock { roles: Mutex::new(roles.iter().map(|(r, a, e)| (r.to_string(), (a.to_string(), *e))).collect()), log: log.clone(), k }
}
fn px(log: &Log) -> Px {
    Px { log: log.clone(), fail_clear: false, disk: None }
}
/// `release::current` only needs current.json naming a version; the mock spawns it.
fn release_fixture(root: &Path) {
    std::fs::write(root.join("current.json"), r#"{"version":"2.0"}"#).unwrap();
}

// ---- 0: Job Object / trampoline pid acceptance ----
#[test]
fn await_worker_accepts_spawned_pid_or_job_member_and_rejects_others() {
    let (t, p) = (Duration::from_millis(100), Duration::from_millis(1));
    // trampoline 100 spawned; /health reports worker 200 that IS in the job
    assert_eq!(await_worker(100, t, p, &|| Some(id("b", "standby", 1, 200)), &|pid| pid == 200, &|| false).unwrap().pid, 200);
    assert_eq!(await_worker(100, t, p, &|| Some(id("b", "standby", 1, 100)), &|_| false, &|| false).unwrap().pid, 100);
    // foreign pid (not in the job) is never accepted
    assert!(await_worker(100, t, p, &|| Some(id("b", "standby", 1, 300)), &|_| false, &|| false).unwrap_err().contains("not spawned pid"));
    // empty boot_id / role never accepted
    assert!(await_worker(100, t, p, &|| Some(id("", "standby", 1, 100)), &|_| true, &|| false).is_err());
    assert!(await_worker(100, t, p, &|| Some(id("b", "", 1, 100)), &|_| true, &|| false).is_err());
    assert!(await_worker(100, t, p, &|| None, &|_| false, &|| true).unwrap_err().contains("exited"));
}

#[cfg(windows)]
#[test]
fn job_object_terminates_trampoline_and_worker_tree() {
    // cmd (trampoline) -> ping (worker): TerminateJobObject kills both.
    let mut cmd = std::process::Command::new("cmd");
    cmd.args(["/C", "ping -n 60 127.0.0.1 >NUL"]).stdout(std::process::Stdio::null());
    let child = cmd.spawn().unwrap();
    let job = raven_ctl::real::attach_job(&child).unwrap();
    let mut held = raven_ctl::real::Held { proc: raven_ctl::real::ProcHandle::Std(child), job: Some(job) };
    let s = Slot { pid: held.proc.id(), boot_id: "b".into(), ..slot("1.0", Role::Standby, 1) };
    std::thread::sleep(Duration::from_millis(500));
    let r = stop_slot(&s, Some(&mut held), &|p| raven_ctl::real::pid_alive(p), &|_| None, &|_, _| panic!("no pid kill"), Duration::from_secs(5));
    assert!(r.is_ok(), "{r:?}");
    assert!(held.proc.exited().unwrap());
}

// ---- 1: verify_active gates ----
#[test]
fn verify_active_requires_boot_id_role_epoch_and_pid() {
    let t = common::tmp();
    let (ctl, _) = ctl_with(t.path(), Some(lane1()), &[("1.0", "active", 3)], K::default(), false);
    let s = slot("1.0", Role::Active, 3);
    assert!(verify_active(&*ctl.slots, &s, 3).is_ok());
    assert!(verify_active(&*ctl.slots, &s, 4).unwrap_err().contains("epoch"));
    assert!(verify_active(&*ctl.slots, &Slot { boot_id: String::new(), ..s.clone() }, 3).unwrap_err().contains("boot_id"));
    assert!(verify_active(&*ctl.slots, &Slot { pid: 8, ..s.clone() }, 3).is_err());
}

#[test]
fn normal_reconcile_does_not_flip_unverified_active() {
    let t = common::tmp();
    let (ctl, log) = ctl_with(t.path(), Some(lane1()), &[("1.0", "draining", 3)], K::default(), false);
    assert!(ctl.reconcile("prod").is_err());
    assert!(!log.lock().unwrap().iter().any(|x| x.starts_with("flip")), "{:?}", log.lock().unwrap());
}

#[test]
fn fresh_start_with_unverified_promote_never_flips() {
    let t = common::tmp();
    release_fixture(t.path());
    let (ctl, log) = ctl_with(t.path(), None, &[], K { new_not_active: true, ..Default::default() }, false);
    assert!(ctl.ensure_lane("prod").is_err());
    let l = log.lock().unwrap().clone();
    assert!(!l.iter().any(|x| x.starts_with("flip")), "{l:?}");
    assert!(l.contains(&"stop:2.0".to_string()));
}

#[test]
fn fresh_ensure_lane_persists_intent_before_flip_then_clears_it() {
    let t = common::tmp();
    release_fixture(t.path());
    let (ctl, log) = ctl_with(t.path(), None, &[], K::default(), false);
    let l = ctl.ensure_lane("prod").unwrap();
    let flip = log.lock().unwrap().iter().find(|x| x.starts_with("flip")).cloned().unwrap();
    assert!(flip.contains("disk_cutover=true") && flip.contains("cand=true"), "not persisted before flip: {flip}");
    assert!(!l.cutover_in_progress && l.active.is_some() && l.target_epoch.is_none());
    let disk = State::load(t.path()).lanes.remove("prod").unwrap();
    assert!(!disk.cutover_in_progress && disk.active.is_some());
}

#[test]
fn fresh_ensure_lane_final_save_failure_keeps_flag_in_disk_and_memory() {
    struct Breaker(PathBuf);
    impl Proxy for Breaker {
        fn hold(&self, _: &str) -> Result<(), String> { Ok(()) }
        fn release(&self, _: &str) -> Result<(), String> { Ok(()) }
        fn flip(&self, _: &str, _: u16) -> Result<(), String> {
            let _ = std::fs::remove_file(State::path(&self.0));
            std::fs::create_dir(State::path(&self.0)).map_err(|e| e.to_string())
        }
        fn flip_held(&self, _: &str, _: u16) -> Result<(), String> { Ok(()) }
        fn disconnect_streams(&self, _: &str) -> Result<(), String> { Ok(()) }
    }
    let t = common::tmp();
    release_fixture(t.path());
    let (mut ctl, _) = ctl_with(t.path(), None, &[], K::default(), false);
    ctl.proxy = Box::new(Breaker(t.path().into()));
    assert!(ctl.ensure_lane("prod").is_err());
    assert!(ctl.lane("prod").cutover_in_progress, "memory must keep the flag");
}

#[test]
fn forward_cutover_requires_candidate_verified_at_target_epoch() {
    for k in [K { new_low_epoch: true, ..Default::default() }, K { new_not_active: true, ..Default::default() }] {
        let log: Log = Default::default();
        let o = upgrade(&mock(&log, k, &[("1.0", "active", 3)]), &px(&log), &lane1(), "2.0", &cfg());
        assert_ne!(o.result, ResultKind::Complete, "{:?}", o.error);
        let flip_new = format!("flip:{}", slot("2.0", Role::Active, 4).port);
        assert!(!log.lock().unwrap().iter().any(|x| x == &flip_new), "flipped to unverified candidate: {:?}", log.lock().unwrap());
    }
}

#[test]
fn pending_intent_persists_target_epoch_and_mid_cutover_enforces_it() {
    let saved: Mutex<Vec<LaneState>> = Default::default();
    let log: Log = Default::default();
    let _ = upgrade_with(&mock(&log, K::default(), &[("1.0", "active", 3)]), &px(&log), &lane1(), "2.0", &cfg(), &|l| {
        saved.lock().unwrap().push(l.clone());
        Ok(())
    });
    assert!(saved.lock().unwrap().iter().any(|l| l.target_epoch == Some(4) && l.cutover_in_progress));
    // Restart mid-cutover: candidate claims active at epoch 3 < target 4 => reconcile refuses it.
    let t = common::tmp();
    let mut l = lane1();
    l.cutover_in_progress = true;
    l.candidate = Some(slot("2.0", Role::Standby, 4));
    l.target_epoch = Some(4);
    let (ctl, log) = ctl_with(t.path(), Some(l), &[("1.0", "draining", 3), ("2.0", "active", 3)], K::default(), false);
    let e = ctl.reconcile("prod").unwrap_err();
    assert!(e.contains("epoch"), "{e}");
    assert!(!log.lock().unwrap().iter().any(|x| x.starts_with("flip")));
    assert!(ctl.lane("prod").cutover_in_progress);
}

// ---- 2: failed resume keeps proxy held ----
#[test]
fn failed_resume_old_keeps_traffic_held_and_reports_recovery_failed() {
    let log: Log = Default::default();
    let k = K { demote_busy: true, old_never_active: true, ..Default::default() };
    let m = mock(&log, k, &[("1.0", "draining", 3)]); // promote(1.0) is a no-op: never verifies active
    let o = upgrade(&m, &px(&log), &lane1(), "2.0", &cfg());
    assert_eq!(o.result, ResultKind::RecoveryFailed, "{:?}", o.error);
    let l = log.lock().unwrap().clone();
    assert!(l.contains(&"hold".to_string()));
    assert!(!l.iter().any(|x| x == "release"), "released while old unverified: {l:?}");
    assert!(!l.iter().any(|x| x == &format!("flip:{}", slot("1.0", Role::Active, 3).port) || x == &format!("flip_held:{}", slot("1.0", Role::Active, 3).port)), "{l:?}");
}

#[test]
fn failed_rollback_branch_keeps_traffic_held() {
    let log: Log = Default::default();
    let k = K { new_not_active: true, old_never_active: true, ..Default::default() };
    let o = upgrade(&mock(&log, k, &[("1.0", "active", 3)]), &px(&log), &lane1(), "2.0", &cfg());
    assert_eq!(o.result, ResultKind::RecoveryFailed, "{:?}", o.error);
    assert!(!log.lock().unwrap().iter().any(|x| x == "release"), "{:?}", log.lock().unwrap());
}

// ---- 3: source symlink rejection ----
fn mklink(link: &Path, target: &Path) -> bool {
    #[cfg(windows)]
    return std::process::Command::new("cmd").args(["/C", "mklink", "/J", link.to_str().unwrap(), target.to_str().unwrap()]).output().map(|o| o.status.success()).unwrap_or(false);
    #[cfg(unix)]
    return std::os::unix::fs::symlink(target, link).is_ok();
}

#[test]
fn release_build_rejects_linked_venv_source_and_skillpack() {
    let t = common::tmp();
    let outside = t.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("secret.txt"), "s").unwrap();
    let venv = t.path().join("venv");
    std::fs::create_dir_all(venv.join("Scripts")).unwrap();
    std::fs::write(venv.join("Scripts").join("raven.exe"), "x").unwrap();
    assert!(mklink(&venv.join("lib"), &outside));
    let root = t.path().join("ctl");
    let e = raven_ctl::release::build(&root, "1.0", &venv, None).unwrap_err();
    assert!(e.contains("link"), "{e}");
    assert!(!root.join("releases").join("1.0").exists(), "nothing staged");
    // linked venv root itself
    let linked_root = t.path().join("venv-link");
    assert!(mklink(&linked_root, &outside));
    assert!(raven_ctl::release::build(&root, "1.1", &linked_root, None).unwrap_err().contains("link"));
    // linked skillpack path
    let sp = t.path().join("sp");
    assert!(mklink(&sp, &outside));
    let clean = t.path().join("venv2");
    std::fs::create_dir_all(&clean).unwrap();
    std::fs::write(clean.join("a"), "x").unwrap();
    let e = raven_ctl::release::build(&root, "1.2", &clean, Some(&sp)).unwrap_err();
    assert!(e.contains("link"), "{e}");
    assert!(!root.join("releases").join("1.2").exists());
}

// ---- 4: re-adopted stop strictness ----
#[test]
fn readopted_stop_refuses_empty_boot_id_unreachable_health_and_mismatch_but_accepts_dead() {
    let s = Slot { pid: 42, process_start_id: Some(9), boot_id: "b".into(), ..slot("1.0", Role::Active, 1) };
    let ok = |_: u16| Some(id("b", "active", 1, 42));
    let nokill = |_: u32, _: u64| -> Result<(), String> { panic!("must not kill") };
    let d = Duration::from_millis(10);
    assert!(stop_slot(&Slot { boot_id: String::new(), ..s.clone() }, None, &|_| true, &ok, &nokill, d).unwrap_err().contains("boot_id"));
    assert!(stop_slot(&s, None, &|_| true, &|_| None, &nokill, d).unwrap_err().contains("unreachable"));
    assert!(stop_slot(&s, None, &|_| true, &|_| Some(id("x", "active", 1, 42)), &nokill, d).is_err());
    assert!(stop_slot(&s, None, &|_| true, &|_| Some(id("b", "active", 1, 43)), &nokill, d).is_err());
    assert!(stop_slot(&s, None, &|_| false, &|_| None, &nokill, d).is_ok(), "confirmed dead is fine");
    let alive = std::cell::Cell::new(true);
    assert!(stop_slot(&s, None, &|_| alive.get(), &ok, &|p, st| { assert_eq!((p, st), (42, 9)); alive.set(false); Ok(()) }, Duration::from_millis(50)).is_ok());
}

// ---- 5: all-dead reconcile clear failure ----
#[test]
fn all_dead_reconcile_aborts_when_proxy_clear_fails_and_keeps_flag() {
    let t = common::tmp();
    let mut l = lane1();
    l.cutover_in_progress = true;
    let (ctl, _) = ctl_with(t.path(), Some(l), &[], K { alive: Some(false), ..Default::default() }, true);
    let e = ctl.reconcile("prod").unwrap_err();
    assert!(e.contains("clear route"), "{e}");
    assert!(ctl.lane("prod").cutover_in_progress);
    assert!(State::load(t.path()).lanes.get("prod").unwrap().cutover_in_progress);
    assert!(ctl.lane("prod").active.is_some(), "lane not reset");
}

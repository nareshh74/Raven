//! Round-9 fixes: CREATE_SUSPENDED job spawn, ambiguous-flip recovery, final verify_active,
//! source-ancestor/atomic-staging release build, non-Windows liveness mapping.
mod common;
use raven_ctl::ctl::Ctl;
use raven_ctl::everos::Everos;
use raven_ctl::fsm::*;
use raven_ctl::real::{pid_state_from_kill, PidState};
use raven_ctl::release;
use raven_ctl::state::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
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
    log: Log,
    /// After the first drain_status call, identity() fails for this release.
    fail_identity_after_drain: Option<String>,
    drained: AtomicBool,
    fail_stop: bool,
}
impl Slots for Mock {
    fn spawn(&self, _: &str, rel: &str, role: Role, e: u64) -> Result<Slot, String> {
        self.roles.lock().unwrap().insert(rel.into(), (role.as_str().into(), e));
        Ok(slot(rel, role, e))
    }
    fn health(&self, s: &Slot) -> Result<String, String> { Ok(format!("boot-{}", s.release)) }
    fn drain_status(&self, _: &Slot) -> Result<DrainStatus, String> {
        self.drained.store(true, Ordering::SeqCst);
        Ok(DrainStatus::default())
    }
    fn demote(&self, s: &Slot) -> Result<DemoteReply, String> {
        self.log.lock().unwrap().push(format!("demote:{}", s.release));
        self.roles.lock().unwrap().get_mut(&s.release).unwrap().0 = "draining".into();
        Ok(DemoteReply { ok: true, busy: false })
    }
    fn promote(&self, s: &Slot, e: u64) -> Result<(), String> {
        self.roles.lock().unwrap().insert(s.release.clone(), ("active".into(), e));
        Ok(())
    }
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> {
        if self.drained.load(Ordering::SeqCst) && self.fail_identity_after_drain.as_deref() == Some(&s.release) {
            return Err("identity unreachable".into());
        }
        let (role, epoch) = self.roles.lock().unwrap().get(&s.release).cloned().ok_or("unknown")?;
        Ok(SlotIdentity { boot_id: format!("boot-{}", s.release), role, epoch, pid: 7, ready: true })
    }
    fn stop(&self, s: &Slot) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("stop:{}", s.release));
        if self.fail_stop { Err("stop boom".into()) } else { Ok(()) }
    }
    fn is_alive(&self, _: &Slot) -> Result<bool, String> { Ok(true) }
}

#[derive(Default)]
struct Px {
    log: Log,
    /// flip to this port fails (lost reply: treated as maybe applied)
    fail_flip_port: Option<u16>,
    fail_hold_after: Option<usize>, // hold calls beyond this count fail
    fail_clear: bool,
    holds: Mutex<usize>,
}
impl Proxy for Px {
    fn hold(&self, _: &str) -> Result<(), String> {
        let mut n = self.holds.lock().unwrap();
        *n += 1;
        self.log.lock().unwrap().push("hold".into());
        if self.fail_hold_after.map_or(false, |m| *n > m) { Err("hold boom".into()) } else { Ok(()) }
    }
    fn release(&self, _: &str) -> Result<(), String> { self.log.lock().unwrap().push("release".into()); Ok(()) }
    fn flip(&self, _: &str, p: u16) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("flip:{p}"));
        if self.fail_flip_port == Some(p) { Err("lost reply".into()) } else { Ok(()) }
    }
    fn flip_held(&self, _: &str, p: u16) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("flip_held:{p}"));
        if self.fail_flip_port == Some(p) { Err("lost reply".into()) } else { Ok(()) }
    }
    fn disconnect_streams(&self, _: &str) -> Result<(), String> { Ok(()) }
    fn clear(&self, _: &str) -> Result<(), String> {
        self.log.lock().unwrap().push("clear".into());
        if self.fail_clear { Err("clear boom".into()) } else { Ok(()) }
    }
}

fn two_slot_mock(log: &Log) -> Mock {
    let m = Mock { log: log.clone(), ..Default::default() };
    m.roles.lock().unwrap().insert("1.0".into(), ("active".into(), 3));
    m.roles.lock().unwrap().insert("2.0".into(), ("standby".into(), 3));
    m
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
fn pos(log: &[String], what: &str) -> usize {
    log.iter().position(|l| l == what).unwrap_or_else(|| panic!("{what} not in {log:?}"))
}

// ---- 2: ambiguous flip ----

#[test]
fn failed_candidate_flip_reasserts_hold_before_demoting_candidate() {
    let log: Log = Default::default();
    let (m, p) = (two_slot_mock(&log), Px { log: log.clone(), fail_flip_port: Some(slot("2.0", Role::Active, 1).port), ..Default::default() });
    let o = rollback_with(&m, &p, &lane_old_new(), &cfg(), &|_| Ok(()));
    let l = log.lock().unwrap().clone();
    // hold(initial) .. flip:2.0 fails .. hold(reassert) THEN demote:2.0 (candidate)
    let flip = pos(&l, &format!("flip:{}", slot("2.0", Role::Active, 1).port));
    let second_hold = l.iter().enumerate().filter(|(_, x)| *x == "hold").nth(1).map(|(i, _)| i).expect("second hold");
    let cand_demote = l.iter().rposition(|x| x == "demote:2.0").unwrap();
    assert!(flip < second_hold && second_hold < cand_demote, "{l:?}");
    assert_eq!(o.result, ResultKind::RolledBack, "{o:?}");
}

#[test]
fn failed_candidate_flip_and_failed_rehold_does_not_demote_candidate() {
    let log: Log = Default::default();
    let (m, p) = (two_slot_mock(&log), Px { log: log.clone(), fail_flip_port: Some(slot("2.0", Role::Active, 1).port), fail_hold_after: Some(1), ..Default::default() });
    let o = rollback_with(&m, &p, &lane_old_new(), &cfg(), &|_| Ok(()));
    assert_eq!(o.result, ResultKind::RecoveryFailed, "{o:?}");
    assert!(o.lane.cutover_in_progress);
    assert!(!log.lock().unwrap().iter().any(|x| x == "demote:2.0"), "candidate demoted without hold: {:?}", log.lock().unwrap());
}

fn fresh_ctl(root: &Path, log: &Log, px: Px) -> Option<Ctl> {
    let venv = root.join("src-venv");
    std::fs::create_dir_all(venv.join("Scripts")).unwrap();
    std::fs::write(venv.join("Scripts").join("raven.exe"), b"x").unwrap();
    common::build_ok(root, "2.0", &venv, None)?;
    release::activate(root, "2.0").unwrap();
    Some(Ctl {
        root: root.into(), token: "t".into(), proxy_host: "127.0.0.1".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(Mock { log: log.clone(), ..Default::default() }),
        proxy: Box::new(px),
        everos: Everos::new(1, None), cfg: cfg(), state: Mutex::new(State::default()), cutover_lock: Mutex::new(()),
    })
}

#[test]
fn fresh_ensure_lane_failed_flip_clears_route_before_stop() {
    let t = common::tmp();
    let log: Log = Default::default();
    let px = Px { log: log.clone(), fail_flip_port: Some(slot("2.0", Role::Active, 1).port), ..Default::default() };
    let Some(ctl) = fresh_ctl(t.path(), &log, px) else { return };
    assert!(ctl.ensure_lane("prod").is_err());
    let l = log.lock().unwrap().clone();
    assert!(pos(&l, "clear") < pos(&l, "stop:2.0"), "{l:?}");
    assert!(!ctl.lane("prod").cutover_in_progress);
}

#[test]
fn fresh_ensure_lane_failed_flip_and_failed_clear_keeps_slot_and_intent() {
    let t = common::tmp();
    let log: Log = Default::default();
    let px = Px { log: log.clone(), fail_flip_port: Some(slot("2.0", Role::Active, 1).port), fail_clear: true, ..Default::default() };
    let Some(ctl) = fresh_ctl(t.path(), &log, px) else { return };
    assert!(ctl.ensure_lane("prod").is_err());
    assert!(!log.lock().unwrap().iter().any(|x| x.starts_with("stop:")), "slot stopped while maybe routed");
    assert!(ctl.lane("prod").cutover_in_progress);
    assert!(State::load(t.path()).lanes.get("prod").unwrap().cutover_in_progress, "intent must stay on disk");
}

// ---- 3: final verify_active before clearing intent ----

#[test]
fn complete_with_failing_post_drain_verify_keeps_intent() {
    let t = common::tmp();
    let log: Log = Default::default();
    let mut m = two_slot_mock(&log);
    m.fail_identity_after_drain = Some("2.0".into()); // rollback target (new active) vanishes after drain
    let mut st = State::default();
    st.lanes.insert("prod".into(), lane_old_new());
    // rollback: active 1.0 -> warm 2.0
    let ctl = Ctl {
        root: t.path().into(), token: "t".into(), proxy_host: "127.0.0.1".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(m), proxy: Box::new(Px { log: log.clone(), ..Default::default() }),
        everos: Everos::new(1, None), cfg: cfg(), state: Mutex::new(st), cutover_lock: Mutex::new(()),
    };
    let o = ctl.rollback("prod").unwrap();
    assert_eq!(o.result, ResultKind::RecoveryFailed, "{o:?}");
    assert!(ctl.lane("prod").cutover_in_progress);
    assert!(State::load(t.path()).lanes.get("prod").unwrap().cutover_in_progress);
}

#[test]
fn complete_with_good_post_drain_verify_clears_intent() {
    let t = common::tmp();
    let log: Log = Default::default();
    let mut st = State::default();
    st.lanes.insert("prod".into(), lane_old_new());
    let ctl = Ctl {
        root: t.path().into(), token: "t".into(), proxy_host: "127.0.0.1".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(two_slot_mock(&log)), proxy: Box::new(Px { log: log.clone(), ..Default::default() }),
        everos: Everos::new(1, None), cfg: cfg(), state: Mutex::new(st), cutover_lock: Mutex::new(()),
    };
    let o = ctl.rollback("prod").unwrap();
    assert_eq!(o.result, ResultKind::Complete, "{o:?}");
    assert!(!ctl.lane("prod").cutover_in_progress);
}

// ---- 4: release source ancestors + atomic staging ----

fn mk_venv(p: &Path) {
    std::fs::create_dir_all(p.join("Scripts")).unwrap();
    std::fs::write(p.join("Scripts").join("raven.exe"), b"x").unwrap();
}
#[cfg(windows)]
fn link_dir(link: &Path, target: &Path) {
    let o = std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(link).arg(target).output().unwrap();
    assert!(o.status.success(), "mklink: {}", String::from_utf8_lossy(&o.stdout));
}
#[cfg(not(windows))]
fn link_dir(link: &Path, target: &Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

#[test]
fn linked_source_ancestor_is_rejected() {
    let t = common::tmp();
    let real = t.path().join("real");
    mk_venv(&real.join("venv"));
    let linked = t.path().join("linked");
    link_dir(&linked, &real);
    let e = release::build(&t.path().join("ctl"), "1.0", &linked.join("venv"), None).unwrap_err();
    assert!(e.contains("link"), "{e}");
    assert!(!t.path().join("ctl").join("releases").join("1.0").exists());
}

#[test]
fn linked_skillpack_ancestor_is_rejected() {
    let t = common::tmp();
    mk_venv(&t.path().join("venv"));
    let real = t.path().join("realbin");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::write(real.join("sp.exe"), b"x").unwrap();
    let linked = t.path().join("linkedbin");
    link_dir(&linked, &real);
    let e = release::build(&t.path().join("ctl"), "1.0", &t.path().join("venv"), Some(&linked.join("sp.exe"))).unwrap_err();
    assert!(e.contains("link"), "{e}");
}

#[test]
fn build_stages_atomically_and_refuses_existing_version() {
    let t = common::tmp();
    mk_venv(&t.path().join("venv"));
    let ctl = t.path().join("ctl");
    if common::build_ok(&ctl, "1.0", &t.path().join("venv"), None).is_none() { return; }
    let e = release::build(&ctl, "1.0", &t.path().join("venv"), None).unwrap_err();
    assert!(e.contains("already exists"), "{e}");
    let leftovers: Vec<_> = std::fs::read_dir(ctl.join("releases")).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(leftovers, vec!["1.0".to_string()], "no staging dir may remain");
    assert!(release::verify(&ctl, "1.0").is_ok());
}

#[test]
fn preexisting_destination_dir_is_never_reused() {
    let t = common::tmp();
    mk_venv(&t.path().join("venv"));
    let ctl = t.path().join("ctl");
    std::fs::create_dir_all(ctl.join("releases").join("1.0")).unwrap(); // planted, no manifest
    let e = release::build(&ctl, "1.0", &t.path().join("venv"), None).unwrap_err();
    assert!(e.contains("already exists"), "{e}");
}

// ---- 5: liveness mapping ----

#[test]
fn kill0_errors_map_to_liveness() {
    assert_eq!(pid_state_from_kill(Ok(())), PidState::Alive);
    assert_eq!(pid_state_from_kill(Err(Some(1))), PidState::Alive); // EPERM
    assert_eq!(pid_state_from_kill(Err(Some(3))), PidState::Dead); // ESRCH
    assert_eq!(pid_state_from_kill(Err(Some(22))), PidState::Unknown); // EINVAL
    assert_eq!(pid_state_from_kill(Err(None)), PidState::Unknown);
}

// ---- 1: real Windows CREATE_SUSPENDED job ----

#[cfg(windows)]
#[test]
fn suspended_spawn_puts_whole_tree_in_job_and_terminate_kills_it() {
    use raven_ctl::real::*;
    let t = common::tmp();
    let mut cmd = std::process::Command::new("cmd.exe");
    cmd.args(["/c", "ping -n 60 127.0.0.1 >nul & ping -n 60 127.0.0.1 >nul"]).env("R9_MARK", "a b\"c").current_dir(t.path());
    let (mut proc, job) = spawn_in_job(&cmd, &t.path().join("slot.log")).expect("spawn_in_job");
    let root_pid = proc.id();
    // wait for cmd to start its grandchild
    let mut pids = Vec::new();
    for _ in 0..100 {
        pids = job_pids(&job);
        if pids.len() >= 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(pids.contains(&root_pid) && pids.len() >= 2, "job members {pids:?}");
    for p in &pids {
        assert!(pid_in_job(&job, *p), "pid {p} not in job (IsProcessInJob)");
    }
    assert!(!proc.exited().unwrap());
    terminate_job(&job).expect("TerminateJobObject");
    for _ in 0..100 {
        if proc.exited().unwrap() && pids.iter().all(|p| !pid_alive(*p)) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("job members survived TerminateJobObject: {:?}", pids.iter().filter(|p| pid_alive(**p)).collect::<Vec<_>>());
}

#[cfg(windows)]
#[test]
fn suspended_spawn_reports_createprocess_error() {
    let t = common::tmp();
    let cmd = std::process::Command::new(t.path().join("nope.exe"));
    let e = raven_ctl::real::spawn_in_job(&cmd, &t.path().join("l.log")).err().expect("must fail");
    assert!(e.contains("CreateProcessW"), "{e}");
}

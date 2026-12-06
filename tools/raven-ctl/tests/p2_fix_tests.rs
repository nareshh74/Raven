//! Regression tests for the post-fix review findings (restart reconcile, lost-reply promote,
//! release containment, stop() identity handling).
mod common;
use raven_ctl::ctl::Ctl;
use raven_ctl::everos::Everos;
use raven_ctl::fsm::*;
use raven_ctl::release;
use raven_ctl::state::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Log = Arc<Mutex<Vec<String>>>;
type Roles = Arc<Mutex<HashMap<String, (String, u64)>>>;

fn slot(rel: &str, role: Role, epoch: u64) -> Slot {
    Slot { pid: 1, boot_id: format!("boot-{rel}"), port: 9000 + rel.as_bytes()[0] as u16 * 10, slot_dir: "s".into(), lane_dir: "l".into(), release: rel.into(), role, epoch, process_start_id: None }
}
fn lane() -> LaneState {
    LaneState { lane: "prod".into(), active: Some(slot("1.0", Role::Active, 3)), standby: None, epoch: 3, cutover_in_progress: false, candidate: None, leaked_slots: vec![], target_epoch: None }
}
fn cfg() -> Config {
    Config { ready_attempts: 2, drain_attempts: 2, poll: Duration::from_millis(1) }
}

#[derive(Default, Clone)]
struct K {
    demote_busy: bool,
    /// promote(2.0) errors even though it took effect
    lost_reply: bool,
    /// demote(2.0) has no effect
    demote_new_noop: bool,
}

/// Slots with real, mutable roles (release -> (role, epoch)).
struct Mock {
    roles: Roles,
    log: Log,
    k: K,
}
impl Slots for Mock {
    fn spawn(&self, _: &str, rel: &str, role: Role, e: u64) -> Result<Slot, String> {
        self.roles.lock().unwrap().insert(rel.into(), (role.as_str().into(), e));
        Ok(slot(rel, role, e))
    }
    fn health(&self, s: &Slot) -> Result<String, String> {
        Ok(s.boot_id.clone())
    }
    fn drain_status(&self, _: &Slot) -> Result<DrainStatus, String> {
        Ok(DrainStatus::default())
    }
    fn demote(&self, s: &Slot) -> Result<DemoteReply, String> {
        self.log.lock().unwrap().push(format!("demote:{}", s.release));
        if self.k.demote_busy {
            return Ok(DemoteReply { ok: false, busy: true });
        }
        if !(self.k.demote_new_noop && s.release == "2.0") {
            self.roles.lock().unwrap().get_mut(&s.release).unwrap().0 = "standby".into();
        }
        Ok(DemoteReply { ok: true, busy: false })
    }
    fn promote(&self, s: &Slot, e: u64) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("promote:{}", s.release));
        self.roles.lock().unwrap().insert(s.release.clone(), ("active".into(), e));
        if self.k.lost_reply && s.release == "2.0" {
            return Err("reply lost".into());
        }
        Ok(())
    }
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> {
        let (role, epoch) = self.roles.lock().unwrap().get(&s.release).cloned().ok_or("unknown")?;
        Ok(SlotIdentity { boot_id: s.boot_id.clone(), role, epoch, pid: s.pid, ready: true })
    }
    fn stop(&self, s: &Slot) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("stop:{}", s.release));
        Ok(())
    }
}

struct Px(Log, bool);
impl Proxy for Px {
    fn hold(&self, _: &str) -> Result<(), String> { self.0.lock().unwrap().push("hold".into()); Ok(()) }
    fn release(&self, _: &str) -> Result<(), String> {
        self.0.lock().unwrap().push("release".into());
        if self.1 { Err("release down".into()) } else { Ok(()) }
    }
    fn flip(&self, _: &str, p: u16) -> Result<(), String> { self.0.lock().unwrap().push(format!("flip:{p}")); Ok(()) }
    fn flip_held(&self, _: &str, p: u16) -> Result<(), String> { self.0.lock().unwrap().push(format!("flip_held:{p}")); Ok(()) }
    fn disconnect_streams(&self, _: &str) -> Result<(), String> { Ok(()) }
}

fn mock(roles: &[(&str, &str, u64)], k: K) -> (Mock, Log) {
    let log: Log = Default::default();
    let map = roles.iter().map(|(r, role, e)| (r.to_string(), (role.to_string(), *e))).collect();
    (Mock { roles: Arc::new(Mutex::new(map)), log: log.clone(), k }, log)
}

#[test]
fn lost_reply_promote_demotes_and_verifies_candidate_before_rolledback() {
    let (m, log) = mock(&[("1.0", "active", 3)], K { lost_reply: true, ..Default::default() });
    let o = upgrade(&m, &Px(log.clone(), false), &lane(), "2.0", &cfg());
    assert_eq!(o.result, ResultKind::RolledBack, "{:?}", o.error);
    assert!(log.lock().unwrap().contains(&"demote:2.0".to_string()));

    let (m, log) = mock(&[("1.0", "active", 3)], K { lost_reply: true, demote_new_noop: true, ..Default::default() });
    let o = upgrade(&m, &Px(log.clone(), false), &lane(), "2.0", &cfg());
    assert_eq!(o.result, ResultKind::RecoveryFailed);
    assert!(o.error.unwrap().contains("still active"));
    assert!(!log.lock().unwrap().contains(&"stop:2.0".to_string()), "active candidate must not be stopped");
}

#[test]
fn busy_abort_with_failed_proxy_release_is_not_safe_abort() {
    let (m, log) = mock(&[("1.0", "active", 3)], K { demote_busy: true, ..Default::default() });
    let o = upgrade(&m, &Px(log, true), &lane(), "2.0", &cfg());
    assert_eq!(o.result, ResultKind::RecoveryFailed);
    assert!(o.error.unwrap().contains("release hold"));
}

#[test]
fn cutover_persists_intent_and_candidate_before_hold() {
    let (m, log) = mock(&[("1.0", "active", 3)], K::default());
    let saved: Arc<Mutex<Vec<(LaneState, usize)>>> = Default::default();
    let (sv, lg) = (saved.clone(), log.clone());
    let o = upgrade_with(&m, &Px(log.clone(), false), &lane(), "2.0", &cfg(), &move |l| {
        sv.lock().unwrap().push((l.clone(), lg.lock().unwrap().len()));
        Ok(())
    });
    assert_eq!(o.result, ResultKind::Complete);
    let v = saved.lock().unwrap();
    let (first, _) = &v[0];
    assert!(first.cutover_in_progress && first.active.is_some());
    assert_eq!(first.candidate.as_ref().unwrap().release, "2.0");
    let hold_at = log.lock().unwrap().iter().position(|x| x == "hold").unwrap();
    assert!(v.iter().any(|(l, n)| l.candidate.is_some() && *n <= hold_at), "saved before hold");
}

fn crashed_ctl(root: &Path, roles: &[(&str, &str, u64)]) -> (Arc<Ctl>, Log) {
    let mut l = lane();
    l.cutover_in_progress = true;
    l.candidate = Some(slot("2.0", Role::Standby, 4));
    let mut st = State::default();
    st.lanes.insert("prod".into(), l);
    st.save(root).unwrap();
    let (m, log) = mock(roles, K::default());
    let ctl = Arc::new(Ctl {
        root: root.into(), token: "t".into(), proxy_host: "127.0.0.1".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(m), proxy: Box::new(Px(log.clone(), false)),
        everos: Everos::new(1, None), cfg: cfg(), state: Mutex::new(State::load(root)), cutover_lock: Mutex::new(()),
    });
    (ctl, log)
}

#[test]
fn restart_mid_cutover_routes_to_actually_active_candidate() {
    let t = common::tmp();
    // old demoted, candidate promoted, state.json never finalized.
    let (ctl, log) = crashed_ctl(t.path(), &[("1.0", "standby", 3), ("2.0", "active", 4)]);
    assert!(ctl.reconcile_all().is_empty());
    let l = ctl.lane("prod");
    assert_eq!(l.active.as_ref().unwrap().release, "2.0");
    assert_eq!(l.standby.as_ref().unwrap().release, "1.0");
    assert!(!l.cutover_in_progress && l.candidate.is_none());
    assert_eq!(l.epoch, 4);
    assert!(log.lock().unwrap().contains(&"flip:9500".to_string()), "routed to 2.0: {:?}", log.lock().unwrap());
    assert!(!State::load(t.path()).lanes["prod"].cutover_in_progress, "reconciled state persisted");
}

#[test]
fn restart_mid_cutover_neither_active_promotes_ready_slot_before_routing() {
    let t = common::tmp();
    let (ctl, log) = crashed_ctl(t.path(), &[("1.0", "standby", 3), ("2.0", "standby", 4)]);
    assert!(ctl.reconcile_all().is_empty());
    assert!(log.lock().unwrap().contains(&"promote:1.0".to_string()));
    assert_eq!(ctl.lane("prod").active.as_ref().unwrap().release, "1.0");
}

#[test]
fn restart_with_two_actives_keeps_highest_epoch_and_demotes_stray() {
    let t = common::tmp();
    let (ctl, log) = crashed_ctl(t.path(), &[("1.0", "active", 3), ("2.0", "active", 4)]);
    assert!(ctl.reconcile_all().is_empty());
    assert_eq!(ctl.lane("prod").active.as_ref().unwrap().release, "2.0");
    assert!(log.lock().unwrap().contains(&"demote:1.0".to_string()));
}

#[test]
fn readopt_mid_cutover_keeps_flag_and_unready_live_slots() {
    let mut st = State::default();
    let mut l = lane();
    l.cutover_in_progress = true;
    l.candidate = Some(slot("2.0", Role::Standby, 4));
    st.lanes.insert("prod".into(), l);
    st.readopt(&|_| true, &|_| None);
    let l = &st.lanes["prod"];
    assert!(l.cutover_in_progress && l.active.is_some() && l.candidate.is_some());
}

#[test]
fn release_rejects_dot_dotdot_links_and_lexical_escape() {
    for bad in [".", "..", "a..b", ".hidden", "", "a/b"] {
        assert!(!release::valid_version(bad), "{bad:?}");
    }
    assert!(release::valid_version("1.0.0-rc_1"));
    let t = common::tmp();
    let dir = t.path().join("rel");
    std::fs::create_dir_all(dir.join("a")).unwrap();
    std::fs::write(dir.join("a").join("f"), b"x").unwrap();
    assert!(release::ensure_contained(&dir, "a/f").is_ok());
    assert!(release::ensure_contained(&dir, "a/../f").is_err());
    assert!(release::ensure_contained(&dir, "../rel/a/f").is_err());
    let outside = t.path().join("out");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("f"), b"x").unwrap();
    #[cfg(windows)]
    let made = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J", dir.join("j").to_str().unwrap(), outside.to_str().unwrap()])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(&outside, dir.join("j")).is_ok();
    assert!(made, "could not create link/junction for test");
    assert!(release::ensure_contained(&dir, "j/f").unwrap_err().contains("link"));
}

#[test]
fn stop_slot_kills_live_slot_when_readyz_503_and_errs_when_unverifiable() {
    use raven_ctl::real::stop_slot;
    use std::cell::Cell;
    let s = Slot { pid: 42, boot_id: "b".into(), process_start_id: Some(9), ..slot("1.0", Role::Active, 1) };
    let id = |b: &str| Some(SlotIdentity { boot_id: b.into(), role: "active".into(), epoch: 1, pid: 42, ready: false });
    let (alive, killed) = (Cell::new(true), Cell::new(false));
    // /health matches while /readyz would be 503: must kill and verify gone.
    let r = stop_slot(&s, None, &|_| alive.get(), &|_| id("b"), &|_, _| { killed.set(true); alive.set(false); Ok(()) }, Duration::from_millis(100));
    assert!(r.is_ok() && killed.get());
    // kill "succeeds" but process survives -> Err
    assert!(stop_slot(&s, None, &|_| true, &|_| id("b"), &|_, _| Ok(()), Duration::from_millis(100)).unwrap_err().contains("still alive"));
    // kill errors -> Err
    assert!(stop_slot(&s, None, &|_| true, &|_| id("b"), &|_, _| Err("denied".into()), Duration::from_millis(10)).is_err());
    // dead pid -> Ok
    assert!(stop_slot(&s, None, &|_| false, &|_| None, &|_, _| Err("no".into()), Duration::from_millis(10)).is_ok());
    // recycled pid (boot_id mismatch) -> Err, never kill
    assert!(stop_slot(&s, None, &|_| true, &|_| id("other"), &|_, _| panic!("must not kill"), Duration::from_millis(10)).is_err());
    // wrong pid in /health -> Err
    let wrong = Some(SlotIdentity { boot_id: "b".into(), role: "active".into(), epoch: 1, pid: 43, ready: false });
    assert!(stop_slot(&s, None, &|_| true, &|_| wrong.clone(), &|_, _| panic!("must not kill"), Duration::from_millis(10)).is_err());
    // unreachable /health: refuse to kill (alive), never reach kill_verified
    assert!(stop_slot(&s, None, &|_| true, &|_| None, &|_, _| panic!("must not kill"), Duration::from_millis(10)).unwrap_err().contains("unreachable"));
}

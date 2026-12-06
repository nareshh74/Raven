//! Final review-fix regressions: reconcile verification, unresolved-cutover gating, ambiguous
//! hold, verified stop / leaked slots, ctl_root containment, CLI timeout.
mod common;
use raven_ctl::ctl::Ctl;
use raven_ctl::everos::Everos;
use raven_ctl::fsm::*;
use raven_ctl::state::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Log = Arc<Mutex<Vec<String>>>;

fn slot(rel: &str, role: Role, epoch: u64) -> Slot {
    Slot { pid: 1, boot_id: format!("boot-{rel}"), port: 9000 + rel.as_bytes()[0] as u16 * 10, slot_dir: "s".into(), lane_dir: "l".into(), release: rel.into(), role, epoch, process_start_id: None }
}
fn lane() -> LaneState {
    LaneState { lane: "prod".into(), active: Some(slot("1.0", Role::Active, 3)), epoch: 3, ..Default::default() }
}
fn cfg() -> Config {
    Config { ready_attempts: 2, drain_attempts: 2, poll: Duration::from_millis(1) }
}

#[derive(Default, Clone)]
struct K {
    ident_err: Option<&'static str>,
    alive: Option<bool>,
    demote_not_ok: bool,
    not_ready: Option<&'static str>,
    stop_fails: bool,
    /// demote(2.0) has no effect + promote(2.0) errors
    cand_stuck: bool,
}
struct Mock {
    roles: Mutex<HashMap<String, (String, u64)>>,
    log: Log,
    k: K,
}
impl Slots for Mock {
    fn spawn(&self, _: &str, rel: &str, role: Role, e: u64) -> Result<Slot, String> {
        self.roles.lock().unwrap().insert(rel.into(), (role.as_str().into(), e));
        Ok(slot(rel, role, e))
    }
    fn health(&self, s: &Slot) -> Result<String, String> { Ok(s.boot_id.clone()) }
    fn drain_status(&self, _: &Slot) -> Result<DrainStatus, String> { Ok(DrainStatus::default()) }
    fn demote(&self, s: &Slot) -> Result<DemoteReply, String> {
        self.log.lock().unwrap().push(format!("demote:{}", s.release));
        if self.k.demote_not_ok {
            return Ok(DemoteReply { ok: false, busy: false });
        }
        if !(self.k.cand_stuck && s.release == "2.0") {
            self.roles.lock().unwrap().get_mut(&s.release).unwrap().0 = "standby".into();
        }
        Ok(DemoteReply { ok: true, busy: false })
    }
    fn promote(&self, s: &Slot, e: u64) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("promote:{}", s.release));
        self.roles.lock().unwrap().insert(s.release.clone(), ("active".into(), e));
        if self.k.cand_stuck && s.release == "2.0" { Err("lost".into()) } else { Ok(()) }
    }
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> {
        if self.k.ident_err == Some(s.release.as_str()) {
            return Err("probe failed".into());
        }
        let (role, epoch) = self.roles.lock().unwrap().get(&s.release).cloned().ok_or("unknown")?;
        Ok(SlotIdentity { boot_id: s.boot_id.clone(), role, epoch, pid: s.pid, ready: self.k.not_ready != Some(s.release.as_str()) })
    }
    fn stop(&self, s: &Slot) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("stop:{}", s.release));
        if self.k.stop_fails { Err("cannot confirm".into()) } else { Ok(()) }
    }
    fn is_alive(&self, _: &Slot) -> Result<bool, String> { self.k.alive.ok_or_else(|| "unknown".into()) }
}

struct Px { log: Log, hold_err: bool, flip_err: bool }
impl Proxy for Px {
    fn hold(&self, _: &str) -> Result<(), String> {
        self.log.lock().unwrap().push("hold".into());
        if self.hold_err { Err("hold ambiguous".into()) } else { Ok(()) }
    }
    fn release(&self, _: &str) -> Result<(), String> { self.log.lock().unwrap().push("release".into()); Ok(()) }
    fn flip(&self, _: &str, p: u16) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("flip:{p}"));
        if self.flip_err { Err("flip down".into()) } else { Ok(()) }
    }
    fn flip_held(&self, _: &str, p: u16) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("flip_held:{p}"));
        if self.flip_err { Err("flip down".into()) } else { Ok(()) }
    }
    fn disconnect_streams(&self, _: &str) -> Result<(), String> { Ok(()) }
}
fn px(log: &Log) -> Px { Px { log: log.clone(), hold_err: false, flip_err: false } }

fn mock(roles: &[(&str, &str, u64)], k: K) -> (Mock, Log) {
    let log: Log = Default::default();
    let map = roles.iter().map(|(r, role, e)| (r.to_string(), (role.to_string(), *e))).collect();
    (Mock { roles: Mutex::new(map), log: log.clone(), k }, log)
}

fn crashed(root: &std::path::Path, roles: &[(&str, &str, u64)], k: K) -> (Ctl, Log) {
    let mut l = lane();
    l.cutover_in_progress = true;
    l.candidate = Some(slot("2.0", Role::Standby, 4));
    let mut st = State::default();
    st.lanes.insert("prod".into(), l);
    st.save(root).unwrap();
    let (m, log) = mock(roles, k);
    let ctl = Ctl {
        root: root.into(), token: "t".into(), proxy_host: "127.0.0.1".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(m), proxy: Box::new(px(&log)),
        everos: Everos::new(1, None), cfg: cfg(), state: Mutex::new(State::load(root)), cutover_lock: Mutex::new(()),
    };
    (ctl, log)
}

// --- Ctl-B1a ---
#[test]
fn reconcile_probe_error_on_live_or_unknown_pid_keeps_intent() {
    for alive in [Some(true), None] {
        let t = common::tmp();
        let (ctl, log) = crashed(t.path(), &[("1.0", "standby", 3), ("2.0", "active", 4)], K { ident_err: Some("2.0"), alive, ..Default::default() });
        assert!(!ctl.reconcile_all().is_empty());
        assert!(ctl.lane("prod").cutover_in_progress);
        assert!(!log.lock().unwrap().iter().any(|x| x.starts_with("flip")));
    }
    // confirmed-dead probe failure IS absence: reconcile onto the survivor.
    let t = common::tmp();
    let (ctl, _) = crashed(t.path(), &[("1.0", "active", 3), ("2.0", "standby", 4)], K { ident_err: Some("2.0"), alive: Some(false), ..Default::default() });
    assert!(ctl.reconcile_all().is_empty());
    assert!(!ctl.lane("prod").cutover_in_progress);
}

#[test]
fn reconcile_stray_demote_refused_keeps_intent() {
    let t = common::tmp();
    let (ctl, _) = crashed(t.path(), &[("1.0", "active", 3), ("2.0", "active", 4)], K { demote_not_ok: true, ..Default::default() });
    let errs = ctl.reconcile_all();
    assert!(errs[0].1.contains("refused demote"), "{errs:?}");
    assert!(ctl.lane("prod").cutover_in_progress);
}

#[test]
fn reconcile_requires_ready_and_uses_fresh_epoch_before_route() {
    let t = common::tmp();
    let (ctl, log) = crashed(t.path(), &[("1.0", "standby", 3), ("2.0", "active", 4)], K { not_ready: Some("2.0"), ..Default::default() });
    assert!(ctl.reconcile_all()[0].1.contains("readyz"));
    assert!(ctl.lane("prod").cutover_in_progress);
    assert!(!log.lock().unwrap().iter().any(|x| x.starts_with("flip")));
    let t = common::tmp();
    let (ctl, _) = crashed(t.path(), &[("1.0", "standby", 3), ("2.0", "active", 7)], K::default());
    assert!(ctl.reconcile_all().is_empty());
    assert_eq!(ctl.lane("prod").active.unwrap().epoch, 7);
}

// --- Ctl-B1b ---
#[test]
fn mutations_blocked_while_cutover_unresolved() {
    let t = common::tmp();
    let (ctl, log) = crashed(t.path(), &[("1.0", "active", 3), ("2.0", "active", 4)], K { demote_not_ok: true, ..Default::default() });
    assert!(ctl.upgrade("prod", "3.0").is_err());
    assert!(ctl.rollback("prod").is_err());
    assert!(ctl.ensure_lane("prod").is_err());
    assert!(ctl.lane("prod").cutover_in_progress, "flag never cleared by blocked mutation");
    assert!(!log.lock().unwrap().iter().any(|x| x == "hold"));
}

// --- Ctl-H1 ---
#[test]
fn ambiguous_hold_error_restores_old_route_or_fails_recovery() {
    let (m, log) = mock(&[("1.0", "active", 3)], K::default());
    let p = Px { hold_err: true, ..px(&log) };
    let o = upgrade(&m, &p, &lane(), "2.0", &cfg());
    assert_eq!(o.result, ResultKind::SafeAbort);
    assert!(log.lock().unwrap().contains(&format!("flip:{}", slot("1.0", Role::Active, 3).port)));

    let (m, log) = mock(&[("1.0", "active", 3)], K::default());
    let p = Px { hold_err: true, flip_err: true, ..px(&log) };
    assert_eq!(upgrade(&m, &p, &lane(), "2.0", &cfg()).result, ResultKind::RecoveryFailed);
}

#[test]
fn rollback_with_stuck_candidate_never_promotes_old_slot() {
    // Roll back from 1.0 (active) to warm 2.0; 2.0 promote is "lost" and it stays active.
    let mut l = lane();
    l.standby = Some(slot("2.0", Role::Standby, 2));
    let (m, log) = mock(&[("1.0", "active", 3), ("2.0", "standby", 2)], K { cand_stuck: true, ..Default::default() });
    let o = rollback(&m, &px(&log), &l, &cfg());
    assert_eq!(o.result, ResultKind::RecoveryFailed, "{:?}", o.error);
    assert!(!log.lock().unwrap().contains(&"promote:1.0".to_string()), "old slot promoted while candidate active");
}

// --- Ctl-M1 ---
#[test]
fn stop_refuses_unverified_pid_and_pid_state_is_tri_state() {
    use raven_ctl::real::{pid_state, stop_slot, PidState};
    let s = Slot { pid: 42, boot_id: String::new(), ..slot("1.0", Role::Standby, 1) };
    // no held Child, no start id: must not kill a possibly recycled pid
    assert!(stop_slot(&s, None, &|_| true, &|_| None, &|_, _| panic!("must not kill"), Duration::from_millis(5)).is_err());
    // start id recorded but kill_verified rejects (start time mismatch) -> Err
    let s2 = Slot { process_start_id: Some(7), boot_id: "b".into(), ..s.clone() };
    let hid = |_: u16| Some(SlotIdentity { boot_id: "b".into(), role: "active".into(), epoch: 1, pid: 42, ready: true });
    assert!(stop_slot(&s2, None, &|_| true, &hid, &|_, _| Err("start time mismatch".into()), Duration::from_millis(5)).is_err());
    // start id verified by kill_verified -> killed
    let alive = std::cell::Cell::new(true);
    assert!(stop_slot(&s2, None, &|_| alive.get(), &hid, &|_, st| { assert_eq!(st, 7); alive.set(false); Ok(()) }, Duration::from_millis(50)).is_ok());
    assert_eq!(pid_state(std::process::id()), PidState::Alive);
    assert_eq!(pid_state(0x7FFF_FF00), PidState::Dead);
}

#[test]
fn failed_stop_is_retained_in_leaked_slots() {
    let (m, log) = mock(&[("1.0", "active", 3)], K { stop_fails: true, ..Default::default() });
    let mut l = lane();
    l.standby = Some(slot("0.9", Role::Standby, 2));
    let o = upgrade(&m, &px(&log), &l, "2.0", &cfg());
    assert_eq!(o.result, ResultKind::Complete);
    assert!(o.error.unwrap().contains("stop pid"));
    assert_eq!(o.lane.leaked_slots.len(), 1);
    assert_eq!(o.lane.leaked_slots[0].release, "0.9");
}

// --- Ctl-H2/H3 ---
#[test]
fn symlinked_releases_dir_rejected_from_ctl_root() {
    let t = common::tmp();
    let real = t.path().join("real");
    let root = t.path().join("ctl");
    std::fs::create_dir_all(real.join("releases").join("1.0")).unwrap();
    std::fs::write(real.join("releases").join("1.0").join("manifest.json"), "{}").unwrap();
    std::fs::create_dir_all(&root).unwrap();
    let (link, target) = (root.join("releases"), real.join("releases"));
    #[cfg(windows)]
    let made = std::process::Command::new("cmd").args(["/C", "mklink", "/J", link.to_str().unwrap(), target.to_str().unwrap()]).output().map(|o| o.status.success()).unwrap_or(false);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(&target, &link).is_ok();
    assert!(made);
    assert!(raven_ctl::release::load_manifest(&root, "1.0").unwrap_err().contains("link"));
    assert!(raven_ctl::release::verify_for_launch(&root, "1.0").is_err());
}

// --- CLI timeout ---
#[test]
fn client_timeout_defaults_and_override() {
    use raven_ctl::http::client_timeout;
    assert_eq!(client_timeout("/v1/lanes/prod/upgrade", None), Duration::from_secs(600));
    assert_eq!(client_timeout("/v1/host/ensure-prod", None), Duration::from_secs(600));
    assert_eq!(client_timeout("/status", None), Duration::from_secs(120));
    assert_eq!(client_timeout("/v1/lanes/prod/wake", Some("42")), Duration::from_secs(42));
    assert_eq!(client_timeout("/v1/lanes/prod/wake", Some("junk")), Duration::from_secs(600));
}

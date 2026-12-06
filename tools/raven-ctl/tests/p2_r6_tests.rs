//! Round-6 review fixes: strict identity, handle-based stop, rollback verification,
//! persist-before-commit, confirmed-all-dead reconcile, entry/destination link rejection.
mod common;
use raven_ctl::ctl::Ctl;
use raven_ctl::everos::Everos;
use raven_ctl::fsm::*;
use raven_ctl::state::*;
use std::collections::HashMap;
use std::io::{Read, Write};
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

#[derive(Default, Clone)]
struct K {
    /// promote(old) "succeeds" but identity stays non-active
    old_never_active: bool,
    old_not_ready: bool,
    alive: Option<bool>,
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
        if let Some(r) = self.roles.lock().unwrap().get_mut(&s.release) {
            r.0 = "draining".into();
        }
        Ok(DemoteReply { ok: true, busy: false })
    }
    fn promote(&self, s: &Slot, e: u64) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("promote:{}", s.release));
        if s.release == "2.0" {
            return Err("promote lost".into()); // forces rollback
        }
        if !self.k.old_never_active {
            self.roles.lock().unwrap().insert(s.release.clone(), ("active".into(), e));
        }
        Ok(())
    }
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> {
        let (role, epoch) = self.roles.lock().unwrap().get(&s.release).cloned().ok_or("unknown")?;
        Ok(SlotIdentity { boot_id: s.boot_id.clone(), role, epoch, pid: s.pid, ready: !(self.k.old_not_ready && s.release == "1.0") })
    }
    fn stop(&self, _: &Slot) -> Result<(), String> { Ok(()) }
    fn is_alive(&self, _: &Slot) -> Result<bool, String> { self.k.alive.ok_or_else(|| "unknown".into()) }
}
struct Px(Log);
impl Proxy for Px {
    fn hold(&self, _: &str) -> Result<(), String> { Ok(()) }
    fn release(&self, _: &str) -> Result<(), String> { Ok(()) }
    fn flip(&self, _: &str, p: u16) -> Result<(), String> {
        self.0.lock().unwrap().push(format!("flip:{p}"));
        Ok(())
    }
    fn flip_held(&self, _: &str, p: u16) -> Result<(), String> {
        self.0.lock().unwrap().push(format!("flip_held:{p}"));
        Ok(())
    }
    fn disconnect_streams(&self, _: &str) -> Result<(), String> { Ok(()) }
}

fn ctl_with(root: &Path, lane: LaneState, roles: &[(&str, &str, u64)], k: K) -> (Ctl, Log) {
    let log: Log = Default::default();
    let mut st = State::default();
    st.lanes.insert("prod".into(), lane);
    let _ = st.save(root);
    let map = roles.iter().map(|(r, role, e)| (r.to_string(), (role.to_string(), *e))).collect();
    let ctl = Ctl {
        root: root.into(), token: "t".into(), proxy_host: "127.0.0.1".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(Mock { roles: Mutex::new(map), log: log.clone(), k }),
        proxy: Box::new(Px(log.clone())), everos: Everos::new(1, None), cfg: cfg(),
        state: Mutex::new(st), cutover_lock: Mutex::new(()),
    };
    (ctl, log)
}

// ---- Ctl-B1a: strict identity ----
fn serve_once(body: &'static str) -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        if let Ok((mut c, _)) = l.accept() {
            let mut b = [0u8; 1024];
            let _ = c.read(&mut b);
            let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    port
}

#[test]
fn health_identity_parsing_is_strict() {
    use raven_ctl::real::probe_health_identity as p;
    let ok = p(serve_once(r#"{"boot_id":"b","role":"active","epoch":0,"pid":5}"#)).unwrap();
    assert_eq!((ok.boot_id.as_str(), ok.role.as_str(), ok.epoch, ok.pid), ("b", "active", 0, 5));
    for bad in [
        r#"{"boot_id":"","role":"active","epoch":1,"pid":5}"#,
        r#"{"role":"active","epoch":1,"pid":5}"#,
        r#"{"boot_id":"b","epoch":1,"pid":5}"#,
        r#"{"boot_id":"b","role":"","epoch":1,"pid":5}"#,
        r#"{"boot_id":"b","role":"active","pid":5}"#, // missing epoch must NOT default to 0
        r#"{"boot_id":"b","role":"active","epoch":1}"#,
    ] {
        assert!(p(serve_once(bad)).is_none(), "accepted {bad}");
    }
}

#[test]
fn verify_identity_and_active_rules() {
    let s = slot("1.0", Role::Active, 3);
    let id = |boot: &str, role: &str, epoch, pid| SlotIdentity { boot_id: boot.into(), role: role.into(), epoch, pid, ready: true };
    assert!(verify_identity(&s, &id("boot-1.0", "active", 3, 7)).is_ok());
    assert!(verify_identity(&s, &id("", "active", 3, 7)).is_err());
    assert!(verify_identity(&s, &id("boot-1.0", "active", 3, 8)).is_err());
    assert!(verify_identity(&s, &id("other", "active", 3, 7)).is_err());
    assert!(verify_identity(&s, &id("boot-1.0", "", 3, 7)).is_err());
    // recorded slot lacks boot_id: exact pid + non-empty health boot_id is enough, a wrong pid is not
    let blank = Slot { boot_id: String::new(), ..s.clone() };
    assert!(verify_identity(&blank, &id("x", "standby", 3, 7)).is_ok());
    assert!(verify_identity(&blank, &id("x", "standby", 3, 9)).is_err());
}

#[test]
fn reconcile_rejects_epoch_regression_and_stray_demote_needs_verified_role() {
    let t = common::tmp();
    let mut l = LaneState { lane: "prod".into(), active: Some(slot("1.0", Role::Active, 5)), epoch: 5, cutover_in_progress: true, ..Default::default() };
    l.candidate = None;
    let (ctl, log) = ctl_with(t.path(), l, &[("1.0", "active", 2)], K::default()); // epoch 2 < 5
    let e = ctl.reconcile_all();
    assert!(e[0].1.contains("epoch"), "{e:?}");
    assert!(ctl.lane("prod").cutover_in_progress);
    assert!(!log.lock().unwrap().iter().any(|x| x.starts_with("flip")));
}

// ---- Ctl-H1: rollback verifies old slot before flipping traffic ----
fn rb_lane() -> LaneState {
    LaneState { lane: "prod".into(), active: Some(slot("1.0", Role::Active, 3)), standby: Some(slot("2.0", Role::Standby, 2)), epoch: 3, ..Default::default() }
}

#[test]
fn rollback_flips_old_route_only_after_old_slot_verified_active_and_ready() {
    for k in [K { old_never_active: true, ..Default::default() }, K { old_not_ready: true, ..Default::default() }] {
        let t = common::tmp();
        let (ctl, log) = ctl_with(t.path(), rb_lane(), &[("1.0", "active", 3), ("2.0", "standby", 2)], k);
        let o = fsm_run(&ctl);
        assert_eq!(o.result, ResultKind::RecoveryFailed, "{:?}", o.error);
        assert!(!log.lock().unwrap().iter().any(|x| x == &format!("flip:{}", slot("1.0", Role::Active, 3).port) || x == &format!("flip_held:{}", slot("1.0", Role::Active, 3).port)), "traffic flipped to unverified old slot");
    }
    // happy restore: verified -> RolledBack and route restored
    let t = common::tmp();
    let (ctl, log) = ctl_with(t.path(), rb_lane(), &[("1.0", "active", 3), ("2.0", "standby", 2)], K::default());
    let o = fsm_run(&ctl);
    assert_eq!(o.result, ResultKind::RolledBack, "{:?}", o.error);
    assert!(log.lock().unwrap().iter().any(|x| x == &format!("flip_held:{}", slot("1.0", Role::Active, 3).port)));
}

fn fsm_run(ctl: &Ctl) -> Outcome {
    // 2.0 promote fails -> restore path
    rollback_with(&*ctl.slots, &*ctl.proxy, &rb_lane(), &cfg(), &|_| Ok(()))
}

#[test]
fn candidate_not_confirmed_dead_or_non_active_blocks_restore() {
    // candidate promote lost AND candidate role cannot be verified (identity unknown, pid liveness unknown)
    let t = common::tmp();
    let (ctl, log) = ctl_with(t.path(), rb_lane(), &[("1.0", "active", 3)], K::default()); // no role entry for 2.0
    let o = rollback_with(&*ctl.slots, &*ctl.proxy, &rb_lane(), &Config { ready_attempts: 1, ..cfg() }, &|_| Ok(()));
    // warm slot identity unknown -> health() mock still ok, so switch runs; candidate unverifiable => fail closed
    assert_eq!(o.result, ResultKind::RecoveryFailed, "{:?}", o.error);
    assert!(!log.lock().unwrap().iter().any(|x| x == "promote:1.0"));
}

// ---- Ctl-B1b: persist before commit; confirmed-all-dead ----
#[test]
fn failed_save_does_not_mutate_in_memory_cutover_flag() {
    let t = common::tmp();
    let l = LaneState { lane: "prod".into(), active: Some(slot("1.0", Role::Active, 3)), epoch: 3, ..Default::default() };
    let (ctl, _) = ctl_with(t.path(), l, &[("1.0", "active", 3)], K::default());
    // make persistence impossible: state.json is a directory
    std::fs::remove_file(State::path(t.path())).unwrap();
    std::fs::create_dir(State::path(t.path())).unwrap();
    assert!(ctl.rollback("prod").is_err());
    assert!(!ctl.lane("prod").cutover_in_progress, "memory ran ahead of disk");
}

#[test]
fn confirmed_all_dead_reconcile_clears_lane_and_persists() {
    let t = common::tmp();
    let mut l = rb_lane();
    l.cutover_in_progress = true;
    l.candidate = Some(slot("3.0", Role::Standby, 4));
    l.leaked_slots = vec![slot("4.0", Role::Standby, 1)];
    let (ctl, _) = ctl_with(t.path(), l, &[], K { alive: Some(false), ..Default::default() });
    assert!(ctl.reconcile_all().is_empty());
    let got = State::load(t.path()).lanes.remove("prod").unwrap();
    assert!(got.active.is_none() && got.standby.is_none() && got.candidate.is_none() && got.leaked_slots.is_empty());
    assert!(!got.cutover_in_progress);
    assert!(!ctl.lane("prod").cutover_in_progress);
    // any Unknown liveness still fails closed
    let t = common::tmp();
    let mut l = rb_lane();
    l.cutover_in_progress = true;
    let (ctl, _) = ctl_with(t.path(), l, &[], K { alive: None, ..Default::default() });
    assert!(!ctl.reconcile_all().is_empty());
    assert!(ctl.lane("prod").cutover_in_progress);
}

// ---- Ctl-M1: handle-based stop ----
#[test]
fn stop_kills_exact_held_child_without_pid_reopen() {
    use raven_ctl::real::stop_slot;
    #[cfg(windows)]
    let mut cmd = std::process::Command::new("ping");
    #[cfg(windows)]
    cmd.args(["-n", "60", "127.0.0.1"]);
    #[cfg(not(windows))]
    let mut cmd = std::process::Command::new("sleep");
    #[cfg(not(windows))]
    cmd.arg("60");
    let child = cmd.stdout(std::process::Stdio::null()).spawn().unwrap();
    let s = Slot { pid: child.id(), process_start_id: None, boot_id: String::new(), ..slot("1.0", Role::Standby, 1) };
    // Held handle => kill allowed even with no boot_id / start id; pid-based closures must not be used.
    let mut held = raven_ctl::real::Held::new(child);
    let r = stop_slot(&s, Some(&mut held), &|_| panic!("no pid probe"), &|_| panic!("no health"), &|_, _| panic!("no pid kill"), Duration::from_secs(5));
    assert!(r.is_ok(), "{r:?}");
    assert!(held.proc.exited().unwrap());
}

#[test]
fn stop_refuses_readopted_pid_without_start_id() {
    use raven_ctl::real::stop_slot;
    let s = Slot { process_start_id: None, ..slot("1.0", Role::Standby, 1) };
    let e = stop_slot(&s, None, &|_| true, &|_| None, &|_, _| panic!("must not kill"), Duration::from_millis(5)).unwrap_err();
    assert!(e.contains("start id"), "{e}");
}

#[test]
fn process_start_id_is_stable_for_live_process_and_none_for_missing() {
    use raven_ctl::real::process_start_id;
    let a = process_start_id(std::process::id());
    assert!(a.is_some());
    assert_eq!(a, process_start_id(std::process::id()));
    assert_eq!(process_start_id(0x7FFF_FF00), None);
}

// ---- Ctl-H2/H3: entry + destination link rejection ----
fn link_dir(link: &Path, target: &Path) -> bool {
    #[cfg(windows)]
    let ok = std::process::Command::new("cmd").args(["/C", "mklink", "/J", link.to_str().unwrap(), target.to_str().unwrap()]).output().map(|o| o.status.success()).unwrap_or(false);
    #[cfg(unix)]
    let ok = std::os::unix::fs::symlink(target, link).is_ok();
    ok
}

fn tiny_venv(dir: &Path) {
    std::fs::create_dir_all(dir.join("Scripts")).unwrap();
    std::fs::write(dir.join("Scripts").join("raven.exe"), b"x").unwrap();
}

#[test]
fn build_then_verify_rejects_linked_manifest_entry() {
    use raven_ctl::release;
    let t = common::tmp();
    let (root, src) = (t.path().join("ctl"), t.path().join("venv"));
    std::fs::create_dir_all(&root).unwrap();
    tiny_venv(&src);
    if common::build_ok(&root, "1.0", &src, None).is_none() { return; }
    assert!(release::verify(&root, "1.0").unwrap().is_empty());
    // replace a directory entry with a junction/symlink to outside content, keep manifest
    let outside = t.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("raven.exe"), b"x").unwrap();
    let scripts = root.join("releases").join("1.0").join("venv").join("Scripts");
    std::fs::remove_dir_all(&scripts).unwrap();
    assert!(link_dir(&scripts, &outside));
    let e = release::verify(&root, "1.0").unwrap_err();
    assert!(e.contains("link"), "{e}");
}

#[test]
fn build_rejects_linked_releases_destination() {
    use raven_ctl::release;
    let t = common::tmp();
    let (root, src, real) = (t.path().join("ctl"), t.path().join("venv"), t.path().join("real"));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&real).unwrap();
    tiny_venv(&src);
    assert!(link_dir(&root.join("releases"), &real));
    let e = release::build(&root, "1.0", &src, None).unwrap_err();
    assert!(e.contains("link"), "{e}");
    assert!(std::fs::read_dir(&real).unwrap().next().is_none(), "staged through the link");
}

#[test]
fn build_rejects_symlinked_source_entry_and_cleans_up() {
    use raven_ctl::release;
    let t = common::tmp();
    let (root, src) = (t.path().join("ctl"), t.path().join("venv"));
    std::fs::create_dir_all(&root).unwrap();
    tiny_venv(&src);
    let outside = t.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    assert!(link_dir(&src.join("lib"), &outside));
    let e = release::build(&root, "1.0", &src, None).unwrap_err();
    assert!(e.contains("link"), "{e}");
    assert!(!root.join("releases").join("1.0").exists());
}

mod common;
use raven_ctl::api;
use raven_ctl::ctl::Ctl;
use raven_ctl::everos::{Everos};
use raven_ctl::fsm::*;
use raven_ctl::http::{request, serve, Reply};
use raven_ctl::real::HttpProxy;
use raven_ctl::release;
use raven_ctl::sleep::*;
use raven_ctl::state::*;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Log = Arc<Mutex<Vec<String>>>;

#[derive(Default, Clone)]
struct Knobs {
    standby_unhealthy: bool,
    demote_busy: bool,
    promote_new_fails: bool,
    promote_old_fails: bool,
}

struct MockSlots {
    log: Log,
    k: Knobs,
    roles: Mutex<std::collections::HashMap<String, (String, u64)>>,
}
impl Slots for MockSlots {
    fn spawn(&self, _l: &str, rel: &str, role: Role, epoch: u64) -> Result<Slot, String> {
        self.log.lock().unwrap().push(format!("spawn:{rel}"));
        Ok(Slot { pid: 1, boot_id: String::new(), port: 9000 + rel.len() as u16, slot_dir: "s".into(), lane_dir: "l".into(), release: rel.into(), role, epoch, process_start_id: None })
    }
    fn health(&self, s: &Slot) -> Result<String, String> {
        if self.k.standby_unhealthy && s.role == Role::Standby && s.release == "2.0" {
            return Err("down".into());
        }
        Ok(format!("boot-{}", s.release))
    }
    fn drain_status(&self, _s: &Slot) -> Result<DrainStatus, String> {
        Ok(DrainStatus::default())
    }
    fn demote(&self, s: &Slot) -> Result<DemoteReply, String> {
        self.log.lock().unwrap().push(format!("demote:{}", s.release));
        if !self.k.demote_busy {
            self.roles.lock().unwrap().insert(s.release.clone(), ("draining".into(), s.epoch));
        }
        Ok(DemoteReply { ok: !self.k.demote_busy, busy: self.k.demote_busy })
    }
    fn promote(&self, s: &Slot, e: u64) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("promote:{}:{e}", s.release));
        if self.k.promote_new_fails && s.release == "2.0" {
            return Err("boom".into());
        }
        if self.k.promote_old_fails && s.release == "1.0" {
            return Err("old gone".into());
        }
        self.roles.lock().unwrap().insert(s.release.clone(), ("active".into(), e));
        Ok(())
    }
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> {
        let (role, epoch) = self.roles.lock().unwrap().get(&s.release).cloned().unwrap_or((s.role.as_str().into(), s.epoch));
        Ok(SlotIdentity { boot_id: format!("boot-{}", s.release), role, epoch, pid: s.pid, ready: true })
    }
    fn stop(&self, s: &Slot) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("stop:{}", s.release));
        Ok(())
    }
}

struct MockProxy(Log);
impl Proxy for MockProxy {
    fn hold(&self, _l: &str) -> Result<(), String> { self.0.lock().unwrap().push("hold".into()); Ok(()) }
    fn release(&self, _l: &str) -> Result<(), String> { self.0.lock().unwrap().push("release".into()); Ok(()) }
    fn flip(&self, _l: &str, p: u16) -> Result<(), String> { self.0.lock().unwrap().push(format!("flip:{p}")); Ok(()) }
    fn flip_held(&self, _l: &str, p: u16) -> Result<(), String> { self.0.lock().unwrap().push(format!("flip_held:{p}")); Ok(()) }
    fn disconnect_streams(&self, _l: &str) -> Result<(), String> { self.0.lock().unwrap().push("disc".into()); Ok(()) }
}

fn slot(rel: &str, role: Role, epoch: u64) -> Slot {
    Slot { pid: 1, boot_id: format!("boot-{rel}"), port: 9000 + rel.len() as u16, slot_dir: "s".into(), lane_dir: "l".into(), release: rel.into(), role, epoch, process_start_id: None }
}
fn lane() -> LaneState {
    LaneState { lane: "prod".into(), active: Some(slot("1.0", Role::Active, 3)), standby: None, epoch: 3, cutover_in_progress: false, candidate: None, leaked_slots: vec![], target_epoch: None }
}
fn cfg() -> Config {
    Config { ready_attempts: 2, drain_attempts: 2, poll: Duration::from_millis(1) }
}
fn run_up(k: Knobs) -> (Outcome, Vec<String>) {
    let log: Log = Default::default();
    let o = upgrade(&MockSlots { log: log.clone(), k, roles: Default::default() }, &MockProxy(log.clone()), &lane(), "2.0", &cfg());
    let l = log.lock().unwrap().clone();
    (o, l)
}

#[test]
fn fsm_happy_path() {
    let (o, log) = run_up(Knobs::default());
    assert_eq!(o.result, ResultKind::Complete);
    assert_eq!(
        o.phases,
        vec!["Prepare", "SpawnStandby", "ReadyCheck", "HoldProxy", "DemoteActive", "PromoteStandby", "FlipProxy", "DisconnectStreams", "DrainOld", "Complete"]
    );
    assert_eq!(o.lane.epoch, 4);
    assert_eq!(o.lane.active.as_ref().unwrap().release, "2.0");
    assert_eq!(o.lane.standby.as_ref().unwrap().release, "1.0");
    assert_eq!(o.lane.active.as_ref().unwrap().boot_id, "boot-2.0");
    let pos = |s: &str| log.iter().position(|x| x.starts_with(s)).unwrap();
    assert!(pos("hold") < pos("demote:1.0") && pos("demote:1.0") < pos("promote:2.0:4") && pos("promote") < pos("flip"));
}

#[test]
fn fsm_safe_abort_standby_unhealthy() {
    let (o, log) = run_up(Knobs { standby_unhealthy: true, ..Default::default() });
    assert_eq!(o.result, ResultKind::SafeAbort);
    assert_eq!(o.lane.active.as_ref().unwrap().release, "1.0");
    assert_eq!(o.lane.epoch, 3);
    assert!(!log.iter().any(|l| l == "hold" || l.starts_with("demote")), "active untouched: {log:?}");
    assert!(log.contains(&"stop:2.0".to_string()));
}

#[test]
fn fsm_safe_abort_demote_busy_releases_hold() {
    let (o, log) = run_up(Knobs { demote_busy: true, ..Default::default() });
    assert_eq!(o.result, ResultKind::SafeAbort);
    assert_eq!(o.error.as_deref(), Some("active busy"));
    assert!(log.contains(&"hold".to_string()) && log.contains(&"release".to_string()));
    // old slot is verified active and re-routed BEFORE the hold is released; never the candidate
    let (f, r) = (log.iter().position(|l| l.starts_with("flip")).unwrap(), log.iter().rposition(|l| l == "release").unwrap());
    assert!(f < r, "flip old before release: {log:?}");
    assert!(log.contains(&"promote:1.0:3".to_string()), "old slot ingress resumed: {log:?}");
    assert_eq!(o.lane.active.as_ref().unwrap().release, "1.0");
}

#[test]
fn fsm_busy_abort_with_unresumable_old_reports_recovery_failed() {
    let (o, _) = run_up(Knobs { demote_busy: true, promote_old_fails: true, ..Default::default() });
    assert_eq!(o.result, ResultKind::RecoveryFailed);
    assert!(o.error.unwrap().contains("resume old failed"));
}

#[test]
fn fsm_rollback_restores_route_and_failure_is_not_reported_as_rolled_back() {
    let (o, log) = run_up(Knobs { promote_new_fails: true, ..Default::default() });
    assert_eq!(o.result, ResultKind::RolledBack);
    assert!(log.contains(&"flip_held:9003".to_string()), "old route restored: {log:?}");
    assert!(log.contains(&"stop:2.0".to_string()));
    let (o, log) = run_up(Knobs { promote_new_fails: true, promote_old_fails: true, ..Default::default() });
    assert_eq!(o.result, ResultKind::RecoveryFailed);
    assert!(!log.contains(&"stop:2.0".to_string()), "candidate kept: {log:?}");
}

#[test]
fn lane_ids_match_proxy_rules() {
    for ok in ["prod", "a-b", "x1"] {
        assert!(valid_lane(ok), "{ok}");
    }
    for bad in ["", "-a", "a-", "A", "a_b", "a.b", &"x".repeat(64)] {
        assert!(!valid_lane(bad), "{bad}");
    }
}

#[test]
fn fsm_promote_failure_restores_old_active() {
    let (o, log) = run_up(Knobs { promote_new_fails: true, ..Default::default() });
    assert_eq!(o.result, ResultKind::RolledBack);
    assert!(log.contains(&"promote:1.0:3".to_string()), "{log:?}");
    assert_eq!(o.lane.active.as_ref().unwrap().release, "1.0");
    assert!(!log.contains(&"flip:9003".to_string()) || log.iter().filter(|l| l.starts_with("flip")).count() == 1);
}

#[test]
fn fsm_symmetric_rollback() {
    let log: Log = Default::default();
    let (s, p) = (MockSlots { log: log.clone(), k: Knobs::default(), roles: Default::default() }, MockProxy(log.clone()));
    let up = upgrade(&s, &p, &lane(), "2.0", &cfg()).lane;
    let t = std::time::Instant::now();
    let rb = rollback(&s, &p, &up, &cfg());
    assert!(t.elapsed() < Duration::from_secs(15));
    assert_eq!(rb.result, ResultKind::Complete);
    assert_eq!(rb.lane.active.as_ref().unwrap().release, "1.0");
    assert_eq!(rb.lane.standby.as_ref().unwrap().release, "2.0");
    assert_eq!(rb.lane.epoch, 5);
}

#[test]
fn rollback_without_warm_slot_aborts() {
    let log: Log = Default::default();
    let o = rollback(&MockSlots { log: log.clone(), k: Knobs::default(), roles: Default::default() }, &MockProxy(log), &lane(), &cfg());
    assert_eq!(o.result, ResultKind::SafeAbort);
}

#[test]
fn readopt_keeps_live_matching_boot_id_only() {
    let mut st = State::default();
    let mut l = lane();
    l.standby = Some(slot("0.9", Role::Standby, 2));
    st.lanes.insert("prod".into(), l);
    // active (port 9003) alive w/ matching boot_id; standby (port 9003 too -> use different)
    let alive = |pid: u32| pid == 1;
    let boot = |port: u16| if port == 9003 { Some("boot-1.0".to_string()) } else { Some("other".to_string()) };
    st.readopt(&alive, &boot);
    let l = &st.lanes["prod"];
    assert!(l.active.is_some(), "live slot kept");
    assert!(l.standby.is_none(), "boot_id mismatch dropped");
    st.readopt(&|_| false, &boot);
    assert!(st.lanes["prod"].active.is_none());
}

#[test]
fn state_roundtrip_and_serve_json_atomic() {
    let t = common::tmp();
    let mut st = State::default();
    st.lanes.insert("prod".into(), lane());
    st.save(t.path()).unwrap();
    assert_eq!(State::load(t.path()).lanes["prod"], lane());
    let ld = lane_dir(t.path(), "prod");
    publish_serve_json(&ld, "prod", "127.0.0.1", 18790, "tok").unwrap();
    publish_serve_json(&ld, "prod", "127.0.0.1", 18791, "tok2").unwrap();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(ld.join("serve.json")).unwrap()).unwrap();
    assert_eq!(v["managed_by"], "raven-ctl");
    assert_eq!(v["port"], 18791);
    assert_eq!(v["token"], "tok2");
    let leftovers: Vec<_> = std::fs::read_dir(&ld).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name() != "serve.json").collect();
    assert!(leftovers.is_empty());
}

#[test]
fn release_build_is_immutable_spacefree_and_verifiable() {
    let t = common::tmp();
    let root = std::fs::canonicalize(t.path()).unwrap();
    let venv = root.join("src-venv");
    std::fs::create_dir_all(venv.join("Scripts")).unwrap();
    std::fs::write(venv.join("Scripts").join("raven.exe"), b"exe").unwrap();
    let root = root.join("ctl");
    let Some(m) = common::build_ok(&root, "1.0.0", &venv, None) else { return };
    assert!(m.files.contains_key("venv/Scripts/raven.exe"));
    assert!(!m.python_venv.contains(' '));
    let dup = release::build(&root, "1.0.0", &venv, None).unwrap_err().to_string();
    assert!(dup.contains("already exists"), "immutable: {dup}");
    let bad = release::build(&root, "../x", &venv, None).unwrap_err().to_string();
    assert!(bad.contains("invalid version"), "invalid: {bad}");
    assert!(release::verify(&root, "1.0.0").unwrap().is_empty());
    release::activate(&root, "1.0.0").unwrap();
    assert_eq!(release::current(&root).as_deref(), Some("1.0.0"));
    assert_eq!(release::list(&root), vec!["1.0.0"]);
    assert!(release::activate(&root, "9.9").is_err());
    std::fs::write(release::release_dir(&root, "1.0.0").join("venv/Scripts/raven.exe"), b"tampered").unwrap();
    assert_eq!(release::verify(&root, "1.0.0").unwrap().len(), 1);
}

fn mk_ctl(root: &Path, log: Log, k: Knobs) -> Arc<Ctl> {
    let mut st = State::default();
    st.lanes.insert("prod".into(), lane());
    Arc::new(Ctl {
        root: root.into(),
        token: "secret".into(),
        proxy_host: "127.0.0.1".into(),
        proxy_port: 18790,
        proxy_token: "pt".into(),
        slots: Box::new(MockSlots { log: log.clone(), k, roles: Default::default() }),
        proxy: Box::new(MockProxy(log)),
        everos: Everos::new(1, None),
        cfg: cfg(),
        state: Mutex::new(st),
        cutover_lock: Mutex::new(()),
    })
}

fn call(port: u16, m: &str, p: &str, tok: Option<&str>, body: Option<&str>) -> raven_ctl::http::Resp {
    let auth = tok.map(|t| format!("Bearer {t}"));
    let h: Vec<(&str, &str)> = auth.as_deref().map(|a| vec![("Authorization", a)]).unwrap_or_default();
    request(m, &format!("127.0.0.1:{port}"), p, &h, body, Duration::from_secs(5)).unwrap()
}

#[test]
fn api_routes_auth_and_upgrade() {
    let t = common::tmp();
    let ctl = mk_ctl(t.path(), Default::default(), Knobs::default());
    let srv = serve("127.0.0.1:0", api::handler(ctl.clone())).unwrap();
    let p = srv.port;

    assert_eq!(call(p, "GET", "/v1/health", None, None).status, 200);
    let s = call(p, "GET", "/status", None, None).json().unwrap();
    assert_eq!(s["cutover"]["in_progress"], false);
    assert_eq!(s["lanes"][0]["lane"], "prod");
    assert_eq!(s["lanes"][0]["epoch"], 3);
    assert!(s["everos"].is_object() && s["releases"].is_object());
    let m = call(p, "GET", "/metrics", None, None);
    assert!(m.body.contains("raven_ctl_lane_epoch{lane=\"prod\"} 3"));
    assert!(m.body.contains("raven_ctl_slot_up{lane=\"prod\",role=\"active\""));
    assert_eq!(call(p, "GET", "/schedules", None, None).status, 200);

    // mutations: auth required
    assert_eq!(call(p, "POST", "/v1/lanes/prod/upgrade", None, Some("{}")).status, 401);
    assert_eq!(call(p, "POST", "/v1/lanes/prod/upgrade", Some("bad"), Some("{}")).status, 401);
    assert_eq!(call(p, "POST", "/v1/lanes/prod/upgrade", Some("secret"), Some("{}")).status, 400);
    assert_eq!(call(p, "GET", "/nope", None, None).status, 404);
    // unknown release -> 400 and no state change
    assert_eq!(call(p, "POST", "/v1/lanes/prod/upgrade", Some("secret"), Some(r#"{"release":"2.0"}"#)).status, 400);

    // stage release 2.0 then upgrade
    let venv = t.path().join("v");
    std::fs::create_dir_all(&venv).unwrap();
    std::fs::write(venv.join("f"), b"x").unwrap();
    if common::build_ok(t.path(), "2.0", &venv, None).is_none() { return; }
    let r = call(p, "POST", "/v1/lanes/prod/upgrade", Some("secret"), Some(r#"{"release":"2.0"}"#));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json().unwrap()["result"], "Complete");
    // serve.json published, state persisted
    let sj = std::fs::read_to_string(lane_dir(t.path(), "prod").join("serve.json")).unwrap();
    assert!(sj.contains("raven-ctl"));
    assert_eq!(State::load(t.path()).lanes["prod"].epoch, 4);
    let rb = call(p, "POST", "/v1/lanes/prod/rollback", Some("secret"), Some("{}"));
    assert_eq!(rb.status, 200, "{}", rb.body);
    assert_eq!(rb.json().unwrap()["active"]["release"], "1.0");
    srv.stop();
}

#[test]
fn api_cutover_flag_visible_and_concurrent_rejected() {
    // slot mock that blocks demote until released
    struct Slow(Arc<Mutex<bool>>);
    impl Slots for Slow {
        fn spawn(&self, _l: &str, rel: &str, role: Role, e: u64) -> Result<Slot, String> { Ok(slot(rel, role, e)) }
        fn health(&self, s: &Slot) -> Result<String, String> { Ok(s.boot_id.clone()) }
        fn drain_status(&self, _s: &Slot) -> Result<DrainStatus, String> { Ok(DrainStatus::default()) }
        fn demote(&self, _s: &Slot) -> Result<DemoteReply, String> {
            while !*self.0.lock().unwrap() { std::thread::sleep(Duration::from_millis(5)); }
            Ok(DemoteReply { ok: true, busy: false })
        }
        fn promote(&self, _s: &Slot, _e: u64) -> Result<(), String> { Ok(()) }
        fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> { Ok(SlotIdentity { boot_id: s.boot_id.clone(), role: "active".into(), epoch: 99, pid: s.pid, ready: true }) }
        fn stop(&self, _s: &Slot) -> Result<(), String> { Ok(()) }
    }
    let t = common::tmp();
    let venv = t.path().join("v");
    std::fs::create_dir_all(&venv).unwrap();
    std::fs::write(venv.join("f"), b"x").unwrap();
    if common::build_ok(t.path(), "2.0", &venv, None).is_none() { return; }
    let go = Arc::new(Mutex::new(false));
    let mut st = State::default();
    st.lanes.insert("prod".into(), lane());
    let ctl = Arc::new(Ctl {
        root: t.path().into(), token: "secret".into(), proxy_host: "h".into(), proxy_port: 1, proxy_token: "".into(),
        slots: Box::new(Slow(go.clone())), proxy: Box::new(MockProxy(Default::default())),
        everos: Everos::new(1, None), cfg: cfg(), state: Mutex::new(st), cutover_lock: Mutex::new(()),
    });
    let srv = serve("127.0.0.1:0", api::handler(ctl)).unwrap();
    let p = srv.port;
    let h = std::thread::spawn(move || call(p, "POST", "/v1/lanes/prod/upgrade", Some("secret"), Some(r#"{"release":"2.0"}"#)));
    let mut seen = false;
    for _ in 0..200 {
        if call(p, "GET", "/status", None, None).json().unwrap()["cutover"]["in_progress"] == true { seen = true; break; }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(seen, "cutover.in_progress never true");
    assert_eq!(call(p, "POST", "/v1/lanes/prod/rollback", Some("secret"), Some("{}")).status, 409);
    *go.lock().unwrap() = true;
    assert_eq!(h.join().unwrap().status, 200);
    assert_eq!(call(p, "GET", "/status", None, None).json().unwrap()["cutover"]["in_progress"], false);
    srv.stop();
}

#[test]
fn http_proxy_admin_calls() {
    let seen: Arc<Mutex<Vec<(String, String, String, String)>>> = Default::default();
    let s2 = seen.clone();
    let srv = serve("127.0.0.1:0", Arc::new(move |r| {
        s2.lock().unwrap().push((r.method.clone(), r.path.clone(), r.headers.get("authorization").cloned().unwrap_or_default(), r.body.clone()));
        Reply::json(200, serde_json::json!({}))
    })).unwrap();
    let px = HttpProxy { admin: format!("127.0.0.1:{}", srv.port), token: "T".into() };
    px.hold("prod").unwrap();
    px.flip("prod", 9100).unwrap();
    px.disconnect_streams("prod").unwrap();
    let v = seen.lock().unwrap().clone();
    assert_eq!(v[0].0, "PUT");
    assert_eq!(v[0].1, "/routes/lane/prod");
    assert_eq!(v[0].2, "Bearer T");
    assert!(v[1].3.contains("127.0.0.1:9100"));
    assert_eq!((v[2].0.as_str(), v[2].1.as_str()), ("POST", "/routes/lane/prod/disconnect-streams"));
    srv.stop();
}

#[test]
fn everos_probe_attach_only_and_pid_stability() {
    let pid = Arc::new(Mutex::new(100u32));
    let p2 = pid.clone();
    let srv = serve("127.0.0.1:0", Arc::new(move |_| Reply::json(200, serde_json::json!({"pid": *p2.lock().unwrap()})))).unwrap();
    let ev = Everos::new(srv.port, None);
    let a = ev.ensure();
    assert!(a.healthy && a.pid == Some(100) && a.pid_stable && !a.spawned_by_ctl);
    *pid.lock().unwrap() = 200;
    assert!(!ev.status().pid_stable);
    srv.stop();
    std::thread::sleep(Duration::from_millis(30));
    assert!(!Everos::new(srv.port, None).ensure().healthy);
}

#[test]
fn sleep_guard_flags_and_dedup() {
    assert_eq!(desired_flags(true), ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
    assert_eq!(desired_flags(false), ES_CONTINUOUS);
    let mut g = SleepGuard::default();
    assert!(g.update(true).is_some());
    assert!(g.update(true).is_none());
    assert_eq!(g.update(false), Some(ES_CONTINUOUS));
}

#[test]
fn manifest_paths_must_stay_inside_release_and_named_lane_gets_localhost_host() {
    let t = common::tmp();
    let venv = t.path().join("v");
    std::fs::create_dir_all(venv.join("Scripts")).unwrap();
    std::fs::write(venv.join("Scripts").join("raven.exe"), b"x").unwrap();
    if common::build_ok(t.path(), "1.0.0", &venv, None).is_none() { return; }
    assert!(release::verify_for_launch(t.path(), "1.0.0").is_ok());
    assert!(release::launcher(t.path(), "1.0.0").is_ok());
    assert!(release::load_manifest(t.path(), "../x").is_err());
    let mp = release::release_dir(t.path(), "1.0.0").join("manifest.json");
    let mut perm = std::fs::metadata(&mp).unwrap().permissions();
    perm.set_readonly(false);
    std::fs::set_permissions(&mp, perm).unwrap();
    let txt = std::fs::read_to_string(&mp).unwrap().replace("venv/Scripts/raven.exe", "../evil");
    std::fs::write(&mp, txt).unwrap();
    assert!(release::load_manifest(t.path(), "1.0.0").unwrap_err().contains("escapes"));

    let d = t.path().join("lane");
    publish_serve_json(&d, "review", "127.0.0.1", 18792, "tok").unwrap();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(d.join("serve.json")).unwrap()).unwrap();
    assert_eq!(v["host"], "review.localhost");
    publish_serve_json(&d, "prod", "127.0.0.1", 18792, "tok").unwrap();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(d.join("serve.json")).unwrap()).unwrap();
    assert_eq!(v["host"], "127.0.0.1");
}

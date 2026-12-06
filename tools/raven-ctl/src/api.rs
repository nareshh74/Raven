//! :18795 control-plane HTTP API (loopback; mutations need a token).
use crate::ctl::Ctl;
use crate::fsm::Outcome;
use crate::http::{Handler, Reply, Req};
use crate::release;
use crate::state::{lane_dir, Slot};
use serde_json::{json, Value};
use std::sync::Arc;

fn slot_json(s: &Slot) -> Value {
    serde_json::to_value(s).unwrap()
}

fn outcome_json(o: &Outcome) -> Value {
    json!({
        "result": format!("{:?}", o.result),
        "phases": o.phases,
        "error": o.error,
        "epoch": o.lane.epoch,
        "active": o.lane.active.as_ref().map(slot_json),
    })
}

fn authorized(c: &Ctl, r: &Req) -> bool {
    if c.token.is_empty() {
        return false;
    }
    let given = r
        .headers
        .get("authorization")
        .and_then(|v| v.strip_prefix("Bearer "))
        .or_else(|| r.headers.get("x-raven-token").map(|s| s.as_str()))
        .unwrap_or("");
    given.len() == c.token.len() && given.bytes().zip(c.token.bytes()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0
}

pub fn status(c: &Ctl) -> Value {
    let st = c.state.lock().unwrap().clone();
    let any = st.lanes.values().any(|l| l.cutover_in_progress);
    let ev = c.everos.status();
    json!({
        "lanes": st.lanes.values().map(|l| json!({
            "lane": l.lane,
            "epoch": l.epoch,
            "active": l.active.as_ref().map(slot_json),
            "standby": l.standby.as_ref().map(slot_json),
            "cutover": {"in_progress": l.cutover_in_progress},
        })).collect::<Vec<_>>(),
        "cutover": {"in_progress": any},
        "releases": {"current": release::current(&c.root), "available": release::list(&c.root)},
        "everos": {"healthy": ev.healthy, "port": ev.port, "pid": ev.pid, "pid_stable": ev.pid_stable},
    })
}

pub fn metrics(c: &Ctl) -> String {
    let st = c.state.lock().unwrap().clone();
    let mut m = String::new();
    m.push_str("# TYPE raven_ctl_lane_epoch gauge\n# TYPE raven_ctl_slot_up gauge\n# TYPE raven_ctl_cutover_in_progress gauge\n");
    for l in st.lanes.values() {
        m.push_str(&format!("raven_ctl_lane_epoch{{lane=\"{}\"}} {}\n", l.lane, l.epoch));
        m.push_str(&format!("raven_ctl_cutover_in_progress{{lane=\"{}\"}} {}\n", l.lane, l.cutover_in_progress as u8));
        for (role, s) in [("active", &l.active), ("standby", &l.standby)] {
            if let Some(s) = s {
                m.push_str(&format!(
                    "raven_ctl_slot_up{{lane=\"{}\",role=\"{}\",release=\"{}\",port=\"{}\"}} 1\n",
                    l.lane, role, s.release, s.port
                ));
            }
        }
    }
    m.push_str(&format!("raven_ctl_everos_up {}\n", c.everos.status().healthy as u8));
    m
}

fn schedules(c: &Ctl) -> Value {
    let st = c.state.lock().unwrap().clone();
    json!({"lanes": st.lanes.values().map(|l| {
        let summary = std::fs::read_to_string(lane_dir(&c.root, &l.lane).join("tick_ledger_summary.json"))
            .ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
        json!({
            "lane": l.lane,
            "mode": if l.active.is_some() { "active" } else { "idle" },
            "tick_ledger": summary,
        })
    }).collect::<Vec<_>>()})
}

fn err(status: u16, m: &str) -> Reply {
    Reply::json(status, json!({"error": m}))
}

pub fn handle(c: &Ctl, r: Req) -> Reply {
    let path = r.path.split('?').next().unwrap_or("");
    match (r.method.as_str(), path) {
        ("GET", "/v1/health") => return Reply::json(200, json!({"ok": true})),
        ("GET", "/status") => return Reply::json(200, status(c)),
        ("GET", "/metrics") => {
            return Reply { status: 200, ctype: "text/plain; version=0.0.4", body: metrics(c) }
        }
        ("GET", "/schedules") => return Reply::json(200, schedules(c)),
        _ => {}
    }
    let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
    let is_mut = matches!(parts.as_slice(), ["v1", "host", "ensure-prod"] | ["v1", "lanes", _, "upgrade" | "rollback" | "wake"]);
    if r.method != "POST" || !is_mut {
        return err(404, "not found");
    }
    if !authorized(c, &r) {
        return err(401, "unauthorized");
    }
    let body: Value = serde_json::from_str(&r.body).unwrap_or(Value::Null);
    match parts.as_slice() {
        ["v1", "host", "ensure-prod"] => {
            let ev = c.everos.ensure();
            match c.ensure_lane("prod") {
                Ok(l) => Reply::json(200, json!({"lane": "prod", "active": l.active.as_ref().map(slot_json), "everos_healthy": ev.healthy})),
                Err(e) => err(502, &e),
            }
        }
        ["v1", "lanes", id, "wake"] => match c.ensure_lane(id) {
            Ok(l) => Reply::json(200, json!({"lane": id, "active": l.active.as_ref().map(slot_json)})),
            Err(e) => err(502, &e),
        },
        ["v1", "lanes", id, "upgrade"] => {
            let Some(rel) = body.get("release").and_then(|v| v.as_str()) else {
                return err(400, "release required");
            };
            outcome_reply(c.upgrade(id, rel))
        }
        ["v1", "lanes", id, "rollback"] => outcome_reply(c.rollback(id)),
        _ => err(404, "not found"),
    }
}

fn outcome_reply(r: Result<Outcome, String>) -> Reply {
    match r {
        Ok(o) => {
            let code = if o.result == crate::fsm::ResultKind::Complete { 200 } else { 409 };
            Reply::json(code, outcome_json(&o))
        }
        Err(e) if e.contains("in progress") => err(409, &e),
        Err(e) => err(400, &e),
    }
}

pub fn handler(c: Arc<Ctl>) -> Handler {
    Arc::new(move |r| handle(&c, r))
}

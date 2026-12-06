//! Persistent lane/slot state, atomic file writes, boot_id re-adoption, serve.json publish.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Active,
    Standby,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::Active => "active",
            Role::Standby => "standby",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Slot {
    pub pid: u32,
    pub boot_id: String,
    pub port: u16,
    pub slot_dir: String,
    pub lane_dir: String,
    pub release: String,
    pub role: Role,
    pub epoch: u64,
    /// OS process creation time (Windows FILETIME / POSIX start ticks) captured at spawn/re-adopt.
    /// Proves a re-adopted pid is the original process (guards PID reuse before any kill).
    #[serde(default)]
    pub process_start_id: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LaneState {
    pub lane: String,
    pub active: Option<Slot>,
    /// Warm demoted slot kept for symmetric rollback.
    pub standby: Option<Slot>,
    pub epoch: u64,
    pub cutover_in_progress: bool,
    /// Spawned (or warm) cutover target, persisted at spawn so a restart can reconcile roles.
    #[serde(default)]
    pub candidate: Option<Slot>,
    /// Slots whose termination could not be confirmed; tracked so they are never silently lost.
    #[serde(default)]
    pub leaked_slots: Vec<Slot>,
    /// Epoch the candidate must report (>=) once promoted; persisted BEFORE the promote RPC.
    #[serde(default)]
    pub target_epoch: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct State {
    pub lanes: BTreeMap<String, LaneState>,
}

pub fn valid_lane(l: &str) -> bool {
    // Must match raven-proxy routes::valid_lane and raven-shim.
    !l.is_empty()
        && l.len() <= 63
        && !l.starts_with('-')
        && !l.ends_with('-')
        && l.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
}

/// Write via temp file + rename so readers never see partial content.
pub fn atomic_write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, data)?;
    // std::fs::rename replaces atomically on Windows (MoveFileExW) and POSIX.
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        e
    })
}

impl State {
    pub fn path(root: &Path) -> PathBuf {
        root.join("state.json")
    }
    pub fn load(root: &Path) -> State {
        std::fs::read_to_string(Self::path(root))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }
    pub fn save(&self, root: &Path) -> std::io::Result<()> {
        atomic_write(&Self::path(root), serde_json::to_string_pretty(self).unwrap().as_bytes())
    }

    /// Record the OS start id of re-adopted slots that lack one, but only when `/health` proves
    /// the pid (and recorded boot_id) are ours right now. `ident` returns (boot_id, pid).
    pub fn backfill_start_ids(&mut self, start_id: &dyn Fn(u32) -> Option<u64>, ident: &dyn Fn(u16) -> Option<(String, u32)>) {
        let fix = |s: &mut Slot| {
            if s.process_start_id.is_none() && !s.boot_id.is_empty() {
                if let Some((b, p)) = ident(s.port) {
                    if b == s.boot_id && p == s.pid {
                        s.process_start_id = start_id(s.pid);
                    }
                }
            }
        };
        for l in self.lanes.values_mut() {
            [&mut l.active, &mut l.standby, &mut l.candidate].into_iter().flatten().for_each(fix);
            l.leaked_slots.iter_mut().for_each(fix);
        }
    }

    /// Re-adopt slots that are still alive with matching boot_id; drop dead ones. Never kills.
    pub fn readopt(&mut self, alive: &dyn Fn(u32) -> bool, boot_id: &dyn Fn(u16) -> Option<String>) {
        let ok = |s: &Slot| alive(s.pid) && boot_id(s.port).as_deref() == Some(s.boot_id.as_str());
        for l in self.lanes.values_mut() {
            // Mid-cutover a demoted/unready slot may legitimately fail readiness: only drop dead
            // processes and leave role reconciliation (and clearing the flag) to Ctl::reconcile.
            let busy = l.cutover_in_progress;
            let keep = |s: &Slot| if busy { alive(s.pid) } else { ok(s) };
            if l.active.as_ref().map_or(false, |s| !keep(s)) {
                l.active = None;
            }
            if l.standby.as_ref().map_or(false, |s| !keep(s)) {
                l.standby = None;
            }
            if l.candidate.as_ref().map_or(false, |s| !alive(s.pid)) {
                l.candidate = None;
            }
            l.leaked_slots.retain(|s| alive(s.pid));
        }
    }
}

pub fn lane_dir(root: &Path, lane: &str) -> PathBuf {
    root.join("lanes").join(lane)
}

/// SG-2: publish lane serve.json so clients discover the proxy.
pub fn publish_serve_json(
    lane_dir: &Path,
    lane: &str,
    proxy_host: &str,
    proxy_port: u16,
    token: &str,
) -> std::io::Result<()> {
    let host = if lane == "prod" { proxy_host.to_string() } else { format!("{lane}.localhost") };
    let v = serde_json::json!({
        "managed_by": "raven-ctl",
        "lane": lane,
        "host": host,
        "port": proxy_port,
        "token": token,
    });
    atomic_write(&lane_dir.join("serve.json"), v.to_string().as_bytes())
}

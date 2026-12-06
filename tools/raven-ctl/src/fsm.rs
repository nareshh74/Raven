//! Blue/Green cutover FSM:
//! Prepare -> SpawnStandby -> ReadyCheck -> HoldProxy -> DemoteActive -> PromoteStandby
//! -> FlipProxy -> DisconnectStreams -> DrainOld -> Complete (plus SafeAbort / Rollback).
use crate::state::{LaneState, Role, Slot};
use serde::Serialize;
use std::time::Duration;

#[derive(Debug, Clone, Default)]
pub struct DrainStatus {
    pub active_turns: u64,
    pub local_dags: u64,
    pub work_nodes: u64,
}
impl DrainStatus {
    pub fn idle(&self) -> bool {
        self.active_turns + self.local_dags + self.work_nodes == 0
    }
}

#[derive(Debug, Clone)]
pub struct DemoteReply {
    pub ok: bool,
    pub busy: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SlotIdentity {
    pub boot_id: String,
    pub role: String,
    pub epoch: u64,
    pub pid: u32,
    /// `/readyz` == 200.
    pub ready: bool,
}

/// Roles a healthy slot may legitimately report.
pub fn valid_role(r: &str) -> bool {
    matches!(r, "active" | "standby" | "draining")
}

/// `/health` identity must belong to the recorded slot: exact pid, non-empty boot_id that matches
/// the recorded one when known (an unknown recorded boot_id relies on the exact pid), valid role.
pub fn verify_identity(s: &Slot, i: &SlotIdentity) -> Result<(), String> {
    if i.boot_id.is_empty() {
        return Err(format!("pid {}: empty boot_id", s.pid));
    }
    if i.pid != s.pid {
        return Err(format!("pid {}: /health reports pid {}", s.pid, i.pid));
    }
    if !s.boot_id.is_empty() && i.boot_id != s.boot_id {
        return Err(format!("pid {}: boot_id mismatch", s.pid));
    }
    if !valid_role(&i.role) {
        return Err(format!("pid {}: invalid role {:?}", s.pid, i.role));
    }
    Ok(())
}

/// Strict active gate: non-empty recorded boot_id, fresh `/health` identity (pid + boot_id),
/// `role == active`, `epoch >= min_epoch` and `/readyz == 200`. Required before any route flip.
pub fn verify_active(slots: &dyn Slots, s: &Slot, min_epoch: u64) -> Result<SlotIdentity, String> {
    if s.boot_id.is_empty() {
        return Err(format!("pid {}: no recorded boot_id", s.pid));
    }
    let i = slots.identity(s)?;
    verify_identity(s, &i)?;
    if i.role != "active" {
        return Err(format!("pid {}: role {:?}, expected active", s.pid, i.role));
    }
    if i.epoch < min_epoch {
        return Err(format!("pid {}: epoch {} < expected {min_epoch}", s.pid, i.epoch));
    }
    if !i.ready {
        return Err(format!("pid {}: /readyz != 200", s.pid));
    }
    Ok(i)
}

/// Slot is confirmed dead, or verified (identity) as explicitly non-active (standby/draining).
pub fn verify_not_active(slots: &dyn Slots, s: &Slot) -> Result<(), String> {
    match slots.identity(s) {
        Ok(i) => {
            verify_identity(s, &i)?;
            if i.role == "active" {
                Err(format!("pid {} still active", s.pid))
            } else {
                Ok(())
            }
        }
        Err(e) => match slots.is_alive(s) {
            Ok(false) => Ok(()),
            _ => Err(format!("pid {} role unverifiable: {e}", s.pid)),
        },
    }
}

pub trait Slots: Send + Sync {
    fn spawn(&self, lane: &str, release: &str, role: Role, epoch: u64) -> Result<Slot, String>;
    /// Returns boot_id when healthy.
    fn health(&self, s: &Slot) -> Result<String, String>;
    fn drain_status(&self, s: &Slot) -> Result<DrainStatus, String>;
    fn demote(&self, s: &Slot) -> Result<DemoteReply, String>;
    fn promote(&self, s: &Slot, epoch: u64) -> Result<(), String>;
    /// Actual `/health` identity (independent of readiness); used to reconcile roles.
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String>;
    fn stop(&self, s: &Slot) -> Result<(), String>;
    /// Whether the slot's process is alive. Err when liveness cannot be determined (never "dead").
    fn is_alive(&self, _s: &Slot) -> Result<bool, String> {
        Ok(true)
    }
}

pub trait Proxy: Send + Sync {
    fn hold(&self, lane: &str) -> Result<(), String>;
    fn release(&self, lane: &str) -> Result<(), String>;
    fn flip(&self, lane: &str, port: u16) -> Result<(), String>;
    /// Point the route at `port` while traffic STAYS held (explicit `release` follows).
    fn flip_held(&self, lane: &str, port: u16) -> Result<(), String>;
    fn disconnect_streams(&self, lane: &str) -> Result<(), String>;
    /// Make the lane route unavailable (no live slot). Best effort.
    fn clear(&self, _lane: &str) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub ready_attempts: u32,
    pub drain_attempts: u32,
    pub poll: Duration,
}
impl Default for Config {
    fn default() -> Self {
        Config { ready_attempts: 60, drain_attempts: 30, poll: Duration::from_millis(500) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ResultKind {
    Complete,
    /// Aborted before commit; active untouched.
    SafeAbort,
    /// Failed after demote; previous active restored.
    RolledBack,
    /// Restore failed or could not be verified; traffic may be broken. Operator action needed.
    RecoveryFailed,
}

#[derive(Debug, Clone)]
pub struct Outcome {
    pub result: ResultKind,
    pub phases: Vec<&'static str>,
    pub error: Option<String>,
    pub lane: LaneState,
}

/// Persist cutover intent + both slot identities (active + candidate) before each transition.
pub type Save<'a> = &'a dyn Fn(&LaneState) -> Result<(), String>;

fn pending(lane: &LaneState, to: &Slot, epoch: u64) -> LaneState {
    let mut l = lane.clone();
    let mut c = to.clone();
    c.epoch = epoch;
    l.candidate = Some(c);
    l.target_epoch = Some(epoch);
    l.cutover_in_progress = true;
    l
}

fn abort(mut phases: Vec<&'static str>, lane: &LaneState, e: String) -> Outcome {
    phases.push("SafeAbort");
    Outcome { result: ResultKind::SafeAbort, phases, error: Some(e), lane: lane.clone() }
}

/// Stop a slot; when termination cannot be confirmed, retain it in `lane.leaked_slots`.
fn stop_or_leak(slots: &dyn Slots, s: &Slot, lane: &mut LaneState) -> Option<String> {
    match slots.stop(s) {
        Ok(()) => None,
        Err(e) => {
            lane.leaked_slots.push(s.clone());
            Some(format!("stop pid {} failed: {e}", s.pid))
        }
    }
}

fn abort_stopping(slots: &dyn Slots, phases: Vec<&'static str>, lane: &LaneState, e: String, s: &Slot) -> Outcome {
    let mut o = abort(phases, lane, e);
    if let Some(m) = stop_or_leak(slots, s, &mut o.lane) {
        o.error = Some(format!("{}; {m}", o.error.unwrap_or_default()));
    }
    o
}

fn wait_ready(slots: &dyn Slots, s: &mut Slot, cfg: &Config) -> Result<(), String> {
    let mut last = String::new();
    for _ in 0..cfg.ready_attempts.max(1) {
        match slots.health(s) {
            Ok(b) => {
                s.boot_id = b;
                return Ok(());
            }
            Err(e) => last = e,
        }
        std::thread::sleep(cfg.poll);
    }
    Err(format!("not ready: {last}"))
}

fn restore_old_held_then_release(
    slots: &dyn Slots, proxy: &dyn Proxy, lane: &str, old: &Slot, epoch: u64,
) -> Result<(), String> {
    slots.promote(old, epoch)?;
    verify_active(slots, old, epoch)?;
    proxy.flip_held(lane, old.port)?;
    if let Err(error) = proxy.release(lane) {
        // A lost release reply may mean traffic resumed; reassert hold before returning failure.
        return match proxy.hold(lane) {
            Ok(()) => Err(format!("release hold: {error}")),
            Err(hold) => Err(format!("release hold: {error}; reassert hold: {hold}")),
        };
    }
    Ok(())
}

/// Move traffic `from` -> `to`. `from`/`to` are healthy. On Ok, `to` is promoted+routed.
fn switch(
    slots: &dyn Slots,
    proxy: &dyn Proxy,
    lane: &LaneState,
    from: &Slot,
    to: &Slot,
    cfg: &Config,
    save: Save,
    phases: &mut Vec<&'static str>,
) -> Result<LaneState, Outcome> {
    let name = &lane.lane;
    let new_epoch = lane.epoch + 1;
    if let Err(e) = save(&pending(lane, to, new_epoch)) {
        return Err(abort(phases.clone(), lane, format!("persist intent: {e}")));
    }
    phases.push("HoldProxy");
    if let Err(e) = proxy.hold(name) {
        // The proxy may have applied the hold despite the error: restore + verify the old route.
        let restored = verify_active(slots, from, lane.epoch).and_then(|_| proxy.flip(name, from.port));
        return Err(match restored {
            Ok(()) => abort(phases.clone(), lane, format!("hold: {e}")),
            Err(r) => {
                phases.push("RecoveryFailed");
                Outcome {
                    result: ResultKind::RecoveryFailed,
                    phases: phases.clone(),
                    error: Some(format!("hold: {e}; restore old route failed: {r}")),
                    lane: pending(lane, to, new_epoch),
                }
            }
        });
    }
    phases.push("DemoteActive");
    // Refused or uncertain demote: Python may already have paused claims/ingress, so resume
    // the old slot (promote on a draining slot that still owns the lock is idempotent resume).
    let resume_old = |phases: &mut Vec<&'static str>, why: String| -> Outcome {
        // Traffic is released ONLY after the old slot is promoted, verified active and routed again.
        let resumed = restore_old_held_then_release(slots, proxy, name, from, lane.epoch);
        match resumed {
            Ok(()) => abort(phases.clone(), lane, why),
            Err(e) => {
                phases.push("RecoveryFailed");
                Outcome {
                    result: ResultKind::RecoveryFailed,
                    phases: phases.clone(),
                    error: Some(format!("{why}; resume old failed: {e}")),
                    lane: pending(lane, to, new_epoch), // traffic stays held, intent stays set
                }
            }
        }
    };
    match slots.demote(from) {
        Ok(r) if r.ok => {}
        Ok(r) => {
            let why = if r.busy { "active busy" } else { "demote refused" };
            return Err(resume_old(phases, why.into()));
        }
        Err(e) => return Err(resume_old(phases, format!("demote: {e}"))),
    }
    // Past this point `from` is demoted: any failure must restore it.
    let restore = |phases: &mut Vec<&'static str>, err: String, demote_to: bool| -> Outcome {
        phases.push("Rollback");
        // A failed promote may be a lost reply after it succeeded: always demote + verify the candidate.
        let mut cand_err = None;
        if demote_to {
            // A failed/ambiguous flip may have been applied: re-hold traffic BEFORE touching the
            // candidate. If the hold cannot be confirmed, the candidate stays untouched (maybe routed).
            if let Err(h) = proxy.hold(name) {
                phases.push("RecoveryFailed");
                return Outcome {
                    result: ResultKind::RecoveryFailed,
                    phases: phases.clone(),
                    error: Some(format!("{err}; could not re-hold proxy before demoting candidate: {h}")),
                    lane: pending(lane, to, new_epoch),
                };
            }
            let d = slots.demote(to);
            if let Err(e) = verify_not_active(slots, to) {
                cand_err = Some(format!("candidate not verified non-active after demote ({:?}): {e}", d.err()));
            }
        }
        // Fail closed: never promote the old slot while the candidate may still be active.
        if let Some(c) = cand_err {
            phases.push("RecoveryFailed");
            return Outcome {
                result: ResultKind::RecoveryFailed,
                phases: phases.clone(),
                error: Some(format!("{err}; {c}")),
                lane: pending(lane, to, new_epoch),
            };
        }
        let mut l = lane.clone();
        // Epoch is whatever the old slot still owns (a failed promote keeps the lock); resume at it.
        let e2 = lane.epoch;
        // Restore + verify the old route BEFORE reporting RolledBack or stopping the candidate.
        let restored = restore_old_held_then_release(slots, proxy, name, from, e2);
        match restored {
            Ok(()) => {
                l.epoch = e2;
                Outcome { result: ResultKind::RolledBack, phases: phases.clone(), error: Some(err), lane: l }
            }
            Err(e) => {
                // Traffic stays HELD: never release while the old slot is not verified active + routed.
                phases.push("RecoveryFailed");
                Outcome {
                    result: ResultKind::RecoveryFailed,
                    phases: phases.clone(),
                    error: Some(format!("{err}; restore failed: {e}")),
                    lane: LaneState { candidate: pending(lane, to, new_epoch).candidate, cutover_in_progress: true, ..l },
                }
            }
        }
    };
    phases.push("PromoteStandby");
    if let Err(e) = slots.promote(to, new_epoch) {
        return Err(restore(phases, format!("promote: {e}"), true));
    }
    // Fresh gate (fail closed): the candidate must be verified active at >= target epoch before the flip.
    if let Err(e) = verify_active(slots, to, new_epoch) {
        return Err(restore(phases, format!("candidate not verified active: {e}"), true));
    }
    let _ = save(&pending(lane, to, new_epoch)); // best effort: roles reconcile from /health anyway
    phases.push("FlipProxy");
    if let Err(e) = proxy.flip(name, to.port) {
        return Err(restore(phases, format!("flip: {e}"), true));
    }
    let _ = proxy.release(name);
    phases.push("DisconnectStreams");
    let _ = proxy.disconnect_streams(name); // best effort: clients reconnect anyway
    phases.push("DrainOld");
    for _ in 0..cfg.drain_attempts {
        if slots.drain_status(from).map_or(true, |d| d.idle()) {
            break;
        }
        std::thread::sleep(cfg.poll);
    }
    phases.push("Complete");
    let mut new_active = to.clone();
    new_active.role = Role::Active;
    new_active.epoch = new_epoch;
    let mut warm = from.clone();
    warm.role = Role::Standby;
    Ok(LaneState {
        lane: name.clone(),
        active: Some(new_active),
        standby: Some(warm),
        epoch: new_epoch,
        cutover_in_progress: false,
        candidate: None,
        leaked_slots: lane.leaked_slots.clone(),
        target_epoch: None,
    })
}

/// Blue/Green upgrade of `lane` to `release`.
pub fn upgrade(slots: &dyn Slots, proxy: &dyn Proxy, lane: &LaneState, release: &str, cfg: &Config) -> Outcome {
    upgrade_with(slots, proxy, lane, release, cfg, &|_| Ok(()))
}

pub fn upgrade_with(slots: &dyn Slots, proxy: &dyn Proxy, lane: &LaneState, release: &str, cfg: &Config, save: Save) -> Outcome {
    let mut phases = vec!["Prepare"];
    let Some(active) = lane.active.clone() else {
        return abort(phases, lane, "no active slot".into());
    };
    if active.release == release {
        return abort(phases, lane, format!("already on {release}"));
    }
    phases.push("SpawnStandby");
    let mut standby = match slots.spawn(&lane.lane, release, Role::Standby, lane.epoch) {
        Ok(s) => s,
        Err(e) => return abort(phases, lane, format!("spawn: {e}")),
    };
    if let Err(e) = save(&pending(lane, &standby, lane.epoch + 1)) {
        return abort_stopping(slots, phases, lane, format!("persist intent: {e}"), &standby);
    }
    phases.push("ReadyCheck");
    if let Err(e) = wait_ready(slots, &mut standby, cfg) {
        return abort_stopping(slots, phases, lane, e, &standby);
    }
    match switch(slots, proxy, lane, &active, &standby, cfg, save, &mut phases) {
        Ok(mut new_lane) => {
            let error = lane.standby.as_ref().and_then(|w| stop_or_leak(slots, w, &mut new_lane));
            Outcome { result: ResultKind::Complete, phases, error, lane: new_lane }
        }
        Err(mut o) => {
            // Never stop a candidate the proxy may still route to.
            if o.result != ResultKind::RecoveryFailed {
                if let Some(m) = stop_or_leak(slots, &standby, &mut o.lane) {
                    o.error = Some(format!("{}; {m}", o.error.unwrap_or_default()));
                }
            }
            o
        }
    }
}

/// Symmetric rollback to the warm previous slot.
pub fn rollback(slots: &dyn Slots, proxy: &dyn Proxy, lane: &LaneState, cfg: &Config) -> Outcome {
    rollback_with(slots, proxy, lane, cfg, &|_| Ok(()))
}

pub fn rollback_with(slots: &dyn Slots, proxy: &dyn Proxy, lane: &LaneState, cfg: &Config, save: Save) -> Outcome {
    let mut phases = vec!["Prepare", "Rollback", "ReadyCheck"];
    let (Some(active), Some(warm)) = (lane.active.clone(), lane.standby.clone()) else {
        return abort(phases, lane, "no warm previous slot".into());
    };
    let mut warm = warm;
    if let Err(e) = wait_ready(slots, &mut warm, &Config { ready_attempts: 3, ..cfg.clone() }) {
        return abort(phases, lane, format!("warm slot unhealthy: {e}"));
    }
    match switch(slots, proxy, lane, &active, &warm, cfg, save, &mut phases) {
        Ok(l) => Outcome { result: ResultKind::Complete, phases, error: None, lane: l },
        Err(o) => o,
    }
}

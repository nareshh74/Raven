//! Control-plane core: owns state, drives cutovers, publishes serve.json.
use crate::everos::Everos;
use crate::fsm::{self, verify_active, verify_identity, verify_not_active, Config, Outcome, Proxy, ResultKind, SlotIdentity, Slots};
use crate::release;
use crate::state::{lane_dir, publish_serve_json, valid_lane, LaneState, Role, Slot, State};
use std::path::PathBuf;
use std::sync::Mutex;

pub struct Ctl {
    pub root: PathBuf,
    pub token: String,
    pub proxy_host: String,
    pub proxy_port: u16,
    pub proxy_token: String,
    pub slots: Box<dyn Slots>,
    pub proxy: Box<dyn Proxy>,
    pub everos: Everos,
    pub cfg: Config,
    pub state: Mutex<State>,
    /// Serialises cutovers per daemon.
    pub cutover_lock: Mutex<()>,
}

impl Ctl {
    pub fn lane(&self, id: &str) -> LaneState {
        self.state.lock().unwrap().lanes.get(id).cloned().unwrap_or(LaneState { lane: id.into(), ..Default::default() })
    }

    fn store(&self, l: LaneState) -> Result<(), String> {
        // Stage, persist, then commit: a failed save never leaves memory ahead of disk.
        let mut st = self.state.lock().unwrap();
        let mut next = st.clone();
        next.lanes.insert(l.lane.clone(), l);
        next.save(&self.root).map_err(|e| format!("persist state: {e}"))?;
        *st = next;
        Ok(())
    }

    /// Persist cutover intent (both slot identities are in the lane record) before transitions.
    fn set_flag(&self, id: &str, v: bool) -> Result<(), String> {
        let mut l = self.lane(id);
        l.lane = id.into();
        l.cutover_in_progress = v;
        self.store(l)
    }

    pub fn publish(&self, id: &str) -> Result<(), String> {
        publish_serve_json(&lane_dir(&self.root, id), id, &self.proxy_host, self.proxy_port, &self.proxy_token)
            .map_err(|e| format!("publish serve.json: {e}"))
    }

    /// Re-point the proxy at the slot that is actually active. A restart mid-cutover probes BOTH
    /// recorded slots' `/health` (role/epoch/boot_id) and never trusts the recorded `active` alone.
    pub fn reconcile(&self, id: &str) -> Result<(), String> {
        let mut l = self.lane(id);
        if l.cutover_in_progress {
            l = self.reconcile_cutover(id, l)?;
        }
        let Some(a) = &l.active else { return Ok(()) };
        verify_active(&*self.slots, a, l.epoch).map_err(|e| format!("reconcile: {e}"))?;
        self.proxy.flip(id, a.port)?;
        self.publish(id)
    }

    fn reconcile_cutover(&self, id: &str, mut l: LaneState) -> Result<LaneState, String> {
        let mut cands: Vec<Slot> = Vec::new();
        for s in [&l.active, &l.candidate, &l.standby].into_iter().flatten() {
            if !cands.iter().any(|c| c.pid == s.pid && c.port == s.port) {
                cands.push(s.clone());
            }
        }
        // (slot, identity) for slots verified ours. A probe error is "absent" ONLY when the pid is
        // confirmed dead; alive/unknown pids with no identity fail closed (flag stays set).
        let mut live: Vec<(Slot, SlotIdentity)> = Vec::new();
        let mut all_dead = true;
        for s in cands {
            match self.slots.identity(&s) {
                Ok(i) if verify_identity(&s, &i).is_ok() => {
                    all_dead = false;
                    live.push((s, i));
                }
                other => {
                    let why = match other {
                        Ok(_) => "identity mismatch".to_string(),
                        Err(e) => e,
                    };
                    match self.slots.is_alive(&s) {
                        Ok(false) => {}
                        _ => return Err(format!("reconcile: slot pid {} unverifiable: {why}", s.pid)),
                    }
                }
            }
        }
        // leaked slots that may still be alive also block a clean reset
        for s in &l.leaked_slots {
            if !matches!(self.slots.is_alive(s), Ok(false)) {
                all_dead = false;
            }
        }
        if all_dead && live.is_empty() {
            // Every recorded slot is confirmed dead: reset the lane so ensure_lane can spawn fresh.
            // A failed clear aborts: flag stays set on disk and in memory (`l` is a local copy).
            self.proxy.clear(id).map_err(|e| format!("reconcile: clear route: {e}"))?;
            l.lane = id.into();
            l.active = None;
            l.standby = None;
            l.candidate = None;
            l.leaked_slots.clear();
            l.cutover_in_progress = false;
            l.target_epoch = None;
            self.store(l.clone())?;
            return Ok(l);
        }
        let is_cand = |s: &Slot| l.candidate.as_ref().map_or(false, |c| c.port == s.port);
        let mut actives: Vec<&(Slot, SlotIdentity)> = live.iter().filter(|(_, i)| i.role == "active").collect();
        actives.sort_by_key(|(_, i)| std::cmp::Reverse(i.epoch));
        let chosen = if let Some((s, _)) = actives.first() {
            for (d, _) in actives.iter().skip(1) {
                let r = self.slots.demote(d)?; // stray duplicate active
                if !r.ok {
                    return Err(format!("reconcile: stray active pid {} refused demote", d.pid));
                }
                verify_not_active(&*self.slots, d)
                    .map_err(|e| format!("reconcile: stray active not demoted: {e}"))?;
            }
            s.clone()
        } else {
            // Neither active: promote a ready slot (recorded active first, else candidate).
            let ready = |s: &Option<Slot>| s.clone().filter(|s| live.iter().any(|(x, i)| x.port == s.port && i.ready));
            let s = ready(&l.active)
                .or_else(|| ready(&l.candidate))
                .or_else(|| ready(&l.standby))
                .ok_or("reconcile: no ready slot to promote")?;
            let epoch = if is_cand(&s) { l.target_epoch.unwrap_or(s.epoch) } else { l.epoch };
            self.slots.promote(&s, epoch)?;
            s
        };
        // Fresh verification before touching the route or clearing intent. A candidate must have
        // reached the persisted target epoch; the recorded boot_id may be unknown only until the
        // pid-verified `/health` identity above supplies it.
        let mut chosen = chosen;
        if chosen.boot_id.is_empty() {
            if let Some((_, i)) = live.iter().find(|(x, _)| x.port == chosen.port) {
                chosen.boot_id = i.boot_id.clone();
            }
        }
        let min_epoch = if is_cand(&chosen) { l.target_epoch.unwrap_or(l.epoch).max(l.epoch) } else { l.epoch };
        let i = verify_active(&*self.slots, &chosen, min_epoch).map_err(|e| format!("reconcile: {e}"))?;
        let epoch = i.epoch;
        let mut a = chosen.clone();
        a.role = Role::Active;
        a.epoch = epoch;
        a.boot_id = i.boot_id;
        let other = live.iter().map(|(s, _)| s).find(|s| s.port != chosen.port).cloned().map(|mut s| {
            s.role = Role::Standby;
            s
        });
        self.proxy.flip(id, a.port).map_err(|e| format!("reconcile: route: {e}"))?;
        l.lane = id.into();
        l.active = Some(a);
        l.standby = other;
        l.candidate = None;
        l.epoch = epoch.max(l.epoch);
        l.cutover_in_progress = false;
        l.target_epoch = None;
        self.store(l.clone())?;
        Ok(l)
    }

    pub fn reconcile_all(&self) -> Vec<(String, String)> {
        let ids: Vec<String> = self.state.lock().unwrap().lanes.keys().cloned().collect();
        ids.into_iter().filter_map(|id| self.reconcile(&id).err().map(|e| (id, e))).collect()
    }

    /// Idempotent start/adopt of an active slot for `id`.
    pub fn ensure_lane(&self, id: &str) -> Result<LaneState, String> {
        if !valid_lane(id) {
            return Err("invalid lane".into());
        }
        let _g = self.cutover_lock.lock().unwrap();
        if self.lane(id).cutover_in_progress {
            self.reconcile(id).map_err(|e| format!("unresolved cutover, reconcile failed: {e}"))?;
        }
        let mut l = self.lane(id);
        l.lane = id.into();
        if let Some(a) = &l.active {
            if verify_active(&*self.slots, a, l.epoch).is_ok() {
                self.proxy.flip(id, a.port).map_err(|e| format!("route repair: {e}"))?;
                self.publish(id)?;
                return Ok(l);
            }
        }
        let rel = release::current(&self.root).ok_or("no active release")?;
        let mut s = self.slots.spawn(id, &rel, Role::Active, l.epoch + 1)?;
        let mut boot = Err("not ready".to_string());
        for _ in 0..self.cfg.ready_attempts.max(1) {
            boot = self.slots.health(&s);
            if boot.is_ok() {
                break;
            }
            std::thread::sleep(self.cfg.poll);
        }
        match boot {
            Ok(b) => s.boot_id = b,
            Err(e) => {
                let _ = self.slots.stop(&s);
                return Err(e);
            }
        }
        // Persist the spawned slot + intent BEFORE promote/flip so a crash reconciles it.
        let orig = l.clone();
        let mut pend = l.clone();
        pend.candidate = Some(s.clone());
        pend.target_epoch = Some(s.epoch);
        pend.cutover_in_progress = true;
        if let Err(e) = self.store(pend) {
            let _ = self.slots.stop(&s);
            return Err(e);
        }
        let promoted = self
            .slots
            .promote(&s, s.epoch)
            .map_err(|e| format!("promote: {e}"))
            .and_then(|_| verify_active(&*self.slots, &s, s.epoch).map(|_| ()).map_err(|e| format!("verify: {e}")));
        let mut flip_tried = false;
        let up = promoted.and_then(|_| {
            flip_tried = true;
            self.proxy.flip(id, s.port).map_err(|e| format!("flip: {e}"))
        });
        if let Err(e) = up {
            // A failed/ambiguous flip may have been applied: the route must be confirmed removed
            // BEFORE the slot is stopped or the intent cleared; otherwise leave it all in place.
            if flip_tried {
                if let Err(c) = self.proxy.clear(id) {
                    return Err(format!("{e}; clear route failed (slot kept, intent kept): {c}"));
                }
            }
            match self.slots.stop(&s) {
                // Cleanly gone: drop the intent. Otherwise leave it set so reconcile resolves it.
                Ok(()) => {
                    let _ = self.store(orig);
                }
                Err(m) => return Err(format!("{e}; stop failed: {m}")),
            }
            return Err(e);
        }
        l.epoch = s.epoch;
        l.active = Some(s);
        l.candidate = None;
        l.target_epoch = None;
        l.cutover_in_progress = false;
        // If this save fails, disk and memory both keep cutover_in_progress = true.
        self.store(l.clone())?;
        self.publish(id)?;
        Ok(l)
    }

    fn run(&self, id: &str, f: impl FnOnce(&LaneState, fsm::Save) -> Outcome) -> Result<Outcome, String> {
        if !valid_lane(id) {
            return Err("invalid lane".into());
        }
        let Ok(_g) = self.cutover_lock.try_lock() else {
            return Err("cutover already in progress".into());
        };
        if self.lane(id).cutover_in_progress {
            self.reconcile(id).map_err(|e| format!("unresolved cutover, reconcile failed: {e}"))?;
        }
        if self.lane(id).active.is_none() {
            return Err("lane has no active slot; refusing cutover".into());
        }
        self.set_flag(id, true)?;
        let mut o = f(&self.lane(id), &|l: &LaneState| self.store(l.clone()));
        let mut l = o.lane.clone();
        // Fresh gate before clearing intent: the surviving active must verify active + ready at the
        // outcome epoch NOW (post-drain on Complete), else intent stays set for reconcile.
        if matches!(o.result, ResultKind::Complete | ResultKind::SafeAbort) {
            let v = match &o.lane.active {
                Some(a) => verify_active(&*self.slots, a, o.lane.epoch).map(|_| ()),
                None => Err("no active slot".into()), // never clear intent without a verified active
            };
            if let Err(e) = v {
                o.error = Some(format!("{}; final verify_active failed: {e}", o.error.unwrap_or_default()));
                o.result = ResultKind::RecoveryFailed;
            }
        }
        l.cutover_in_progress = o.result == ResultKind::RecoveryFailed; // keep intent until reconciled
        if let Err(e) = self.store(l) {
            o.error = Some(format!("{}; {e}", o.error.unwrap_or_default()));
            o.result = ResultKind::RecoveryFailed;
        }
        if o.result == ResultKind::Complete {
            if let Err(e) = self.publish(id) {
                o.error = Some(e);
            }
        }
        Ok(o)
    }

    pub fn upgrade(&self, id: &str, release_v: &str) -> Result<Outcome, String> {
        release::verify_for_launch(&self.root, release_v)?;
        self.run(id, |l, sv| fsm::upgrade_with(&*self.slots, &*self.proxy, l, release_v, &self.cfg, sv))
    }

    pub fn rollback(&self, id: &str) -> Result<Outcome, String> {
        self.run(id, |l, sv| fsm::rollback_with(&*self.slots, &*self.proxy, l, &self.cfg, sv))
    }

    /// Any lane with work in flight (feeds the sleep guard).
    pub fn any_busy(&self) -> bool {
        let st = self.state.lock().unwrap().clone();
        st.lanes
            .values()
            .filter_map(|l| l.active.as_ref())
            .any(|a| self.slots.drain_status(a).map_or(true, |d| !d.idle())) // unknown => busy
    }
}

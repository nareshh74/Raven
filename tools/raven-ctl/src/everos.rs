//! Host-owned EverOS (:18791) supervisor + aggregate Windows sleep guard.
use crate::http::request;
use std::sync::Mutex;
use std::time::Duration;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct EverosStatus {
    pub healthy: bool,
    pub port: u16,
    pub pid: Option<u32>,
    pub pid_stable: bool,
    pub spawned_by_ctl: bool,
}

pub struct Everos {
    pub port: u16,
    /// Optional launch command (RAVEN_EVEROS_CMD); None = attach-only observation.
    pub cmd: Option<String>,
    last_pid: Mutex<Option<u32>>,
    pid_stable: Mutex<bool>,
    spawned: Mutex<bool>,
    /// Serialises probe-and-start so concurrent requests cannot launch duplicates.
    start_lock: Mutex<()>,
}

impl Everos {
    pub fn new(port: u16, cmd: Option<String>) -> Self {
        Everos { port, cmd, last_pid: Mutex::new(None), pid_stable: Mutex::new(true), spawned: Mutex::new(false), start_lock: Mutex::new(()) }
    }

    /// Health probe over HTTP only; never touches ome.db.lock.
    pub fn probe(&self) -> (bool, Option<u32>) {
        match request("GET", &format!("127.0.0.1:{}", self.port), "/health", &[], None, Duration::from_secs(2)) {
            // Service identity: a JSON object carrying `pid`, not any HTTP 200.
            Ok(r) if r.status == 200 => match r.json().and_then(|v| v.get("pid").and_then(|p| p.as_u64())) {
                Some(p) => (true, Some(p as u32)),
                None => (false, None),
            },
            _ => (false, None),
        }
    }

    /// Single-instance ensure: spawn only when nothing healthy answers on the port.
    pub fn ensure(&self) -> EverosStatus {
        let _g = self.start_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (mut healthy, mut pid) = self.probe();
        if !healthy {
            if let Some(c) = &self.cmd {
                let mut parts = c.split_whitespace();
                if let Some(exe) = parts.next() {
                    let mut cmd = std::process::Command::new(exe);
                    cmd.args(parts);
                    if crate::real::spawn_detached(cmd).is_ok() {
                        *self.spawned.lock().unwrap() = true;
                        for _ in 0..20 {
                            std::thread::sleep(Duration::from_millis(250));
                            let p = self.probe();
                            if p.0 {
                                healthy = true;
                                pid = p.1;
                                break;
                            }
                        }
                    }
                }
            }
        }
        self.status_with(healthy, pid)
    }

    pub fn status(&self) -> EverosStatus {
        let (h, p) = self.probe();
        self.status_with(h, p)
    }

    fn status_with(&self, healthy: bool, pid: Option<u32>) -> EverosStatus {
        let mut last = self.last_pid.lock().unwrap();
        if let (Some(old), Some(new)) = (*last, pid) {
            if old != new {
                *self.pid_stable.lock().unwrap() = false;
            }
        }
        if pid.is_some() {
            *last = pid;
        }
        EverosStatus {
            healthy,
            port: self.port,
            pid,
            pid_stable: *self.pid_stable.lock().unwrap(),
            spawned_by_ctl: *self.spawned.lock().unwrap(),
        }
    }
}

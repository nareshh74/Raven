//! Real implementations: detached process spawner, slot HTTP/JSON-RPC client, proxy admin client.
//! Slots expose `GET /health` + `/readyz` on their page port; lifecycle JSON-RPC 2.0 runs over the
//! slot's private authenticated WebSocket control plane (endpoint file `control.json`).
use crate::fsm::{DemoteReply, DrainStatus, Proxy, SlotIdentity, Slots};
use crate::http::request;
use crate::state::{lane_dir, Role, Slot};
use std::path::PathBuf;
use std::time::Duration;

const T: Duration = Duration::from_secs(5);
/// Max wait for a freshly spawned slot to report its `/health` identity.
const SPAWN_IDENTITY_TIMEOUT: Duration = Duration::from_secs(120);

pub fn free_port() -> std::io::Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

/// Identity reported by `GET /health` only (independent of readiness).
pub fn probe_health_identity(port: u16) -> Option<SlotIdentity> {
    let addr = format!("127.0.0.1:{port}");
    let r = request("GET", &addr, "/health", &[], None, Duration::from_secs(2)).ok()?;
    if r.status != 200 {
        return None;
    }
    let v = r.json()?;
    // Strict: every identity field must be present and well-formed (no defaulting epoch to 0).
    let boot_id = v.get("boot_id")?.as_str().filter(|b| !b.is_empty())?.to_string();
    let role = v.get("role")?.as_str().filter(|r| !r.is_empty())?.to_string();
    let epoch = v.get("epoch")?.as_u64()?;
    let pid = u32::try_from(v.get("pid")?.as_u64()?).ok()?;
    Some(SlotIdentity { boot_id, role, epoch, pid, ready: false })
}

/// `GET /readyz` == 200 (release verified + initialised).
pub fn probe_ready(port: u16) -> bool {
    request("GET", &format!("127.0.0.1:{port}"), "/readyz", &[], None, Duration::from_secs(2))
        .map_or(false, |r| r.status == 200)
}

/// Ready boot_id: /health identity and /readyz 200.
pub fn probe_boot_id(port: u16) -> Option<String> {
    let i = probe_health_identity(port)?;
    probe_ready(port).then_some(i.boot_id)
}

/// Windows Job Object holding a slot's whole process tree (trampoline launcher + python worker).
/// Deliberately NOT `KILL_ON_JOB_CLOSE`: closing the handle (daemon exit/restart) never kills slots.
pub struct JobHandle(usize);
impl Drop for JobHandle {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if self.0 != 0 {
                windows_sys::Win32::Foundation::CloseHandle(self.0 as windows_sys::Win32::Foundation::HANDLE);
            }
        }
    }
}

/// Owned process handle: a std `Child`, or (Windows) a raw handle from `CreateProcessW`.
pub enum ProcHandle {
    Std(std::process::Child),
    #[cfg(windows)]
    Raw { h: usize, pid: u32 },
}
impl ProcHandle {
    pub fn id(&self) -> u32 {
        match self {
            ProcHandle::Std(c) => c.id(),
            #[cfg(windows)]
            ProcHandle::Raw { pid, .. } => *pid,
        }
    }
    /// True once the process has exited.
    pub fn exited(&mut self) -> std::io::Result<bool> {
        match self {
            ProcHandle::Std(c) => c.try_wait().map(|r| r.is_some()),
            #[cfg(windows)]
            ProcHandle::Raw { h, .. } => {
                use windows_sys::Win32::Foundation::HANDLE;
                use windows_sys::Win32::System::Threading::GetExitCodeProcess;
                let mut code = 0u32;
                if unsafe { GetExitCodeProcess(*h as HANDLE, &mut code) } == 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(code != 259) // STILL_ACTIVE
            }
        }
    }
    pub fn kill(&mut self) -> std::io::Result<()> {
        match self {
            ProcHandle::Std(c) => c.kill(),
            #[cfg(windows)]
            ProcHandle::Raw { h, .. } => {
                use windows_sys::Win32::Foundation::HANDLE;
                if unsafe { windows_sys::Win32::System::Threading::TerminateProcess(*h as HANDLE, 1) } == 0 {
                    Err(std::io::Error::last_os_error())
                } else {
                    Ok(())
                }
            }
        }
    }
}
#[cfg(windows)]
impl Drop for ProcHandle {
    fn drop(&mut self) {
        if let ProcHandle::Raw { h, .. } = self {
            unsafe { windows_sys::Win32::Foundation::CloseHandle(*h as windows_sys::Win32::Foundation::HANDLE) };
        }
    }
}

/// Live OS objects of a slot spawned by this daemon run (pins pids; exact-object kill).
/// Stored in `HttpSlots::held` keyed by `(slot.pid, slot.boot_id)`.
pub struct Held {
    pub proc: ProcHandle,
    pub job: Option<JobHandle>,
}
impl Held {
    pub fn new(child: std::process::Child) -> Self {
        Held { proc: ProcHandle::Std(child), job: None }
    }
}

/// Create a (non-kill-on-close) Job Object and assign `child` to it. Windows only.
/// Racy for launchers that fork before assignment; `spawn_in_job` is the race-free path.
#[cfg(windows)]
pub fn attach_job(child: &std::process::Child) -> Result<JobHandle, String> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
    let j = create_job()?;
    if unsafe { AssignProcessToJobObject(j.0 as HANDLE, child.as_raw_handle() as HANDLE) } == 0 {
        return Err(format!("AssignProcessToJobObject failed: {}", std::io::Error::last_os_error()));
    }
    Ok(j)
}

/// `CreateJobObjectW` WITHOUT kill-on-close.
#[cfg(windows)]
fn create_job() -> Result<JobHandle, String> {
    let j = unsafe { windows_sys::Win32::System::JobObjects::CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if j.is_null() {
        return Err(format!("CreateJobObjectW failed: {}", std::io::Error::last_os_error()));
    }
    Ok(JobHandle(j as usize))
}

/// Append one argument using the MSVCRT / `CommandLineToArgvW` quoting rules.
#[cfg(windows)]
fn push_arg(out: &mut Vec<u16>, a: &std::ffi::OsStr) {
    use std::os::windows::ffi::OsStrExt;
    let (bsl, q) = (b'\\' as u16, b'"' as u16);
    let w: Vec<u16> = a.encode_wide().collect();
    let quote = w.is_empty() || w.iter().any(|&c| c == b' ' as u16 || c == b'\t' as u16 || c == q);
    if quote {
        out.push(q);
    }
    let mut bs = 0usize;
    for c in w {
        if c == bsl {
            bs += 1;
            continue;
        }
        let n = if c == q { bs * 2 + 1 } else { bs };
        out.extend(std::iter::repeat(bsl).take(n));
        bs = 0;
        out.push(c);
    }
    if quote {
        out.extend(std::iter::repeat(bsl).take(bs * 2));
        out.push(q);
    } else {
        out.extend(std::iter::repeat(bsl).take(bs));
    }
}

/// Environment block (parent env + `cmd` overrides), sorted case-insensitively, double-NUL ended.
#[cfg(windows)]
fn env_block(cmd: &std::process::Command) -> Vec<u16> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStrExt;
    let mut env: Vec<(OsString, OsString)> = std::env::vars_os().collect();
    let up = |k: &OsString| k.to_string_lossy().to_uppercase();
    for (k, v) in cmd.get_envs() {
        let ku = k.to_string_lossy().to_uppercase();
        env.retain(|(e, _)| up(e) != ku);
        if let Some(v) = v {
            env.push((k.to_os_string(), v.to_os_string()));
        }
    }
    env.sort_by_key(|(k, _)| up(k));
    let mut b: Vec<u16> = Vec::new();
    for (k, v) in env {
        b.extend(k.encode_wide());
        b.push(b'=' as u16);
        b.extend(v.encode_wide());
        b.push(0);
    }
    b.push(0);
    b
}

/// Race-free Windows launch: create the (non-kill-on-close) Job Object, `CreateProcessW` with
/// `CREATE_SUSPENDED`, assign the still-suspended process to the job, THEN resume it, so neither a
/// trampoline launcher nor its python worker can ever run outside the job. stdout/stderr go to
/// `log`. Any failure terminates the process and returns the exact OS error.
#[cfg(windows)]
pub fn spawn_in_job(cmd: &std::process::Command, log: &std::path::Path) -> Result<(ProcHandle, JobHandle), String> {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, SetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT};
    use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, ResumeThread, TerminateProcess, CREATE_NEW_PROCESS_GROUP, CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT,
        DETACHED_PROCESS, PROCESS_INFORMATION, STARTF_USESTDHANDLES, STARTUPINFOW,
    };
    let os = |what: &str| format!("{what}: {}", std::io::Error::last_os_error());
    let mut line: Vec<u16> = Vec::new();
    push_arg(&mut line, cmd.get_program());
    for a in cmd.get_args() {
        line.push(b' ' as u16);
        push_arg(&mut line, a);
    }
    if line.contains(&0) {
        return Err("command line contains NUL".into());
    }
    line.push(0);
    let env = env_block(cmd);
    let cwd: Option<Vec<u16>> = cmd.get_current_dir().map(|d| d.as_os_str().encode_wide().chain(Some(0)).collect());
    let out = std::fs::OpenOptions::new().create(true).append(true).open(log).map_err(|e| format!("open {}: {e}", log.display()))?;
    let err = out.try_clone().map_err(|e| e.to_string())?;
    let nul = std::fs::File::open("NUL").map_err(|e| format!("open NUL: {e}"))?;
    for f in [&out, &err, &nul] {
        if unsafe { SetHandleInformation(f.as_raw_handle() as HANDLE, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) } == 0 {
            return Err(os("SetHandleInformation"));
        }
    }
    let job = create_job()?;
    let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
    si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul.as_raw_handle() as HANDLE;
    si.hStdOutput = out.as_raw_handle() as HANDLE;
    si.hStdError = err.as_raw_handle() as HANDLE;
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    let ok = unsafe {
        CreateProcessW(
            std::ptr::null(),
            line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1,
            CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | CREATE_UNICODE_ENVIRONMENT,
            env.as_ptr() as *const _,
            cwd.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            &si,
            &mut pi,
        )
    };
    if ok == 0 {
        return Err(os("CreateProcessW"));
    }
    if unsafe { AssignProcessToJobObject(job.0 as HANDLE, pi.hProcess) } == 0 {
        let e = os("AssignProcessToJobObject");
        unsafe {
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
        return Err(e);
    }
    let resume_err = (unsafe { ResumeThread(pi.hThread) } == u32::MAX).then(|| os("ResumeThread"));
    unsafe { CloseHandle(pi.hThread) };
    let proc = ProcHandle::Raw { h: pi.hProcess as usize, pid: pi.dwProcessId };
    if let Some(e) = resume_err {
        let _ = terminate_job(&job); // proc + job drop => handles closed
        return Err(e);
    }
    Ok((proc, job))
}

/// Process ids currently in the job (Windows).
#[cfg(windows)]
pub fn job_pids(job: &JobHandle) -> Vec<u32> {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{JobObjectBasicProcessIdList, QueryInformationJobObject, JOBOBJECT_BASIC_PROCESS_ID_LIST};
    let mut buf = vec![0u64; 2 + 256];
    unsafe {
        if QueryInformationJobObject(job.0 as HANDLE, JobObjectBasicProcessIdList, buf.as_mut_ptr() as *mut _, (buf.len() * 8) as u32, std::ptr::null_mut()) == 0 {
            return Vec::new();
        }
        let base = buf.as_ptr() as *const JOBOBJECT_BASIC_PROCESS_ID_LIST;
        let n = (*base).NumberOfProcessIdsInList as usize;
        let ids = std::ptr::addr_of!((*base).ProcessIdList) as *const usize;
        (0..n.min(256)).map(|i| *ids.add(i) as u32).collect()
    }
}

#[cfg(windows)]
pub fn pid_in_job(job: &JobHandle, pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::IsProcessInJob;
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut r = 0i32;
        let ok = IsProcessInJob(h, job.0 as HANDLE, &mut r) != 0 && r != 0;
        CloseHandle(h);
        ok
    }
}

#[cfg(windows)]
pub fn terminate_job(job: &JobHandle) -> Result<(), String> {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::TerminateJobObject;
    if unsafe { TerminateJobObject(job.0 as HANDLE, 1) } == 0 {
        Err("TerminateJobObject failed".into())
    } else {
        Ok(())
    }
}
#[cfg(not(windows))]
fn terminate_job(_: &JobHandle) -> Result<(), String> {
    Err("no job objects on this platform".into())
}

/// POSIX: `pid` is `anc` or descends from it via the /proc parent chain.
#[cfg(not(windows))]
fn descends_from(pid: u32, anc: u32) -> bool {
    let mut p = pid;
    for _ in 0..32 {
        if p == anc {
            return true;
        }
        let Ok(t) = std::fs::read_to_string(format!("/proc/{p}/stat")) else { return false };
        let Some(pp) = t.rsplit_once(')').and_then(|(_, r)| r.split_whitespace().nth(1)?.parse::<u32>().ok()) else {
            return false;
        };
        if pp <= 1 {
            return false;
        }
        p = pp;
    }
    false
}

/// Poll `/health` until the reported pid is the spawned process or a verified member of its
/// tree (Windows: trampoline launcher -> python worker). Returns the strict worker identity.
pub fn await_worker(
    spawned: u32,
    timeout: Duration,
    poll: Duration,
    probe: &dyn Fn() -> Option<SlotIdentity>,
    member: &dyn Fn(u32) -> bool,
    exited: &dyn Fn() -> bool,
) -> Result<SlotIdentity, String> {
    let end = std::time::Instant::now() + timeout;
    let mut last = "no /health yet".to_string();
    loop {
        if exited() {
            return Err("slot exited before /health identity".into());
        }
        if let Some(i) = probe() {
            if !i.boot_id.is_empty() && !i.role.is_empty() && (i.pid == spawned || member(i.pid)) {
                return Ok(i);
            }
            last = format!("health pid {} not spawned pid {spawned} nor in its process tree", i.pid);
        }
        if std::time::Instant::now() >= end {
            return Err(format!("slot identity timeout: {last}"));
        }
        std::thread::sleep(poll);
    }
}

fn kill_held(h: &mut Held) -> Result<(), String> {
    match &h.job {
        Some(j) => terminate_job(j)?, // atomic: trampoline + worker, no pid-reuse race
        None => {
            let _ = kill_tree(h.proc.id());
        }
    }
    if let Err(e) = h.proc.kill() {
        if !matches!(h.proc.exited(), Ok(true)) {
            return Err(format!("kill pid {}: {e}", h.proc.id()));
        }
    }
    Ok(())
}

/// Terminate a slot process only when it is verifiably the exact process we started.
/// * `held`: live `Held` from `spawn` (job + child handle): terminate that exact object.
/// * otherwise (re-adopted after a daemon restart): require a non-empty recorded boot_id, a live
///   `/health` matching boot_id + pid, AND the recorded OS start id matching the live process,
///   checked and killed on one opened handle by `kill_verified(pid, start_id)`.
/// Unverifiable identity => Err (unless the OS confirms the pid is dead); never assume cleanup.
pub fn stop_slot(
    s: &Slot,
    held: Option<&mut Held>,
    alive: &dyn Fn(u32) -> bool,
    health: &dyn Fn(u16) -> Option<SlotIdentity>,
    kill_verified: &dyn Fn(u32, u64) -> Result<(), String>,
    settle: Duration,
) -> Result<(), String> {
    if let Some(h) = held {
        if h.job.is_none() && matches!(h.proc.exited(), Ok(true)) {
            return Ok(());
        }
        kill_held(h)?;
        let end = std::time::Instant::now() + settle;
        loop {
            let worker_gone = s.pid == h.proc.id() || !alive(s.pid);
            match h.proc.exited() {
                Ok(true) if worker_gone => return Ok(()),
                Ok(_) if std::time::Instant::now() < end => std::thread::sleep(Duration::from_millis(20)),
                Ok(_) => return Err(format!("pid {} still alive after kill", s.pid)),
                Err(e) => return Err(format!("wait pid {}: {e}", s.pid)),
            }
        }
    }
    if !alive(s.pid) {
        return Ok(());
    }
    if s.boot_id.is_empty() {
        return Err(format!("pid {} alive but no boot_id recorded; refusing to kill", s.pid));
    }
    let Some(start) = s.process_start_id else {
        return Err(format!("pid {} alive but no process start id recorded; refusing to kill (pid reuse risk)", s.pid));
    };
    match health(s.port) {
        Some(i) if i.boot_id == s.boot_id && i.pid == s.pid => {}
        Some(_) => return Err(format!("pid {} alive but /health identity mismatch (recycled pid?); not killing", s.pid)),
        None => return Err(format!("pid {} alive but /health unreachable; refusing unverified kill", s.pid)),
    }
    kill_verified(s.pid, start)?;
    let end = std::time::Instant::now() + settle;
    while alive(s.pid) {
        if std::time::Instant::now() >= end {
            return Err(format!("pid {} still alive after kill", s.pid));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PidState {
    Alive,
    Dead,
    /// OS query failed (e.g. access denied): liveness cannot be established.
    Unknown,
}

/// Map `kill(pid, 0)` to liveness: ESRCH (3) => Dead; success or EPERM (1) => Alive; else Unknown.
pub fn pid_state_from_kill(r: Result<(), Option<i32>>) -> PidState {
    match r {
        Ok(()) | Err(Some(1)) => PidState::Alive,
        Err(Some(3)) => PidState::Dead,
        Err(_) => PidState::Unknown,
    }
}

/// Conservative liveness: only a confirmed-dead process counts as dead.
pub fn pid_alive(pid: u32) -> bool {
    pid_state(pid) != PidState::Dead
}

#[cfg(windows)]
pub fn pid_state(pid: u32) -> PidState {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_INVALID_PARAMETER};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            // No such pid is the only confirmed-dead signal; access/other failures are unknown.
            return if GetLastError() == ERROR_INVALID_PARAMETER { PidState::Dead } else { PidState::Unknown };
        }
        let mut code = 0u32;
        let r = if GetExitCodeProcess(h, &mut code) == 0 {
            PidState::Unknown
        } else if code == 259 {
            PidState::Alive // STILL_ACTIVE
        } else {
            PidState::Dead
        };
        CloseHandle(h);
        r
    }
}
#[cfg(not(windows))]
pub fn pid_state(pid: u32) -> PidState {
    let Ok(p) = i32::try_from(pid) else { return PidState::Unknown };
    // kill(pid, 0) separates "no such process" from permission/other failures; never /proc existence.
    let r = if unsafe { libc::kill(p, 0) } == 0 { Ok(()) } else { Err(std::io::Error::last_os_error().raw_os_error()) };
    pid_state_from_kill(r)
}

fn kill_tree(pid: u32) -> Result<(), String> {
    #[cfg(windows)]
    let o = std::process::Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).output();
    #[cfg(not(windows))]
    let o = std::process::Command::new("pkill").args(["-KILL", "-P", &pid.to_string()]).output();
    run_kill(o)
}

/// OS process creation time of `pid` (Windows FILETIME ticks; POSIX /proc starttime). None if unavailable.
#[cfg(windows)]
pub fn process_start_id(pid: u32) -> Option<u64> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return None;
        }
        let r = creation_time(h);
        CloseHandle(h);
        r
    }
}
#[cfg(windows)]
unsafe fn creation_time(h: windows_sys::Win32::Foundation::HANDLE) -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetProcessTimes;
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    if GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) == 0 {
        return None;
    }
    Some(((c.dwHighDateTime as u64) << 32) | c.dwLowDateTime as u64)
}
#[cfg(not(windows))]
pub fn process_start_id(pid: u32) -> Option<u64> {
    let t = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    t.rsplit_once(')')?.1.split_whitespace().nth(19)?.parse().ok() // field 22 (starttime)
}

/// Kill `pid` only if the process opened right now has creation time `start`; the check and the
/// terminate use the SAME opened handle, so the pid cannot be recycled in between.
#[cfg(windows)]
pub fn kill_verified(pid: u32, start: u64) -> Result<(), String> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, TerminateProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_TERMINATE};
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE, 0, pid);
        if h.is_null() {
            return Err(format!("open pid {pid} failed"));
        }
        let r = if creation_time(h) != Some(start) {
            Err(format!("pid {pid} start time mismatch (recycled pid); not killing"))
        } else {
            let _ = kill_tree(pid); // handle still open => pid pinned
            if TerminateProcess(h, 1) == 0 {
                Err(format!("TerminateProcess pid {pid} failed"))
            } else {
                Ok(())
            }
        };
        CloseHandle(h);
        r
    }
}
#[cfg(not(windows))]
pub fn kill_verified(pid: u32, _start: u64) -> Result<(), String> {
    // Check-then-kill by numeric pid is racy and no pid-pinning handle (pidfd) is wired in here.
    Err(format!("pid {pid}: handle-verified kill of a re-adopted slot is unsupported on this platform; refusing"))
}

/// Spawn a process fully detached from this daemon (survives raven-ctl restart). The returned
/// `Child` keeps the OS handle open so the pid cannot be recycled while we hold it.
pub fn spawn_detached(mut cmd: std::process::Command) -> std::io::Result<std::process::Child> {
    use std::process::Stdio;
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS);
    }
    cmd.spawn()
}

pub struct HttpSlots {
    pub root: PathBuf,
    pub everos_port: u16,
    /// Provisioned as RAVEN_SERVE_TOKEN so the token published in serve.json authenticates.
    pub serve_token: String,
    /// Keyed by (worker pid, boot_id).
    pub held: std::sync::Mutex<std::collections::HashMap<(u32, String), Held>>,
}

pub fn control_file(s: &Slot) -> PathBuf {
    PathBuf::from(&s.slot_dir).join("control.json")
}

/// Authenticated WebSocket JSON-RPC call; the reply must carry the request id and a result.
fn rpc(s: &Slot, method: &str, params: serde_json::Value) -> Result<serde_json::Value, String> {
    use tungstenite::Message;
    let ep: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(control_file(s)).map_err(|e| format!("control endpoint: {e}"))?,
    )
    .map_err(|e| format!("control endpoint json: {e}"))?;
    let host = ep.get("host").and_then(|v| v.as_str()).unwrap_or("127.0.0.1");
    let port = ep.get("port").and_then(|v| v.as_u64()).ok_or("control endpoint: no port")?;
    let token = ep.get("token").and_then(|v| v.as_str()).ok_or("control endpoint: no token")?;
    if host != "127.0.0.1" && host != "localhost" {
        return Err(format!("control endpoint not loopback: {host}"));
    }
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().map_err(|e| format!("{e}"))?;
    let tcp = std::net::TcpStream::connect_timeout(&addr, T).map_err(|e| e.to_string())?;
    let _ = tcp.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = tcp.set_write_timeout(Some(T));
    let (mut ws, _) = tungstenite::client(format!("ws://127.0.0.1:{port}/ws"), tcp).map_err(|e| e.to_string())?;
    ws.send(Message::text(token)).map_err(|e| e.to_string())?;
    let id = 1;
    let req = serde_json::json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
    ws.send(Message::text(req.to_string())).map_err(|e| e.to_string())?;
    let out = loop {
        match ws.read().map_err(|e| e.to_string())? {
            Message::Text(t) => {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(t.as_str()) else { continue };
                if v.get("id") == Some(&serde_json::json!(id)) {
                    break v;
                }
            }
            Message::Close(_) => return Err("control plane closed".into()),
            _ => {}
        }
    };
    let _ = ws.close(None);
    if let Some(e) = out.get("error") {
        return Err(e.to_string());
    }
    out.get("result").cloned().ok_or_else(|| "rpc reply has no result".to_string())
}

impl Slots for HttpSlots {
    fn spawn(&self, lane: &str, release: &str, role: Role, epoch: u64) -> Result<Slot, String> {
        let port = free_port().map_err(|e| e.to_string())?;
        let exe = crate::release::launcher(&self.root, release)?;
        let ldir = lane_dir(&self.root, lane);
        let sdir = ldir.join("slots").join(format!("{release}-{port}"));
        std::fs::create_dir_all(&sdir).map_err(|e| e.to_string())?;
        let mut cmd = std::process::Command::new(exe);
        cmd.args(["gateway", "--role", role.as_str(), "--page-port", &port.to_string()])
            .env("RAVEN_LANE_DIR", &ldir)
            .env("RAVEN_CONTROL_ENDPOINT_FILE", sdir.join("control.json"))
            .env("RAVEN_SERVE_PORT_STRICT", "1")
            .env("RAVEN_RELEASE_VERIFIED", "1") // launcher + manifest verified just above
            .env("RAVEN_SERVE_TOKEN", &self.serve_token)
            .env("RAVEN_MANAGED_BY", "raven-ctl")
            .env("RAVEN_EVEROS_MODE", "attach-only")
            .env("RAVEN_EVEROS_PORT", self.everos_port.to_string())
            .current_dir(&sdir);
        if role == Role::Standby {
            cmd.env("RAVEN_CONFIG_READONLY", "1");
        }
        // Windows: CREATE_SUSPENDED + assign-to-job + resume (no worker can escape the job).
        #[cfg(windows)]
        let (proc, job) = {
            let (p, j) = spawn_in_job(&cmd, &sdir.join("slot.log"))?;
            (p, Some(j))
        };
        #[cfg(not(windows))]
        let (proc, job) = (ProcHandle::Std(spawn_detached(cmd).map_err(|e| e.to_string())?), None::<JobHandle>);
        let spawned = proc.id();
        let child = std::cell::RefCell::new(proc);
        let member = |pid: u32| -> bool {
            #[cfg(windows)]
            {
                job.as_ref().map_or(false, |j| pid_in_job(j, pid))
            }
            #[cfg(not(windows))]
            {
                descends_from(pid, spawned)
            }
        };
        let exited = || matches!(child.borrow_mut().exited(), Ok(true));
        let id = await_worker(spawned, SPAWN_IDENTITY_TIMEOUT, Duration::from_millis(100), &|| probe_health_identity(port), &member, &exited);
        let mut held = Held { proc: child.into_inner(), job };
        let id = match id {
            Ok(i) => i,
            Err(e) => {
                let _ = kill_held(&mut held);
                return Err(e);
            }
        };
        let Some(start) = process_start_id(id.pid) else {
            let _ = kill_held(&mut held);
            return Err(format!("cannot read process start id of worker pid {}", id.pid));
        };
        self.held.lock().unwrap().insert((id.pid, id.boot_id.clone()), held);
        Ok(Slot {
            pid: id.pid,
            boot_id: id.boot_id,
            port,
            slot_dir: sdir.to_string_lossy().into(),
            lane_dir: ldir.to_string_lossy().into(),
            release: release.into(),
            role,
            epoch,
            process_start_id: Some(start),
        })
    }
    fn health(&self, s: &Slot) -> Result<String, String> {
        if !pid_alive(s.pid) {
            return Err("process exited".into());
        }
        let i = probe_health_identity(s.port).ok_or("health failed")?;
        if i.pid != s.pid || (!s.boot_id.is_empty() && i.boot_id != s.boot_id) {
            return Err(format!("health identity mismatch for pid {}", s.pid));
        }
        probe_ready(s.port).then_some(i.boot_id).ok_or_else(|| "not ready".into())
    }
    fn drain_status(&self, s: &Slot) -> Result<DrainStatus, String> {
        let v = rpc(s, "gateway.drain_status", serde_json::json!({}))?;
        let n = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
        let drained = v.get("drained").and_then(|x| x.as_bool()).ok_or("drain_status: no drained field")?;
        // Python's `drained` is authoritative; fold persisted-work counters in so idle() cannot lie.
        let extra = n("subagents") + n("questions") + n("page_questions") + n("any_turn_in_flight") + n("watch_work") + n("remote_runs") + n("dag_store");
        Ok(DrainStatus {
            active_turns: n("active_turns"),
            local_dags: n("local_dags"),
            work_nodes: extra + if drained { 0 } else { 1 },
        })
    }
    fn demote(&self, s: &Slot) -> Result<DemoteReply, String> {
        let v = rpc(s, "gateway.demote", serde_json::json!({}))?;
        let ok = v.get("ok").and_then(|x| x.as_bool()).ok_or("demote: reply has no ok")?;
        Ok(DemoteReply { ok, busy: v.get("reason").and_then(|x| x.as_str()) == Some("busy") })
    }
    fn promote(&self, s: &Slot, epoch: u64) -> Result<(), String> {
        let v = rpc(s, "gateway.promote", serde_json::json!({"epoch": epoch}))?;
        match (v.get("ok").and_then(|x| x.as_bool()), v.get("role").and_then(|x| x.as_str())) {
            (Some(true), Some("active")) => Ok(()),
            _ => Err(format!("promote not confirmed: {v}")),
        }
    }
    fn identity(&self, s: &Slot) -> Result<SlotIdentity, String> {
        if !pid_alive(s.pid) {
            return Err("process exited".into());
        }
        let mut i = probe_health_identity(s.port).ok_or("health failed")?;
        i.ready = probe_ready(s.port);
        Ok(i)
    }
    fn stop(&self, s: &Slot) -> Result<(), String> {
        let mut held = self.held.lock().unwrap();
        let key = (s.pid, s.boot_id.clone());
        let r = stop_slot(s, held.get_mut(&key), &pid_alive, &probe_health_identity, &kill_verified, Duration::from_secs(5));
        if r.is_ok() {
            held.remove(&key);
        }
        r
    }
    fn is_alive(&self, s: &Slot) -> Result<bool, String> {
        match pid_state(s.pid) {
            PidState::Alive => Ok(true),
            PidState::Dead => Ok(false),
            PidState::Unknown => Err(format!("pid {} liveness unknown", s.pid)),
        }
    }
}

pub struct HttpProxy {
    pub admin: String, // host:port
    pub token: String,
}

impl HttpProxy {
    fn call(&self, method: &str, path: &str, body: Option<serde_json::Value>) -> Result<(), String> {
        let auth = format!("Bearer {}", self.token);
        let b = body.map(|v| v.to_string());
        let r = request(method, &self.admin, path, &[("Authorization", &auth)], b.as_deref(), T)
            .map_err(|e| e.to_string())?;
        if (200..300).contains(&r.status) {
            Ok(())
        } else {
            Err(format!("proxy {path}: HTTP {}", r.status))
        }
    }
}

impl Proxy for HttpProxy {
    fn hold(&self, lane: &str) -> Result<(), String> {
        self.call("PUT", &format!("/routes/lane/{lane}"), Some(serde_json::json!({"hold": true})))
    }
    fn release(&self, lane: &str) -> Result<(), String> {
        self.call("PUT", &format!("/routes/lane/{lane}"), Some(serde_json::json!({"hold": false})))
    }
    fn flip(&self, lane: &str, port: u16) -> Result<(), String> {
        self.call(
            "PUT",
            &format!("/routes/lane/{lane}"),
            Some(serde_json::json!({"upstream": format!("127.0.0.1:{port}"), "hold": false})),
        )
    }
    fn flip_held(&self, lane: &str, port: u16) -> Result<(), String> {
        self.call(
            "PUT",
            &format!("/routes/lane/{lane}"),
            Some(serde_json::json!({"upstream": format!("127.0.0.1:{port}"), "hold": true})),
        )
    }
    fn disconnect_streams(&self, lane: &str) -> Result<(), String> {
        self.call("POST", &format!("/routes/lane/{lane}/disconnect-streams"), Some(serde_json::json!({})))
    }
    fn clear(&self, lane: &str) -> Result<(), String> {
        match self.call("DELETE", &format!("/routes/lane/{lane}"), None) {
            Err(e) if e.ends_with("HTTP 404") => Ok(()), // already absent
            r => r,
        }
    }
}

fn run_kill(o: std::io::Result<std::process::Output>) -> Result<(), String> {
    match o {
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => Err(format!("kill failed: {}", String::from_utf8_lossy(&o.stderr).trim())),
        Err(e) => Err(format!("kill failed: {e}")),
    }
}

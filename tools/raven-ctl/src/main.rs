use raven_ctl::api;
use raven_ctl::ctl::Ctl;
use raven_ctl::everos::Everos;
use raven_ctl::fsm::Config;
use raven_ctl::http::{client_timeout, request, serve};
use raven_ctl::real::{pid_alive, probe_boot_id, HttpProxy, HttpSlots};
use raven_ctl::release;
use raven_ctl::sleep::SleepGuard;
use raven_ctl::state::State;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEFAULT_CTL_ADDR: &str = "127.0.0.1:18795";

/// Loopback-only override shared by daemon and CLI.
fn ctl_addr() -> String {
    match std::env::var("RAVEN_CTL_ADDR") {
        Ok(a) if a.parse::<std::net::SocketAddr>().is_ok_and(|s| s.ip().is_loopback()) => a,
        _ => DEFAULT_CTL_ADDR.to_string(),
    }
}

fn root() -> PathBuf {
    std::env::var("RAVEN_CTL_HOME").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".into())).join("raven-ctl")
    })
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn token(root: &std::path::Path) -> Result<String, String> {
    let p = root.join("token");
    if let Ok(t) = std::fs::read_to_string(&p) {
        if !t.trim().is_empty() {
            return Ok(t.trim().to_string());
        }
    }
    let mut buf = [0u8; 32];
    getrandom::fill(&mut buf).map_err(|e| format!("os randomness: {e}"))?;
    let t = hex::encode(buf);
    raven_ctl::state::atomic_write(&p, t.as_bytes()).map_err(|e| format!("persist token {}: {e}", p.display()))?;
    Ok(t)
}

fn build_ctl(root: PathBuf) -> Result<Ctl, String> {
    let mut st = State::load(&root);
    st.readopt(&pid_alive, &probe_boot_id);
    st.backfill_start_ids(&raven_ctl::real::process_start_id, &|port| {
        raven_ctl::real::probe_health_identity(port).map(|i| (i.boot_id, i.pid))
    });
    let tok = token(&root)?;
    let proxy_host = "127.0.0.1".to_string();
    let proxy_port: u16 = std::env::var("RAVEN_PROXY_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(18792);
    let admin = std::env::var("RAVEN_PROXY_ADMIN").unwrap_or_else(|_| "127.0.0.1:18796".into());
    let everos_port = 18791;
    let ctl = Ctl {
        slots: Box::new(HttpSlots { root: root.clone(), everos_port, serve_token: std::env::var("RAVEN_PROXY_TOKEN").unwrap_or_default(), held: Default::default() }),
        proxy: Box::new(HttpProxy { admin, token: std::env::var("RAVEN_PROXY_ADMIN_TOKEN").unwrap_or_default() }),
        everos: Everos::new(everos_port, std::env::var("RAVEN_EVEROS_CMD").ok()),
        cfg: Config::default(),
        state: Mutex::new(st),
        cutover_lock: Mutex::new(()),
        token: tok,
        proxy_host,
        proxy_port,
        proxy_token: std::env::var("RAVEN_PROXY_TOKEN").unwrap_or_default(),
        root,
    };
    let _ = ctl.state.lock().unwrap().save(&ctl.root);
    Ok(ctl)
}

fn call(method: &str, path: &str, body: Option<&str>) -> Result<(u16, String), String> {
    let tok = token(&root())?;
    let auth = format!("Bearer {tok}");
    request(method, &ctl_addr(), path, &[("Authorization", &auth)], body, client_timeout(path, std::env::var("RAVEN_CTL_CLIENT_TIMEOUT_SECS").ok().as_deref()))
        .map(|r| (r.status, r.body))
        .map_err(|e| format!("raven-ctl daemon unreachable at {}: {e} (run `raven-ctl daemon`)", ctl_addr()))
}

fn run() -> Result<i32, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let lane = arg(&args, "--lane").unwrap_or_else(|| "prod".into());
    match sub {
        "daemon" => {
            let ctl = Arc::new(build_ctl(root())?);
            for (lane, e) in ctl.reconcile_all() {
                eprintln!("raven-ctl: reconcile {lane}: {e}");
            }
            let srv = serve(&ctl_addr(), api::handler(ctl.clone())).map_err(|e| e.to_string())?;
            eprintln!("raven-ctl listening on 127.0.0.1:{}", srv.port);
            let mut guard = SleepGuard::default();
            loop {
                guard.update(ctl.any_busy());
                std::thread::sleep(Duration::from_secs(5));
            }
        }
        "status" | "ensure-prod" | "up" | "upgrade" | "rollback" => {
            let (m, p, b): (&str, String, Option<String>) = match sub {
                "status" => ("GET", "/status".into(), None),
                "ensure-prod" => ("POST", "/v1/host/ensure-prod".into(), Some("{}".into())),
                "up" => ("POST", format!("/v1/lanes/{lane}/wake"), Some("{}".into())),
                "upgrade" => {
                    let rel = arg(&args, "--release").ok_or("--release required")?;
                    ("POST", format!("/v1/lanes/{lane}/upgrade"), Some(serde_json::json!({"release": rel}).to_string()))
                }
                _ => ("POST", format!("/v1/lanes/{lane}/rollback"), Some("{}".into())),
            };
            let (code, body) = call(m, &p, b.as_deref())?;
            println!("{body}");
            Ok(if (200..300).contains(&code) { 0 } else { 1 })
        }
        "release" => {
            let r = root();
            match args.get(1).map(|s| s.as_str()) {
                Some("list") => {
                    let cur = release::current(&r);
                    for v in release::list(&r) {
                        println!("{}{v}", if cur.as_deref() == Some(&v) { "* " } else { "  " });
                    }
                }
                Some("build") => {
                    let v = arg(&args, "--version").ok_or("--version required")?;
                    let venv = arg(&args, "--venv").ok_or("--venv <dir> required")?;
                    let sp = arg(&args, "--skillpack");
                    let m = release::build(&r, &v, std::path::Path::new(&venv), sp.as_deref().map(std::path::Path::new))?;
                    println!("built {} ({} files)", m.version, m.files.len());
                    if args.iter().any(|a| a == "--activate") {
                        release::activate(&r, &v)?;
                        println!("activated {v}");
                    }
                }
                Some("activate") => {
                    let v = args.get(2).ok_or("version required")?;
                    release::activate(&r, v)?;
                }
                _ => return Err("usage: release build|list|activate".into()),
            }
            Ok(0)
        }
        _ => {
            println!("usage: raven-ctl daemon | status | up --lane L | upgrade --lane L --release V | rollback --lane L | release build|list|activate | ensure-prod");
            Ok(0)
        }
    }
}

fn main() {
    match run() {
        Ok(c) => std::process::exit(c),
        Err(e) => {
            eprintln!("raven-ctl: {e}");
            std::process::exit(2);
        }
    }
}

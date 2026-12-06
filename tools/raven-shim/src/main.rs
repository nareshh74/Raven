use raven_shim::{discover_serve, extract_lane, resolve_target, Env};
use std::process::{Command, Stdio};

fn main() {
    let env: Env = std::env::vars().collect();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let la = match extract_lane(&argv, &env) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("raven: {e}");
            std::process::exit(2);
        }
    };
    let target = match resolve_target(&env) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("raven: {e}");
            std::process::exit(127);
        }
    };
    let mut cmd = Command::new(&target);
    cmd.args(&la.args).stdin(Stdio::inherit()).stdout(Stdio::inherit()).stderr(Stdio::inherit());
    if let Some(d) = &la.lane_dir {
        cmd.env("RAVEN_LANE_DIR", d);
        if let Some((h, p, t)) = discover_serve(&env, la.lane.as_deref().unwrap_or_default(), d) {
            cmd.env("RAVEN_SERVE_HOST", h).env("RAVEN_SERVE_PORT", p.to_string());
            if !t.is_empty() {
                cmd.env("RAVEN_SERVE_TOKEN", t);
            }
        }
    }
    match cmd.status() {
        Ok(s) => std::process::exit(s.code().unwrap_or(1)),
        Err(e) => {
            eprintln!("raven: cannot run {}: {e}", target.display());
            std::process::exit(126);
        }
    }
}

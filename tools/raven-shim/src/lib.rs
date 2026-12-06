//! Release resolution and `--lane` handling for the raven shim.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Environment view (injectable for tests).
pub type Env = HashMap<String, String>;

pub fn ctl_root(env: &Env) -> Option<PathBuf> {
    env.get("RAVEN_CTL_HOME")
        .map(PathBuf::from)
        .or_else(|| env.get("LOCALAPPDATA").map(|l| Path::new(l).join("raven-ctl")))
}

fn exe_in(release_dir: &Path) -> PathBuf {
    release_dir.join("venv").join("Scripts").join("raven.exe")
}

fn valid_version(v: &str) -> bool {
    // Same rule as raven-ctl: ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$, no `..`.
    v.len() <= 64
        && v.chars().next().map_or(false, |c| c.is_ascii_alphanumeric())
        && v.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_')
        && !v.contains("..")
}

fn safe_rel(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.contains(':')
        && !rel.contains('\\')
        && rel.split('/').all(|c| !c.is_empty() && c != "." && c != "..")
}

#[cfg(windows)]
fn is_reparse(md: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    md.file_attributes() & 0x0400 != 0
}
#[cfg(not(windows))]
fn is_reparse(_: &std::fs::Metadata) -> bool {
    false
}

/// Reject links/junctions on every component from the trusted `ctl_root` down to
/// `ctl_root/<rel>`, then require canonical containment in the canonical `ctl_root`.
fn contained_from(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let chain = |p: &Path| -> Result<(), String> {
        let md = std::fs::symlink_metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
        if md.file_type().is_symlink() || is_reparse(&md) {
            return Err(format!("link in release: {}", p.display()));
        }
        Ok(())
    };
    if !safe_rel(rel) {
        return Err(format!("manifest path escapes release: {rel}"));
    }
    chain(root)?;
    let mut cur = root.to_path_buf();
    for c in rel.split('/') {
        cur.push(c);
        chain(&cur)?;
    }
    let croot = std::fs::canonicalize(root).map_err(|e| e.to_string())?;
    let target = std::fs::canonicalize(&cur).map_err(|e| format!("{rel}: {e}"))?;
    if !target.starts_with(&croot) {
        return Err(format!("path escapes release: {rel}"));
    }
    Ok(cur)
}

fn sha_hex(p: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let d = Sha256::digest(std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?);
    Ok(d.iter().map(|b| format!("{b:02x}")).collect())
}

const LAUNCHER_REL: &str = "venv/Scripts/raven.exe";

/// Verify a managed release exactly like raven-ctl's launch check (links, containment, launcher hash).
pub fn verify_managed(ctl_root: &Path, version: &str) -> Result<PathBuf, String> {
    if !valid_version(version) {
        return Err(format!("managed release rejected: invalid version {version:?}"));
    }
    let mpath = contained_from(ctl_root, &format!("releases/{version}/manifest.json"))
        .map_err(|e| format!("managed release {version}: {e}"))?;
    let m: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(mpath).map_err(|e| format!("managed release {version}: manifest.json: {e}"))?,
    )
    .map_err(|e| format!("managed release {version}: manifest.json: {e}"))?;
    if m.get("version").and_then(|v| v.as_str()) != Some(version) {
        return Err(format!("managed release {version}: manifest version mismatch"));
    }
    let files = m.get("files").and_then(|f| f.as_object()).ok_or("manifest has no files")?;
    for rel in files.keys() {
        contained_from(ctl_root, &format!("releases/{version}/{rel}")).map_err(|e| format!("managed release {version}: {e}"))?;
    }
    let want = files
        .get(LAUNCHER_REL)
        .and_then(|h| h.as_str())
        .ok_or_else(|| format!("managed release {version}: launcher not covered by manifest"))?;
    let exe = contained_from(ctl_root, &format!("releases/{version}/{LAUNCHER_REL}")).map_err(|e| format!("managed release {version}: {e}"))?;
    if !sha_hex(&exe)?.eq_ignore_ascii_case(want) {
        return Err(format!("managed release {version}: launcher hash mismatch (tampered?)"));
    }
    Ok(exe)
}

/// Resolution order: RAVEN_RELEASE_DIR (explicit, operator-trusted, only checked to exist),
/// current.json (verified; a present-but-bad pointer is a hard error), RAVEN_LEGACY_EXE
/// (only when current.json is absent).
pub fn resolve_target(env: &Env) -> Result<PathBuf, String> {
    if let Some(d) = env.get("RAVEN_RELEASE_DIR").filter(|d| !d.is_empty()) {
        let exe = exe_in(Path::new(d));
        if !exe.is_file() {
            return Err(format!("RAVEN_RELEASE_DIR launcher missing: {}", exe.display()));
        }
        return Ok(exe);
    }
    if let Some(root) = ctl_root(env) {
        match contained_from(&root, "current.json") {
            Ok(cp) => match std::fs::read_to_string(cp) {
                Ok(text) => {
                    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("current.json: {e}"))?;
                    let ver = v.get("version").and_then(|x| x.as_str()).ok_or("current.json: no version")?;
                    return verify_managed(&root, ver);
                }
                Err(e) => return Err(format!("current.json: {e}")),
            },
            // Absent pointer (root or file missing) falls through; a link is a hard error.
            Err(_) if matches!(std::fs::symlink_metadata(root.join("current.json")), Err(ref e) if e.kind() == std::io::ErrorKind::NotFound) => {}
            Err(e) => return Err(format!("current.json: {e}")),
        }
    }
    if let Some(l) = env.get("RAVEN_LEGACY_EXE").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(l));
    }
    Err("no active release (set RAVEN_RELEASE_DIR, run `raven-ctl up`, or set RAVEN_LEGACY_EXE)".into())
}

/// Result of consuming `--lane <name>` / `--lane=<name>` from argv.
pub struct LaneArgs {
    pub args: Vec<String>,
    pub lane_dir: Option<PathBuf>,
    pub lane: Option<String>,
}

pub fn lane_dir_for(env: &Env, lane: &str) -> Option<PathBuf> {
    ctl_root(env).map(|r| r.join("lanes").join(lane))
}

pub fn extract_lane(args: &[String], env: &Env) -> Result<LaneArgs, String> {
    let mut out = Vec::new();
    let mut lane = None;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            out.extend_from_slice(&args[i..]);
            break;
        }
        if a == "--lane" {
            lane = Some(args.get(i + 1).ok_or("--lane needs a value")?.clone());
            i += 2;
            continue;
        }
        if let Some(v) = a.strip_prefix("--lane=") {
            lane = Some(v.to_string());
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    if let Some(l) = &lane {
        if l.is_empty()
            || l.len() > 63
            || l.starts_with('-')
            || l.ends_with('-')
            || !l.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        {
            return Err(format!("invalid lane name: {l}"));
        }
    }
    let lane_dir = lane.as_deref().and_then(|l| lane_dir_for(env, l));
    Ok(LaneArgs { args: out, lane_dir, lane })
}

/// Read lane serve.json -> (host, port, token).
///
/// `lane_dir` is `<ctl_root>/lanes/<lane>`; the file is walk-verified (no link/reparse component,
/// canonical containment) from `ctl_root` before it is read. Anything suspicious reads as absent.
pub fn discover_serve(env: &Env, lane: &str, lane_dir: &Path) -> Option<(String, u16, String)> {
    let root = ctl_root(env)?;
    if lane_dir != root.join("lanes").join(lane) {
        return None;
    }
    let f = contained_from(&root, &format!("lanes/{lane}/serve.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f).ok()?).ok()?;
    Some((
        v.get("host")?.as_str()?.to_string(),
        v.get("port")?.as_u64()? as u16,
        v.get("token").and_then(|t| t.as_str()).unwrap_or("").to_string(),
    ))
}

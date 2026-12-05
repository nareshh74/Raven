//! CLI binary for raven-skillpack (seed, build, doctor, route, hook, sync, compact, mark-ref-read, check-tool-gate).

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use raven_skillpack::builder::{build_release, run_doctor};
use raven_skillpack::hook::{handle_hook, HookOptions};
use raven_skillpack::ledger::Ledger;
use raven_skillpack::router::{load_release_manifest, route_turn};
use raven_skillpack::sync::{default_home_dir, run_sync_with_options};
use raven_skillpack::types::{build_manifest_from_dirs, RouteRequest};
use serde_json::json;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

/// Per-lane skillpack dir: `RAVEN_LANE_DIR`, else `RAVEN_HOME`, else `<home>/.raven`.
fn skillpack_dir_for_home(home: &std::path::Path) -> PathBuf {
    for var in ["RAVEN_LANE_DIR", "RAVEN_HOME"] {
        if let Ok(p) = std::env::var(var) {
            if !p.trim().is_empty() {
                return PathBuf::from(p).join("skillpack");
            }
        }
    }
    home.join(".raven").join("skillpack")
}

fn default_release_dir_for_home(home: &std::path::Path) -> PathBuf {
    skillpack_dir_for_home(home)
        .join("releases")
        .join("current")
}

fn default_db_path_for_home(home: &std::path::Path) -> PathBuf {
    skillpack_dir_for_home(home).join("state.sqlite3")
}

#[derive(Parser)]
#[command(name = "raven-skillpack", version, about = "SSOT skill-pack builder, hybrid router, and 5-harness hook adapter")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate/seed SSOT skill-packs.json from universal + coding skill directories.
    Seed {
        #[arg(long)]
        universal_dir: PathBuf,
        #[arg(long)]
        coding_dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Validate hashes/ceilings and write immutable content-addressed release.
    Build {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Verify release integrity, source drift, and target byte-caps/digests.
    Doctor {
        #[arg(long)]
        release: Option<PathBuf>,
        #[arg(long)]
        targets: PathBuf,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
    },
    /// Route a turn from RouteRequest JSON on stdin.
    Route {
        #[arg(long)]
        release: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        live_stage_c: bool,
        #[arg(long)]
        stage_c_endpoint: Option<String>,
        #[arg(long)]
        stage_c_timeout_ms: Option<u64>,
    },
    /// Native 5-harness hook adapter reading event JSON from stdin and printing contract JSON to stdout.
    Hook {
        /// Harness name: claude, codex, copilot, dsh, hermes
        harness: String,
        /// Hook event name (e.g. SessionStart, UserPromptSubmit, PreCompact, PreToolUse, pre_llm_call)
        event: String,
        #[arg(long)]
        release: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long, default_value = "coding")]
        profile: String,
        #[arg(long, default_value_t = false)]
        live_stage_c: bool,
        #[arg(long)]
        stage_c_endpoint: Option<String>,
        #[arg(long)]
        stage_c_timeout_ms: Option<u64>,
        #[arg(long = "extra-dir")]
        extra_dirs: Vec<String>,
    },
    /// Marker-bounded, idempotent, atomic-write sync helper for external harnesses (dry-run by default).
    Sync {
        #[arg(long)]
        release: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long)]
        binary: Option<String>,
        /// Explicit dry-run flag (default behavior unless --apply is set).
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Actually write managed blocks and hook configs atomically.
        #[arg(long, default_value_t = false)]
        apply: bool,
        /// Comma-separated or repeated targets: claude,codex,copilot,dsh,hermes
        #[arg(long, value_delimiter = ',')]
        targets: Vec<String>,
        /// Explicitly trust only Raven-owned Codex command hooks.
        #[arg(long)]
        trust_codex_hooks: bool,
        #[arg(long = "extra-dir")]
        extra_dirs: Vec<String>,
    },
    /// Incrementally index installed skill roots (hooks never crawl the filesystem).
    Reindex {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long)]
        workspace: Option<PathBuf>,
        #[arg(long, default_value = "copilot")]
        runtime: String,
        #[arg(long = "extra-dir")]
        extra_dirs: Vec<String>,
    },
    /// Safely replace a deployed executable, including an in-use Windows binary.
    DeployBin {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        dest: PathBuf,
    },
    /// Increment context_epoch and emit <raven-restored-skills> recovery payload.
    Compact {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long)]
        runtime: String,
        #[arg(long)]
        session_id: String,
    },
    /// Record that a skill reference or manual was read in the current session.
    MarkRefRead {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long)]
        runtime: String,
        #[arg(long)]
        session_id: String,
        #[arg(long)]
        skill_id: String,
        #[arg(long)]
        ref_path: String,
        #[arg(long)]
        pack_digest: Option<String>,
    },
    /// Enforce PreToolUse gate for a gated tool class.
    CheckToolGate {
        #[arg(long)]
        release: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        home: Option<PathBuf>,
        #[arg(long)]
        runtime: String,
        #[arg(long)]
        session_id: String,
        #[arg(long)]
        tool_class: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Seed {
            universal_dir,
            coding_dir,
            out,
        } => {
            let manifest = build_manifest_from_dirs(&universal_dir, &coding_dir)?;
            if let Some(p) = out.parent() {
                if !p.as_os_str().is_empty() {
                    fs::create_dir_all(p)?;
                }
            }
            fs::write(&out, serde_json::to_string_pretty(&manifest)?)?;
            let summary = json!({
                "status": "ok",
                "out": out,
                "skill_count": manifest.skills.len(),
                "tier0_count": manifest.skills.iter().filter(|s| s.tier == 0).count(),
                "tier1_count": manifest.skills.iter().filter(|s| s.tier == 1).count(),
            });
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Commands::Build { manifest, out } => {
            let report = build_release(&manifest, &out)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Doctor {
            release,
            targets,
            db,
            home,
        } => {
            let home_dir = home.unwrap_or_else(default_home_dir);
            let rel_path = release.unwrap_or_else(|| default_release_dir_for_home(&home_dir));
            let db_path = db.unwrap_or_else(|| default_db_path_for_home(&home_dir));
            let report = run_doctor(&rel_path, &targets)?;
            let mut output = serde_json::to_value(&report)?;
            let checks = raven_skillpack::install::installation_health(
                &home_dir,
                &db_path,
                &rel_path,
            )?;
            let ok = report.ok && checks["ok"].as_bool().unwrap_or(false);
            output["installation"] = checks;
            output["ok"] = json!(ok);
            println!("{}", serde_json::to_string_pretty(&output)?);
            if !ok {
                std::process::exit(2);
            }
        }
        Commands::Route {
            release,
            db,
            home,
            live_stage_c,
            stage_c_endpoint,
            stage_c_timeout_ms,
        } => {
            let home_dir = home.unwrap_or_else(default_home_dir);
            let rel_path = release.unwrap_or_else(|| default_release_dir_for_home(&home_dir));
            let db_path = db.unwrap_or_else(|| default_db_path_for_home(&home_dir));
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .context("reading RouteRequest JSON from stdin")?;
            let req: RouteRequest =
                serde_json::from_str(&buf).context("parsing RouteRequest JSON")?;
            let resp = route_turn(
                &rel_path,
                &db_path,
                &req,
                live_stage_c,
                stage_c_endpoint.as_deref(),
                stage_c_timeout_ms,
            )?;
            println!("{}", serde_json::to_string(&resp)?);
        }
        Commands::Hook {
            harness,
            event,
            release,
            db,
            home,
            profile,
            live_stage_c,
            stage_c_endpoint,
            stage_c_timeout_ms,
            extra_dirs,
        } => {
            let home_dir = home.unwrap_or_else(default_home_dir);
            let rel_path = release.unwrap_or_else(|| default_release_dir_for_home(&home_dir));
            let db_path = db.unwrap_or_else(|| default_db_path_for_home(&home_dir));
            let mut buf = String::new();
            if io::stdin().read_to_string(&mut buf).is_err() {
                return Ok(());
            }
            let opts = HookOptions {
                profile,
                live_stage_c,
                stage_c_endpoint,
                stage_c_timeout_ms,
                extra_dirs,
            };
            let out = handle_hook(&harness, &event, &buf, &rel_path, &db_path, &opts)?;
            if !out.is_null() && out != json!({}) {
                println!("{}", serde_json::to_string(&out)?);
            }
        }
        Commands::Sync {
            release,
            db,
            home,
            binary,
            dry_run,
            apply,
            targets,
            trust_codex_hooks,
            extra_dirs,
        } => {
            let home_dir = home.unwrap_or_else(default_home_dir);
            let rel_path = release.unwrap_or_else(|| default_release_dir_for_home(&home_dir));
            let db_path = db.unwrap_or_else(|| default_db_path_for_home(&home_dir));
            let binary = binary.unwrap_or_else(|| {
                home_dir
                    .join(".raven")
                    .join("skillpack")
                    .join("bin")
                    .join(if cfg!(windows) {
                        "raven-skillpack.exe"
                    } else {
                        "raven-skillpack"
                    })
                    .to_string_lossy()
                    .into()
            });
            let do_apply = apply && !dry_run;
            let report = run_sync_with_options(
                &rel_path,
                &home_dir,
                &db_path,
                &binary,
                &targets,
                do_apply,
                trust_codex_hooks,
                &extra_dirs,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Reindex {
            db,
            home,
            workspace,
            runtime,
            extra_dirs,
        } => {
            let home_dir = home.unwrap_or_else(default_home_dir);
            let db_path = db.unwrap_or_else(|| default_db_path_for_home(&home_dir));
            let roots = raven_skillpack::catalog::default_roots(
                &home_dir,
                &workspace.unwrap_or(std::env::current_dir()?),
                &runtime,
                &extra_dirs,
            );
            let report = raven_skillpack::catalog::reindex(&db_path, &roots)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::DeployBin { source, dest } => {
            raven_skillpack::install::deploy_binary(&source, &dest)?;
            println!("{}", json!({"status":"deployed","destination":dest}));
        }
        Commands::Compact {
            db,
            home,
            runtime,
            session_id,
        } => {
            let home_dir = home.unwrap_or_else(default_home_dir);
            let db_path = db.unwrap_or_else(|| default_db_path_for_home(&home_dir));
            let mut ledger = Ledger::open(&db_path)?;
            let out = ledger.compact(&runtime, &session_id)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::MarkRefRead {
            db,
            home,
            runtime,
            session_id,
            skill_id,
            ref_path,
            pack_digest,
        } => {
            let home_dir = home.unwrap_or_else(default_home_dir);
            let db_path = db.unwrap_or_else(|| default_db_path_for_home(&home_dir));
            let mut ledger = Ledger::open(&db_path)?;
            let refs = ledger.mark_ref_read(
                &runtime,
                &session_id,
                &skill_id,
                &ref_path,
                pack_digest.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&json!({ "refs_read": refs }))?);
        }
        Commands::CheckToolGate {
            release,
            db,
            home,
            runtime,
            session_id,
            tool_class,
        } => {
            let home_dir = home.unwrap_or_else(default_home_dir);
            let rel_path = release.unwrap_or_else(|| default_release_dir_for_home(&home_dir));
            let db_path = db.unwrap_or_else(|| default_db_path_for_home(&home_dir));
            let rel = load_release_manifest(&rel_path)?;
            let ledger = Ledger::open(&db_path)?;
            let residency = ledger.list_residency(&runtime, &session_id)?;
            let req_skills: Vec<String> = rel
                .skills
                .iter()
                .filter(|s| {
                    s.gated_tool_classes
                        .iter()
                        .any(|g| g.eq_ignore_ascii_case(&tool_class))
                })
                .map(|s| {
                    residency
                        .iter()
                        .find(|r| {
                            r.pack_digest == rel.pack_digest
                                && r.content_digest == s.sha256
                                && (r.skill_id == s.id
                                    || r.skill_id.ends_with(&format!("/{}", s.id)))
                        })
                        .map(|r| r.skill_id.clone())
                        .unwrap_or_else(|| s.id.clone())
                })
                .collect();
            let res = ledger.check_tool_gate_scoped(
                &runtime,
                &session_id,
                Some(rel.pack_digest.as_str()),
                &tool_class,
                &req_skills,
            )?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            if !res.allowed {
                std::process::exit(3);
            }
        }
    }
    Ok(())
}

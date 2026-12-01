//! CLI binary for raven-skillpack (seed, build, doctor, route, hook, sync, compact, mark-ref-read, check-tool-gate).

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use raven_skillpack::builder::{build_release, run_doctor};
use raven_skillpack::hook::{handle_hook, HookOptions};
use raven_skillpack::ledger::Ledger;
use raven_skillpack::router::{load_release_manifest, route_turn};
use raven_skillpack::sync::{default_home_dir, default_skillpack_dir, run_sync};
use raven_skillpack::types::{build_manifest_from_dirs, RouteRequest};
use serde_json::json;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

fn default_release_dir() -> PathBuf {
    default_skillpack_dir().join("releases").join("current")
}

fn default_db_path() -> PathBuf {
    default_skillpack_dir().join("state.sqlite3")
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
    },
    /// Route a turn from RouteRequest JSON on stdin.
    Route {
        #[arg(long)]
        release: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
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
        #[arg(long, default_value = "raven-skillpack")]
        binary: String,
        /// Explicit dry-run flag (default behavior unless --apply is set).
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Actually write managed blocks and hook configs atomically.
        #[arg(long, default_value_t = false)]
        apply: bool,
        /// Comma-separated or repeated targets: claude,codex,copilot,dsh,hermes
        #[arg(long, value_delimiter = ',')]
        targets: Vec<String>,
    },
    /// Increment context_epoch and emit <raven-restored-skills> recovery payload.
    Compact {
        #[arg(long)]
        db: Option<PathBuf>,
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
        Commands::Doctor { release, targets } => {
            let rel_path = release.unwrap_or_else(default_release_dir);
            let report = run_doctor(&rel_path, &targets)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.ok {
                std::process::exit(2);
            }
        }
        Commands::Route {
            release,
            db,
            live_stage_c,
            stage_c_endpoint,
            stage_c_timeout_ms,
        } => {
            let rel_path = release.unwrap_or_else(default_release_dir);
            let db_path = db.unwrap_or_else(default_db_path);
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
            profile,
            live_stage_c,
            stage_c_endpoint,
            stage_c_timeout_ms,
            extra_dirs,
        } => {
            let rel_path = release.unwrap_or_else(default_release_dir);
            let db_path = db.unwrap_or_else(default_db_path);
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .context("reading hook event JSON from stdin")?;
            let opts = HookOptions {
                profile,
                live_stage_c,
                stage_c_endpoint,
                stage_c_timeout_ms,
                extra_dirs,
            };
            let out = handle_hook(&harness, &event, &buf, &rel_path, &db_path, &opts)?;
            println!("{}", serde_json::to_string(&out)?);
        }
        Commands::Sync {
            release,
            db,
            home,
            binary,
            dry_run,
            apply,
            targets,
        } => {
            let rel_path = release.unwrap_or_else(default_release_dir);
            let db_path = db.unwrap_or_else(default_db_path);
            let home_dir = home.unwrap_or_else(default_home_dir);
            let do_apply = apply && !dry_run;
            let report = run_sync(&rel_path, &home_dir, &db_path, &binary, &targets, do_apply)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Compact {
            db,
            runtime,
            session_id,
        } => {
            let db_path = db.unwrap_or_else(default_db_path);
            let mut ledger = Ledger::open(&db_path)?;
            let out = ledger.compact(&runtime, &session_id)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::MarkRefRead {
            db,
            runtime,
            session_id,
            skill_id,
            ref_path,
            pack_digest,
        } => {
            let db_path = db.unwrap_or_else(default_db_path);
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
            runtime,
            session_id,
            tool_class,
        } => {
            let rel_path = release.unwrap_or_else(default_release_dir);
            let db_path = db.unwrap_or_else(default_db_path);
            let rel = load_release_manifest(&rel_path)?;
            let ledger = Ledger::open(&db_path)?;
            let req_skills: Vec<String> = rel
                .skills
                .iter()
                .filter(|s| {
                    s.gated_tool_classes
                        .iter()
                        .any(|g| g.eq_ignore_ascii_case(&tool_class))
                })
                .map(|s| s.id.clone())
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

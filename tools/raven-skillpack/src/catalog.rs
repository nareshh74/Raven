//! Incremental, root-scoped FTS5 catalog. Hooks only read snapshots built by reindex.

use crate::types::{
    estimate_tokens, extract_headings, extract_opening_body, parse_frontmatter, sha256_bytes,
    ManifestSkill, PackCategory,
};
use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS catalog_roots (
 root_id TEXT PRIMARY KEY, abs_path TEXT NOT NULL, scope_tag TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS skill_catalog (
 rowid INTEGER PRIMARY KEY, root_id TEXT NOT NULL, rel_path TEXT NOT NULL,
 abs_path TEXT NOT NULL, mtime_ns TEXT NOT NULL, size_bytes INTEGER NOT NULL,
 sha256 TEXT NOT NULL, skill_id TEXT NOT NULL, name TEXT NOT NULL,
 description TEXT NOT NULL, triggers TEXT NOT NULL, headings TEXT NOT NULL,
 body_preview TEXT NOT NULL, skill_json TEXT NOT NULL,
 UNIQUE(root_id, rel_path));
CREATE VIRTUAL TABLE IF NOT EXISTS skill_catalog_fts USING fts5(
 skill_id, name, description, triggers, headings, body_preview,
 content='skill_catalog', content_rowid='rowid');
CREATE TRIGGER IF NOT EXISTS catalog_ai AFTER INSERT ON skill_catalog BEGIN
 INSERT INTO skill_catalog_fts(rowid,skill_id,name,description,triggers,headings,body_preview)
 VALUES(new.rowid,new.skill_id,new.name,new.description,new.triggers,new.headings,new.body_preview);
END;
CREATE TRIGGER IF NOT EXISTS catalog_ad AFTER DELETE ON skill_catalog BEGIN
 INSERT INTO skill_catalog_fts(skill_catalog_fts,rowid,skill_id,name,description,triggers,headings,body_preview)
 VALUES('delete',old.rowid,old.skill_id,old.name,old.description,old.triggers,old.headings,old.body_preview);
END;
CREATE TRIGGER IF NOT EXISTS catalog_au AFTER UPDATE ON skill_catalog BEGIN
 INSERT INTO skill_catalog_fts(skill_catalog_fts,rowid,skill_id,name,description,triggers,headings,body_preview)
 VALUES('delete',old.rowid,old.skill_id,old.name,old.description,old.triggers,old.headings,old.body_preview);
 INSERT INTO skill_catalog_fts(rowid,skill_id,name,description,triggers,headings,body_preview)
 VALUES(new.rowid,new.skill_id,new.name,new.description,new.triggers,new.headings,new.body_preview);
END;
CREATE TABLE IF NOT EXISTS skill_telemetry (
 id INTEGER PRIMARY KEY, ts INTEGER NOT NULL DEFAULT (unixepoch()),
 runtime TEXT NOT NULL, session_id TEXT NOT NULL, turn_id TEXT NOT NULL,
 event_name TEXT NOT NULL, skill_id TEXT NOT NULL DEFAULT '', decision TEXT NOT NULL,
 score REAL, latency_ms REAL NOT NULL DEFAULT 0, status TEXT NOT NULL,
 ref_path TEXT NOT NULL DEFAULT '');
";

#[derive(Clone, Debug)]
pub struct CatalogRoot {
    pub path: PathBuf,
    pub label: String,
    pub priority: usize,
    pub scope: String,
}

pub fn default_roots(
    home: &Path,
    workspace: &Path,
    runtime: &str,
    extra: &[String],
) -> Vec<CatalogRoot> {
    let mut roots = Vec::new();
    let mut push = |path: PathBuf, label: String, priority, scope: String| {
        if !roots
            .iter()
            .any(|r: &CatalogRoot| path_key(&r.path) == path_key(&path))
        {
            roots.push(CatalogRoot {
                path,
                label,
                priority,
                scope,
            });
        }
    };
    for (i, path) in extra.iter().enumerate() {
        let path = PathBuf::from(path);
        let path = if path.is_absolute() {
            path
        } else {
            workspace.join(path)
        };
        push(path, format!("explicit-{i}"), 0, path_key(workspace));
    }
    push(
        workspace.join(".raven").join("skills"),
        "workspace-raven".into(),
        1,
        path_key(workspace),
    );
    push(
        home.join(".raven").join("workspace").join("skills"),
        "raven".into(),
        2,
        "global".into(),
    );
    for harness in ["claude", "codex", "copilot", "hermes"] {
        push(
            home.join(format!(".{harness}")).join("skills"),
            harness.into(),
            if harness == runtime { 3 } else { 5 },
            "global".into(),
        );
    }
    push(
        home.join(".agents").join("skills"),
        "agents".into(),
        4,
        "global".into(),
    );
    roots.sort_by(|a, b| (a.priority, &a.label).cmp(&(b.priority, &b.label)));
    roots
}

pub fn path_key(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    let s = s
        .strip_prefix("//?/")
        .unwrap_or(&s)
        .trim_end_matches('/')
        .to_string();
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

pub fn contained(path: &Path, root: &Path) -> bool {
    let p = path_key(path);
    let r = path_key(root);
    p == r || p.starts_with(&(r + "/"))
}

pub struct WriterLock {
    _file: File,
}

impl WriterLock {
    pub fn acquire(db: &Path) -> Result<Self> {
        if let Some(parent) = db.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(db.with_extension("writer.lock"))?;
        file.try_lock()
            .context("another skillpack sync/reindex writer is active")?;
        Ok(Self { _file: file })
    }
}

pub fn open_read_only(db: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(Duration::from_millis(5000))?;
    Ok(conn)
}

fn walk(root: &Path, dir: &Path, seen: &mut HashSet<String>, out: &mut Vec<PathBuf>) -> Result<()> {
    let canonical = fs::canonicalize(dir)?;
    if !contained(&canonical, root) || !seen.insert(path_key(&canonical)) {
        return Ok(());
    }
    let mut children = fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
    children.sort_by_key(|e| e.file_name());
    for entry in children {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.')
            || matches!(
                name.to_lowercase().as_str(),
                "node_modules" | "__pycache__" | "archive" | "archives" | "hub-cache"
            )
        {
            continue;
        }
        let path = entry.path();
        let resolved = fs::canonicalize(&path)?;
        if !contained(&resolved, root) {
            continue;
        }
        if path.is_dir() {
            walk(root, &path, seen, out)?;
        } else if name.eq_ignore_ascii_case("SKILL.md") {
            out.push(path);
        }
    }
    Ok(())
}

#[derive(serde::Serialize, Default)]
pub struct ReindexReport {
    pub indexed: usize,
    pub unchanged: usize,
    pub unavailable_roots: Vec<String>,
}

pub fn reindex(db: &Path, roots: &[CatalogRoot]) -> Result<ReindexReport> {
    let _lock = WriterLock::acquire(db)?;
    reindex_locked(db, roots)
}

pub(crate) fn reindex_locked(db: &Path, roots: &[CatalogRoot]) -> Result<ReindexReport> {
    crate::ledger::Ledger::open(db)?;
    let mut conn = Connection::open(db)?;
    conn.busy_timeout(Duration::from_millis(5000))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    let mut report = ReindexReport::default();
    for root in roots {
        let canonical = match fs::canonicalize(&root.path) {
            Ok(p) if p.is_dir() => p,
            _ => {
                report
                    .unavailable_roots
                    .push(root.path.display().to_string());
                continue;
            }
        };
        let root_id = path_key(&root.path);
        let mut files = Vec::new();
        if walk(&canonical, &root.path, &mut HashSet::new(), &mut files).is_err() {
            report
                .unavailable_roots
                .push(root.path.display().to_string());
            continue;
        }
        let result: Result<(usize, usize)> = (|| {
            let tx = conn.transaction()?;
            tx.execute("INSERT INTO catalog_roots VALUES(?1,?2,?3)
                ON CONFLICT(root_id) DO UPDATE SET abs_path=excluded.abs_path,scope_tag=excluded.scope_tag",
                params![root_id, root.path.to_string_lossy(), root.scope])?;
            let mut retained = HashSet::new();
            let mut indexed = 0;
            let mut unchanged = 0;
            for path in files {
                let relative = path.strip_prefix(&root.path)?.to_string_lossy().to_string();
                retained.insert(relative.clone());
                let meta = fs::metadata(&path)?;
                let mtime = meta
                    .modified()?
                    .duration_since(UNIX_EPOCH)?
                    .as_nanos()
                    .to_string();
                let old: Option<(String, u64)> = tx.query_row(
                    "SELECT mtime_ns,size_bytes FROM skill_catalog WHERE root_id=?1 AND rel_path=?2",
                    params![root_id, relative], |r| Ok((r.get(0)?, r.get(1)?))).optional()?;
                if old == Some((mtime.clone(), meta.len())) {
                    unchanged += 1;
                    continue;
                }
                let raw = fs::read_to_string(&path)?;
                let dir = path.parent().context("skill has no directory")?;
                let id = dir
                    .file_name()
                    .context("skill has no name")?
                    .to_string_lossy()
                    .to_lowercase();
                let (name, description, body, triggers) = parse_frontmatter(&raw);
                let headings = extract_headings(&body);
                let skill = ManifestSkill {
                    id: id.clone(),
                    name: name.unwrap_or_else(|| id.clone()),
                    category: PackCategory::Extra,
                    tier: 1,
                    source_dir: dir.to_string_lossy().into(),
                    skill_md_path: path.to_string_lossy().into(),
                    sha256: sha256_bytes(raw.as_bytes()),
                    bytes: meta.len(),
                    tokens: estimate_tokens(&raw),
                    directive: description.clone(),
                    description,
                    triggers,
                    headings,
                    opening_body: extract_opening_body(&body),
                    workflow_entrypoint: None,
                    references: Vec::new(),
                    gated_tool_classes: Vec::new(),
                };
                tx.execute("INSERT INTO skill_catalog(root_id,rel_path,abs_path,mtime_ns,size_bytes,
                    sha256,skill_id,name,description,triggers,headings,body_preview,skill_json)
                    VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)
                    ON CONFLICT(root_id,rel_path) DO UPDATE SET abs_path=excluded.abs_path,
                    mtime_ns=excluded.mtime_ns,size_bytes=excluded.size_bytes,sha256=excluded.sha256,
                    skill_id=excluded.skill_id,name=excluded.name,description=excluded.description,
                    triggers=excluded.triggers,headings=excluded.headings,body_preview=excluded.body_preview,
                    skill_json=excluded.skill_json",
                    params![root_id,relative,path.to_string_lossy(),mtime,meta.len(),skill.sha256,
                        skill.id,skill.name,skill.description,skill.triggers.join(" "),skill.headings.join(" "),
                        skill.opening_body,serde_json::to_string(&skill)?])?;
                indexed += 1;
            }
            let existing = {
                let mut stmt = tx.prepare("SELECT rel_path FROM skill_catalog WHERE root_id=?1")?;
                let rows = stmt.query_map([&root_id], |r| r.get::<_, String>(0))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            let mut changed = indexed > 0;
            for rel in existing {
                if !retained.contains(&rel) {
                    changed = true;
                    tx.execute(
                        "DELETE FROM skill_catalog WHERE root_id=?1 AND rel_path=?2",
                        params![root_id, rel],
                    )?;
                }
            }
            if changed {
                tx.execute("DELETE FROM turn_route_cache", [])?;
            }
            tx.commit()?;
            Ok((indexed, unchanged))
        })();
        match result {
            Ok((indexed, unchanged)) => {
                report.indexed += indexed;
                report.unchanged += unchanged;
            }
            Err(error) => {
                // A failed scan is not an authoritative empty snapshot.
                report
                    .unavailable_roots
                    .push(format!("{}: {error}", root.path.display()));
            }
        }
    }
    Ok(report)
}

pub fn search(db: &Path, roots: &[CatalogRoot], prompt: &str) -> Result<Vec<ManifestSkill>> {
    search_catalog(db, roots, prompt, false)
}

pub(crate) fn search_read_candidates(
    db: &Path,
    roots: &[CatalogRoot],
    prompt: &str,
) -> Result<Vec<ManifestSkill>> {
    search_catalog(db, roots, prompt, true)
}

fn search_catalog(
    db: &Path,
    roots: &[CatalogRoot],
    prompt: &str,
    include_copies: bool,
) -> Result<Vec<ManifestSkill>> {
    let conn = open_read_only(db)?;
    let mut tokens = prompt
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .filter(|s| !s.is_empty())
        .take(64)
        .map(|s| format!("\"{}\"", s.replace('"', "\"\"")))
        .collect::<Vec<_>>();
    tokens.sort();
    tokens.dedup();
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let matching = {
        let mut stmt =
            conn.prepare("SELECT rowid FROM skill_catalog_fts WHERE skill_catalog_fts MATCH ?1")?;
        let rows = stmt.query_map([tokens.join(" OR ")], |r| r.get::<_, i64>(0))?;
        rows.collect::<rusqlite::Result<HashSet<_>>>()?
    };
    let mut rows = Vec::new();
    for root in roots {
        let mut stmt = conn.prepare(
            "SELECT rowid,skill_json FROM skill_catalog WHERE root_id=?1 ORDER BY rel_path",
        )?;
        for row in stmt.query_map([path_key(&root.path)], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
        })? {
            let (rowid, json) = row?;
            let skill: ManifestSkill = serde_json::from_str(&json)?;
            rows.push((root, rowid, skill));
        }
    }
    rows.sort_by(|a, b| {
        (a.0.priority, &a.0.label, &a.2.skill_md_path).cmp(&(
            b.0.priority,
            &b.0.label,
            &b.2.skill_md_path,
        ))
    });
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    let mut variants: HashMap<String, usize> = HashMap::new();
    for (root, rowid, skill) in rows {
        let (Ok(path), Ok(approved)) = (
            fs::canonicalize(&skill.skill_md_path),
            fs::canonicalize(&root.path),
        ) else {
            continue;
        };
        if !contained(&path, &approved) {
            continue;
        }
        if seen.insert((skill.id.clone(), skill.sha256.clone())) {
            *variants.entry(skill.id.clone()).or_default() += 1;
            unique.push((root, rowid, skill));
        } else if include_copies {
            // Exact-byte copies have identical indexed text, so the winner also matches.
            unique.push((root, rowid, skill));
        }
    }
    let mut out = Vec::new();
    for (root, rowid, mut skill) in unique {
        if !matching.contains(&rowid) {
            continue;
        }
        if variants[&skill.id] > 1 {
            let suffix = sha256_bytes(path_key(Path::new(&skill.skill_md_path)).as_bytes());
            skill.id = format!("{}-{suffix}/{}", root.label, skill.id);
        }
        out.push(skill);
    }
    Ok(out)
}

pub fn fts_self_test() -> Result<()> {
    let conn = Connection::open_in_memory()?;
    conn.execute_batch(
        "CREATE VIRTUAL TABLE probe USING fts5(body);
        INSERT INTO probe VALUES('skillpack');",
    )?;
    let count: i64 = conn.query_row(
        "SELECT count(*) FROM probe WHERE probe MATCH 'skillpack'",
        [],
        |r| r.get(0),
    )?;
    if count != 1 {
        bail!("FTS5 self-test failed");
    }
    Ok(())
}

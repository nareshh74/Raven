//! SQLite residency ledger, compaction context_epoch recovery, ref tracking, and PreToolUse gate.

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidencyRow {
    pub runtime: String,
    pub session_id: String,
    pub pack_digest: String,
    pub skill_id: String,
    pub content_digest: String,
    pub state: String,
    pub context_epoch: i64,
    pub turn_id: String,
    pub refs_read: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactOutput {
    pub runtime: String,
    pub session_id: String,
    pub context_epoch: i64,
    pub restored_skills: Vec<String>,
    pub unread_refs: Vec<String>,
    pub recovery_payload: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolGateResult {
    pub allowed: bool,
    pub tool_class: String,
    pub required_skills: Vec<String>,
    pub missing_skills: Vec<String>,
    pub missing_refs: Vec<String>,
    pub reason: String,
}

pub struct Ledger {
    conn: Connection,
}

impl Ledger {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating db dir {}", parent.display()))?;
            }
        }
        let conn = Connection::open(path)
            .with_context(|| format!("opening sqlite db {}", path.display()))?;
        conn.busy_timeout(Duration::from_millis(5000))?;
        if conn.pragma_query_value(None, "user_version", |r| r.get::<_, i64>(0))? == 1 {
            Self::migrate_telemetry_ref(&conn)?;
            return Ok(Self { conn });
        }
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS skill_residency (
                runtime TEXT NOT NULL,
                session_id TEXT NOT NULL,
                pack_digest TEXT NOT NULL,
                skill_id TEXT NOT NULL,
                content_digest TEXT NOT NULL,
                state TEXT NOT NULL,
                context_epoch INTEGER NOT NULL,
                turn_id TEXT NOT NULL,
                refs_read TEXT NOT NULL DEFAULT '[]',
                updated_at INTEGER NOT NULL DEFAULT (strftime('%s','now')),
                PRIMARY KEY (runtime, session_id, pack_digest, skill_id)
            );
            CREATE TABLE IF NOT EXISTS session_state (
                runtime TEXT NOT NULL,
                session_id TEXT NOT NULL,
                context_epoch INTEGER NOT NULL DEFAULT 0,
                last_turn_id TEXT NOT NULL DEFAULT '',
                pending_restore_payload TEXT NOT NULL DEFAULT '',
                pending_restore_epoch INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (runtime, session_id)
            );
            CREATE TABLE IF NOT EXISTS turn_route_cache (
                runtime TEXT NOT NULL,
                session_id TEXT NOT NULL,
                pack_digest TEXT NOT NULL DEFAULT '',
                turn_id TEXT NOT NULL,
                context_epoch INTEGER NOT NULL,
                response_json TEXT NOT NULL,
                PRIMARY KEY (runtime, session_id, pack_digest, turn_id, context_epoch)
            );
            CREATE TABLE IF NOT EXISTS skill_required_refs (
                runtime TEXT NOT NULL,
                session_id TEXT NOT NULL,
                skill_id TEXT NOT NULL,
                ref_path TEXT NOT NULL,
                ref_sha256 TEXT NOT NULL,
                PRIMARY KEY (runtime, session_id, skill_id, ref_path)
            );",
        )?;
        let _ = conn.execute(
            "ALTER TABLE session_state ADD COLUMN pending_restore_payload TEXT NOT NULL DEFAULT ''",
            [],
        );
        let _ = conn.execute(
            "ALTER TABLE session_state ADD COLUMN pending_restore_epoch INTEGER NOT NULL DEFAULT 0",
            [],
        );
        let has_pack_digest: bool = {
            let mut stmt = conn.prepare("PRAGMA table_info(turn_route_cache)")?;
            let cols: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|x| x.ok())
                .collect();
            cols.iter().any(|c| c == "pack_digest")
        };
        if !has_pack_digest {
            conn.execute_batch(
                "DROP TABLE turn_route_cache;
                 CREATE TABLE turn_route_cache (
                    runtime TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    pack_digest TEXT NOT NULL DEFAULT '',
                    turn_id TEXT NOT NULL,
                    context_epoch INTEGER NOT NULL,
                    response_json TEXT NOT NULL,
                    PRIMARY KEY (runtime, session_id, pack_digest, turn_id, context_epoch)
                 );",
            )?;
        }
        conn.execute_batch(crate::catalog::SCHEMA)?;
        Self::migrate_telemetry_ref(&conn)?;
        conn.pragma_update(None, "user_version", 1)?;
        Ok(Self { conn })
    }

    fn migrate_telemetry_ref(conn: &Connection) -> Result<()> {
        let columns = {
            let mut stmt = conn.prepare("PRAGMA table_info(skill_telemetry)")?;
            let cols = stmt.query_map([], |row| row.get::<_, String>(1))?;
            cols.collect::<rusqlite::Result<Vec<_>>>()?
        };
        for column in ["ref_path", "call_id"] {
            if !columns.iter().any(|existing| existing == column) {
                conn.execute(
                    &format!("ALTER TABLE skill_telemetry ADD COLUMN {column} TEXT NOT NULL DEFAULT ''"),
                    [],
                )?;
            }
        }
        conn.execute(
            "CREATE INDEX IF NOT EXISTS skill_telemetry_verified_read_call_identity
             ON skill_telemetry(runtime,session_id,turn_id,skill_id,decision,status,ref_path,call_id)
             WHERE event_name='verified_read'",
            [],
        )?;
        Ok(())
    }

    pub fn open_hook(path: &Path) -> Result<Self> {
        let conn = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        conn.busy_timeout(Duration::from_millis(50))?;
        if conn.pragma_query_value(None, "user_version", |r| r.get::<_, i64>(0))? != 1 {
            anyhow::bail!("skillpack database needs an explicit sync/reindex migration");
        }
        Ok(Self { conn })
    }

    pub fn telemetry(
        &self,
        runtime: &str,
        session: &str,
        turn: &str,
        event: &str,
        skill: &str,
        decision: &str,
        score: Option<f64>,
        latency: f64,
        status: &str,
    ) -> Result<()> {
        self.telemetry_with_ref(
            runtime, session, turn, event, skill, decision, score, latency, status, "", "",
        )
    }

    pub fn telemetry_with_ref(
        &self,
        runtime: &str,
        session: &str,
        turn: &str,
        event: &str,
        skill: &str,
        decision: &str,
        score: Option<f64>,
        latency: f64,
        status: &str,
        ref_path: &str,
        call_id: &str,
    ) -> Result<()> {
        // shortcut: without a host ID, same-turn reads of the same skill and path coalesce.
        self.conn.execute(
            "INSERT INTO skill_telemetry
            (runtime,session_id,turn_id,event_name,skill_id,decision,score,latency_ms,status,ref_path,call_id)
            SELECT ?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11
            WHERE ?4 != 'verified_read' OR NOT EXISTS (
                SELECT 1 FROM skill_telemetry
                WHERE runtime=?1 AND session_id=?2 AND turn_id=?3
                  AND event_name='verified_read' AND skill_id=?5 AND decision=?6 AND status=?9 AND ref_path=?10 AND call_id=?11
            )",
            params![runtime, session, turn, event, skill, decision, score, latency, status, ref_path, call_id],
        )?;
        Ok(())
    }

    pub fn current_epoch(&self, runtime: &str, session_id: &str) -> Result<i64> {
        let ep: Option<i64> = self
            .conn
            .query_row(
                "SELECT context_epoch FROM session_state WHERE runtime=?1 AND session_id=?2",
                params![runtime, session_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(ep.unwrap_or(0))
    }

    pub fn inherit_session(&mut self, runtime: &str, old: &str, new: &str) -> Result<()> {
        if old.is_empty() || old == new {
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        tx.execute("INSERT OR IGNORE INTO session_state
            (runtime,session_id,context_epoch,last_turn_id,pending_restore_payload,pending_restore_epoch)
            SELECT runtime,?3,context_epoch,last_turn_id,pending_restore_payload,pending_restore_epoch
            FROM session_state WHERE runtime=?1 AND session_id=?2", params![runtime,old,new])?;
        tx.execute("INSERT OR IGNORE INTO skill_residency
            (runtime,session_id,pack_digest,skill_id,content_digest,state,context_epoch,turn_id,refs_read,updated_at)
            SELECT runtime,?3,pack_digest,skill_id,content_digest,state,context_epoch,turn_id,refs_read,updated_at
            FROM skill_residency WHERE runtime=?1 AND session_id=?2", params![runtime,old,new])?;
        tx.execute(
            "INSERT OR IGNORE INTO skill_required_refs
            SELECT runtime,?3,skill_id,ref_path,ref_sha256
            FROM skill_required_refs WHERE runtime=?1 AND session_id=?2",
            params![runtime, old, new],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_cached_turn(
        &self,
        runtime: &str,
        session_id: &str,
        pack_digest: &str,
        turn_id: &str,
        context_epoch: i64,
    ) -> Result<Option<String>> {
        if turn_id.trim().is_empty() {
            return Ok(None);
        }
        let cached: Option<String> = self
            .conn
            .query_row(
                "SELECT response_json FROM turn_route_cache
                 WHERE runtime=?1 AND session_id=?2 AND pack_digest=?3 AND turn_id=?4 AND context_epoch=?5",
                params![runtime, session_id, pack_digest, turn_id, context_epoch],
                |r| r.get(0),
            )
            .optional()?;
        Ok(cached)
    }

    pub fn active_resident_skills(
        &self,
        runtime: &str,
        session_id: &str,
        pack_digest: &str,
        context_epoch: i64,
    ) -> Result<HashSet<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT skill_id FROM skill_residency
             WHERE runtime=?1 AND session_id=?2 AND pack_digest=?3
               AND state='active' AND context_epoch=?4",
        )?;
        let rows = stmt.query_map(
            params![runtime, session_id, pack_digest, context_epoch],
            |r| r.get::<_, String>(0),
        )?;
        let mut out = HashSet::new();
        for row in rows {
            out.insert(row?);
        }
        Ok(out)
    }

    pub fn active_skill_boosts(
        &self,
        runtime: &str,
        session_id: &str,
        pack_digest: &str,
        context_epoch: i64,
    ) -> Result<HashMap<String, f64>> {
        let mut stmt = self.conn.prepare(
            "SELECT skill_id, state FROM skill_residency
             WHERE runtime=?1 AND session_id=?2 AND pack_digest=?3
               AND context_epoch=?4
               AND state IN ('active', 'restored')",
        )?;
        let rows = stmt.query_map(params![runtime, session_id, pack_digest, context_epoch], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut out = HashMap::new();
        for row in rows {
            let (id, state) = row?;
            out.insert(id, if state == "active" { 2.5 } else { 1.5 });
        }
        Ok(out)
    }

    pub fn record_turn(
        &mut self,
        runtime: &str,
        session_id: &str,
        pack_digest: &str,
        turn_id: &str,
        context_epoch: i64,
        selected: &[(String, String, String)],
        required_refs: &[(String, String, String)],
        response_json: &str,
        cache_turn: bool,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO session_state (runtime, session_id, context_epoch, last_turn_id)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(runtime, session_id) DO UPDATE SET
               context_epoch = MAX(session_state.context_epoch, excluded.context_epoch),
               last_turn_id = excluded.last_turn_id",
            params![runtime, session_id, context_epoch, turn_id],
        )?;

        for (skill_id, content_digest, state) in selected {
            tx.execute(
                "INSERT INTO skill_residency
                 (runtime, session_id, pack_digest, skill_id, content_digest, state, context_epoch, turn_id, refs_read)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, '[]')
                 ON CONFLICT(runtime, session_id, pack_digest, skill_id) DO UPDATE SET
                   content_digest = excluded.content_digest,
                   state = excluded.state,
                   context_epoch = excluded.context_epoch,
                   turn_id = excluded.turn_id,
                   updated_at = strftime('%s','now')",
                params![
                    runtime,
                    session_id,
                    pack_digest,
                    skill_id,
                    content_digest,
                    state,
                    context_epoch,
                    turn_id
                ],
            )?;
        }

        for (skill_id, ref_path, ref_sha) in required_refs {
            tx.execute(
                "INSERT OR REPLACE INTO skill_required_refs
                 (runtime, session_id, skill_id, ref_path, ref_sha256)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![runtime, session_id, skill_id, ref_path, ref_sha],
            )?;
        }

        if cache_turn && !turn_id.trim().is_empty() {
            tx.execute(
                "INSERT OR REPLACE INTO turn_route_cache
                 (runtime, session_id, pack_digest, turn_id, context_epoch, response_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![runtime, session_id, pack_digest, turn_id, context_epoch, response_json],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    pub fn record_verified_manifest_manual(
        &mut self,
        runtime: &str,
        session_id: &str,
        pack_digest: &str,
        skill_id: &str,
        skill: &crate::types::ManifestSkill,
        turn_id: &str,
    ) -> Result<()> {
        let epoch = self.current_epoch(runtime, session_id)?;
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO skill_residency
             (runtime, session_id, pack_digest, skill_id, content_digest, state, context_epoch, turn_id, refs_read)
             VALUES (?1, ?2, ?3, ?4, ?5, 'active', ?6, ?7, '[\"SKILL.md\"]')
             ON CONFLICT(runtime, session_id, pack_digest, skill_id) DO UPDATE SET
               refs_read = CASE WHEN content_digest != excluded.content_digest OR context_epoch != excluded.context_epoch
                                THEN excluded.refs_read
                                WHEN EXISTS (SELECT 1 FROM json_each(refs_read) WHERE value = 'SKILL.md')
                                THEN refs_read
                                ELSE json_insert(refs_read, '$[#]', 'SKILL.md') END,
               content_digest = excluded.content_digest,
               state = excluded.state,
               context_epoch = excluded.context_epoch,
               turn_id = excluded.turn_id,
               updated_at = unixepoch()",
            params![runtime, session_id, pack_digest, skill_id, skill.sha256, epoch, turn_id],
        )?;
        for reference in &skill.references {
            tx.execute(
                "INSERT OR REPLACE INTO skill_required_refs
                 (runtime, session_id, skill_id, ref_path, ref_sha256) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![runtime, session_id, skill_id, reference.rel_path, reference.sha256],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn mark_ref_read(
        &mut self,
        runtime: &str,
        session_id: &str,
        skill_id: &str,
        ref_path: &str,
        pack_digest: Option<&str>,
    ) -> Result<Vec<String>> {
        let tx = self.conn.transaction()?;
        let row: Option<(String, String)> = if let Some(pd) = pack_digest {
            tx.query_row(
                "SELECT pack_digest, refs_read FROM skill_residency
                 WHERE runtime=?1 AND session_id=?2 AND pack_digest=?3 AND skill_id=?4",
                params![runtime, session_id, pd, skill_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
        } else {
            tx.query_row(
                "SELECT pack_digest, refs_read FROM skill_residency
                 WHERE runtime=?1 AND session_id=?2 AND skill_id=?3
                 ORDER BY updated_at DESC LIMIT 1",
                params![runtime, session_id, skill_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
        };

        let (resolved_pd, mut refs): (String, Vec<String>) = match row {
            Some((pd, json_str)) => {
                let list: Vec<String> = serde_json::from_str(&json_str).unwrap_or_default();
                (pd, list)
            }
            None => {
                let pd = pack_digest.unwrap_or("manual").to_string();
                let cur_epoch: i64 = tx
                    .query_row(
                        "SELECT context_epoch FROM session_state WHERE runtime=?1 AND session_id=?2",
                        params![runtime, session_id],
                        |r| r.get(0),
                    )
                    .optional()?
                    .unwrap_or(0);
                tx.execute(
                    "INSERT INTO skill_residency
                     (runtime, session_id, pack_digest, skill_id, content_digest, state, context_epoch, turn_id, refs_read)
                     VALUES (?1, ?2, ?3, ?4, 'manual', 'active', ?5, 'manual', '[]')",
                    params![runtime, session_id, pd, skill_id, cur_epoch],
                )?;
                (pd, Vec::new())
            }
        };

        if !refs.iter().any(|x| x == ref_path) {
            refs.push(ref_path.to_string());
        }
        let encoded = serde_json::to_string(&refs)?;
        tx.execute(
            "UPDATE skill_residency SET refs_read=?1, updated_at=strftime('%s','now')
             WHERE runtime=?2 AND session_id=?3 AND pack_digest=?4 AND skill_id=?5",
            params![encoded, runtime, session_id, resolved_pd, skill_id],
        )?;
        tx.commit()?;
        Ok(refs)
    }

    pub fn compact(&mut self, runtime: &str, session_id: &str) -> Result<CompactOutput> {
        self.compact_for_pack(runtime, session_id, None, false)
    }

    pub fn compact_checkpoint(
        &mut self,
        runtime: &str,
        session_id: &str,
        pack_digest: Option<&str>,
    ) -> Result<CompactOutput> {
        self.compact_for_pack(runtime, session_id, pack_digest, true)
    }

    pub fn drain_pending_restore(
        &mut self,
        runtime: &str,
        session_id: &str,
    ) -> Result<Option<(i64, String)>> {
        let tx = self.conn.transaction()?;
        let row: Option<(i64, String)> = tx
            .query_row(
                "SELECT pending_restore_epoch, pending_restore_payload
                 FROM session_state WHERE runtime=?1 AND session_id=?2",
                params![runtime, session_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        if let Some((ep, payload)) = row {
            if !payload.trim().is_empty() {
                tx.execute(
                    "UPDATE session_state
                     SET pending_restore_payload = '', pending_restore_epoch = 0
                     WHERE runtime=?1 AND session_id=?2",
                    params![runtime, session_id],
                )?;
                tx.commit()?;
                return Ok(Some((ep, payload)));
            }
        }
        tx.commit()?;
        Ok(None)
    }

    pub fn compact_for_pack(
        &mut self,
        runtime: &str,
        session_id: &str,
        pack_digest: Option<&str>,
        store_pending: bool,
    ) -> Result<CompactOutput> {
        let tx = self.conn.transaction()?;
        let cur: i64 = tx
            .query_row(
                "SELECT context_epoch FROM session_state WHERE runtime=?1 AND session_id=?2",
                params![runtime, session_id],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        let next_epoch = cur + 1;

        if let Some(pd) = pack_digest {
            tx.execute(
                "UPDATE skill_residency SET state='restored', context_epoch=?1
                 WHERE runtime=?2 AND session_id=?3 AND pack_digest=?4
                   AND state IN ('active', 'restored')",
                params![next_epoch, runtime, session_id, pd],
            )?;
        } else {
            tx.execute(
                "UPDATE skill_residency SET state='restored', context_epoch=?1
                 WHERE runtime=?2 AND session_id=?3 AND state IN ('active', 'restored')",
                params![next_epoch, runtime, session_id],
            )?;
        }

        let mut rows_vec: Vec<(String, String, Vec<String>)> = Vec::new();
        {
            if let Some(pd) = pack_digest {
                let mut stmt = tx.prepare(
                    "SELECT skill_id, content_digest, refs_read FROM skill_residency
                     WHERE runtime=?1 AND session_id=?2 AND pack_digest=?3
                       AND state='restored' AND context_epoch=?4
                     ORDER BY skill_id",
                )?;
                let mapped = stmt.query_map(params![runtime, session_id, pd, next_epoch], |r| {
                    let sid: String = r.get(0)?;
                    let dig: String = r.get(1)?;
                    let refs_json: String = r.get(2)?;
                    let refs: Vec<String> = serde_json::from_str(&refs_json).unwrap_or_default();
                    Ok((sid, dig, refs))
                })?;
                for item in mapped {
                    rows_vec.push(item?);
                }
            } else {
                let mut stmt = tx.prepare(
                    "SELECT skill_id, content_digest, refs_read FROM skill_residency
                     WHERE runtime=?1 AND session_id=?2
                       AND state='restored' AND context_epoch=?3
                     ORDER BY skill_id",
                )?;
                let mapped = stmt.query_map(params![runtime, session_id, next_epoch], |r| {
                    let sid: String = r.get(0)?;
                    let dig: String = r.get(1)?;
                    let refs_json: String = r.get(2)?;
                    let refs: Vec<String> = serde_json::from_str(&refs_json).unwrap_or_default();
                    Ok((sid, dig, refs))
                })?;
                for item in mapped {
                    rows_vec.push(item?);
                }
            }
        }

        let mut unread_refs = Vec::new();
        let mut restored_skills = Vec::new();
        let mut payload = format!(
            "<raven-restored-skills runtime=\"{}\" session_id=\"{}\" context_epoch=\"{}\">\n",
            xml_escape(runtime),
            xml_escape(session_id),
            next_epoch
        );

        for (sid, dig, read_list) in &rows_vec {
            restored_skills.push(sid.clone());
            let read_set: HashSet<&str> = read_list.iter().map(|s| s.as_str()).collect();
            let mut req_stmt = tx.prepare(
                "SELECT ref_path, ref_sha256 FROM skill_required_refs
                 WHERE runtime=?1 AND session_id=?2 AND skill_id=?3 ORDER BY ref_path",
            )?;
            let req_rows = req_stmt.query_map(params![runtime, session_id, sid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            let mut skill_unread = Vec::new();
            for r in req_rows {
                let (rp, sha) = r?;
                if !read_set.contains(rp.as_str()) {
                    unread_refs.push(format!("{}:{}", sid, rp));
                    skill_unread.push((rp, sha));
                }
            }
            payload.push_str(&format!(
                "  <skill id=\"{}\" digest=\"{}\" state=\"restored\">\n",
                xml_escape(sid),
                xml_escape(&dig[..dig.len().min(12)])
            ));
            for (rp, sha) in skill_unread {
                payload.push_str(&format!(
                    "    <unread-ref path=\"{}\" sha256=\"{}\" />\n",
                    xml_escape(&rp),
                    xml_escape(&sha[..sha.len().min(12)])
                ));
            }
            payload.push_str("  </skill>\n");
        }
        payload.push_str("</raven-restored-skills>");

        let pending_payload = if store_pending && !restored_skills.is_empty() {
            payload.as_str()
        } else {
            ""
        };
        let pending_epoch = if store_pending && !restored_skills.is_empty() {
            next_epoch
        } else {
            0
        };

        tx.execute(
            "INSERT INTO session_state (runtime, session_id, context_epoch, last_turn_id, pending_restore_payload, pending_restore_epoch)
             VALUES (?1, ?2, ?3, '', ?4, ?5)
             ON CONFLICT(runtime, session_id) DO UPDATE SET
               context_epoch = ?3,
               pending_restore_payload = ?4,
               pending_restore_epoch = ?5",
            params![runtime, session_id, next_epoch, pending_payload, pending_epoch],
        )?;

        tx.commit()?;

        Ok(CompactOutput {
            runtime: runtime.to_string(),
            session_id: session_id.to_string(),
            context_epoch: next_epoch,
            restored_skills,
            unread_refs,
            recovery_payload: payload,
        })
    }

    pub fn check_tool_gate(
        &self,
        runtime: &str,
        session_id: &str,
        tool_class: &str,
        required_skills: &[String],
    ) -> Result<ToolGateResult> {
        self.check_tool_gate_scoped(runtime, session_id, None, tool_class, required_skills)
    }

    pub fn check_tool_gate_scoped(
        &self,
        runtime: &str,
        session_id: &str,
        pack_digest: Option<&str>,
        tool_class: &str,
        required_skills: &[String],
    ) -> Result<ToolGateResult> {
        if required_skills.is_empty() {
            return Ok(ToolGateResult {
                allowed: true,
                tool_class: tool_class.to_string(),
                required_skills: Vec::new(),
                missing_skills: Vec::new(),
                missing_refs: Vec::new(),
                reason: "no skill gate applies to tool class".to_string(),
            });
        }

        let current_epoch = self.current_epoch(runtime, session_id)?;
        let mut missing_skills = Vec::new();
        let mut missing_refs = Vec::new();

        for sid in required_skills {
            let row: Option<(String, String, i64)> = if let Some(pd) = pack_digest {
                self.conn
                    .query_row(
                        "SELECT state, refs_read, context_epoch FROM skill_residency
                         WHERE runtime=?1 AND session_id=?2 AND pack_digest=?3 AND skill_id=?4",
                        params![runtime, session_id, pd, sid],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )
                    .optional()?
            } else {
                self.conn
                    .query_row(
                        "SELECT state, refs_read, context_epoch FROM skill_residency
                         WHERE runtime=?1 AND session_id=?2 AND skill_id=?3
                         ORDER BY updated_at DESC LIMIT 1",
                        params![runtime, session_id, sid],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )
                    .optional()?
            };

            match row {
                None => missing_skills.push(sid.clone()),
                Some((state, refs_json, row_epoch)) => {
                    let valid_state = (state == "active" || state == "restored")
                        && (row_epoch == current_epoch || state == "restored");
                    if !valid_state {
                        missing_skills.push(sid.clone());
                        continue;
                    }
                    let read_list: Vec<String> =
                        serde_json::from_str(&refs_json).unwrap_or_default();
                    let read_set: HashSet<&str> = read_list.iter().map(|s| s.as_str()).collect();
                    let mut stmt = self.conn.prepare(
                        "SELECT ref_path FROM skill_required_refs
                         WHERE runtime=?1 AND session_id=?2 AND skill_id=?3 ORDER BY ref_path",
                    )?;
                    let reqs = stmt.query_map(params![runtime, session_id, sid], |r| {
                        r.get::<_, String>(0)
                    })?;
                    for rp in reqs {
                        let rp = rp?;
                        if !read_set.contains(rp.as_str()) {
                            missing_refs.push(format!("{}:{}", sid, rp));
                        }
                    }
                }
            }
        }

        let allowed = missing_skills.is_empty() && missing_refs.is_empty();
        let reason = if allowed {
            "all gated skills active and mandatory refs read".to_string()
        } else if !missing_skills.is_empty() {
            format!("missing active gated skills: {}", missing_skills.join(", "))
        } else {
            format!("unread mandatory refs: {}", missing_refs.join(", "))
        };

        Ok(ToolGateResult {
            allowed,
            tool_class: tool_class.to_string(),
            required_skills: required_skills.to_vec(),
            missing_skills,
            missing_refs,
            reason,
        })
    }

    pub fn list_residency(&self, runtime: &str, session_id: &str) -> Result<Vec<ResidencyRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT runtime, session_id, pack_digest, skill_id, content_digest, state, context_epoch, turn_id, refs_read
             FROM skill_residency WHERE runtime=?1 AND session_id=?2 ORDER BY skill_id",
        )?;
        let rows = stmt.query_map(params![runtime, session_id], |r| {
            let refs_json: String = r.get(8)?;
            Ok(ResidencyRow {
                runtime: r.get(0)?,
                session_id: r.get(1)?,
                pack_digest: r.get(2)?,
                skill_id: r.get(3)?,
                content_digest: r.get(4)?,
                state: r.get(5)?,
                context_epoch: r.get(6)?,
                turn_id: r.get(7)?,
                refs_read: serde_json::from_str(&refs_json).unwrap_or_default(),
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }
}

pub fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

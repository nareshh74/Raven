//! Content-addressed release builder and drift/cap doctor checks.

use crate::bm25f::Bm25fIndex;
use crate::ledger::xml_escape;
use crate::types::{
    estimate_tokens, sha256_bytes, sha256_file, DoctorTarget, ManifestSkill, PackCategory,
    ReleaseManifest, SkillPackManifest, CODING_STARTUP_CEILING, UNIVERSAL_STARTUP_CEILING,
};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildReport {
    pub pack_digest: String,
    pub release_dir: String,
    pub skill_count: usize,
    pub tier0_count: usize,
    pub tier1_count: usize,
    pub universal_startup_tokens: usize,
    pub coding_startup_tokens: usize,
    pub universal_startup_ceiling: usize,
    pub coding_startup_ceiling: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorTargetStatus {
    pub name: String,
    pub path: String,
    pub exists: bool,
    pub bytes: u64,
    pub max_bytes: Option<u64>,
    pub within_byte_cap: bool,
    pub digest_matches: bool,
    pub drifted: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub release_pack_digest: String,
    pub manifest_integrity_ok: bool,
    pub source_drift_skills: Vec<String>,
    pub targets: Vec<DoctorTargetStatus>,
}

pub fn resolve_release_dir(path: &Path) -> Result<PathBuf> {
    let pointer = path.join("release_pointer.json");
    if !pointer.exists() {
        return Ok(path.to_path_buf());
    }
    let digest: String = serde_json::from_str(&fs::read_to_string(pointer)?)?;
    if digest.len() != 16 || !digest.bytes().all(|c| c.is_ascii_hexdigit()) {
        bail!("invalid current release pointer");
    }
    let target = path
        .parent()
        .context("current pointer needs a parent")?
        .join(&digest);
    let rel: ReleaseManifest =
        serde_json::from_str(&fs::read_to_string(target.join("release_manifest.json"))?)?;
    if rel.pack_digest != digest {
        bail!("current pointer digest mismatch");
    }
    Ok(target)
}

pub fn update_current_pointer(release_dir: &Path) -> Result<PathBuf> {
    let resolved = resolve_release_dir(release_dir)?;
    let manifest = crate::router::load_release_manifest(&resolved)?;
    let parent = resolved.parent().context("release has no parent")?;
    if resolved.file_name().and_then(|s| s.to_str()) != Some(&manifest.pack_digest) {
        bail!("stable current pointer requires a content-addressed release directory");
    }
    let current = parent.join("current");
    if current.exists() {
        let metadata = fs::symlink_metadata(&current)?;
        #[cfg(windows)]
        let linked = {
            use std::os::windows::fs::MetadataExt;
            metadata.file_attributes() & 0x400 != 0
        };
        #[cfg(not(windows))]
        let linked = metadata.file_type().is_symlink();
        if linked {
            if fs::canonicalize(&current)? == fs::canonicalize(&resolved)? {
                return Ok(current);
            }
            bail!("existing current symlink/junction must be migrated explicitly");
        }
    }
    fs::create_dir_all(&current)?;
    crate::sync::atomic_write_string(
        &current.join("release_pointer.json"),
        &serde_json::to_string(&manifest.pack_digest)?,
    )?;
    Ok(current)
}

pub fn render_startup_block(skills: &[ManifestSkill], include_coding: bool) -> Result<String> {
    let mut tier0: Vec<&ManifestSkill> = skills
        .iter()
        .filter(|s| {
            s.tier == 0
                && (s.category == PackCategory::Universal
                    || (include_coding && s.category == PackCategory::Coding))
        })
        .collect();
    tier0.sort_by(|a, b| a.id.cmp(&b.id));

    let mut tier1: Vec<&ManifestSkill> = skills
        .iter()
        .filter(|s| {
            s.tier == 1
                && (s.category == PackCategory::Universal
                    || (include_coding && s.category == PackCategory::Coding))
        })
        .collect();
    tier1.sort_by(|a, b| a.id.cmp(&b.id));

    let profile = if include_coding { "coding" } else { "universal" };
    let mut out = format!(
        "<!-- raven-skillpack profile={} tier0={} tier1={} -->\n<raven-startup-skills profile=\"{}\">\n",
        profile,
        tier0.len(),
        tier1.len(),
        profile
    );

    out.push_str("<tier0-verbatim>\n");
    for s in &tier0 {
        let raw = fs::read_to_string(&s.skill_md_path)
            .with_context(|| format!("reading Tier 0 skill {}", s.skill_md_path))?;
        out.push_str(&format!(
            "<skill id=\"{}\" sha256=\"{}\">\n{}\n</skill>\n",
            xml_escape(&s.id),
            &s.sha256[..12.min(s.sha256.len())],
            raw.trim()
        ));
    }
    out.push_str("</tier0-verbatim>\n");

    out.push_str("<tier1-directives>\n");
    for s in &tier1 {
        let gate_attr = if s.gated_tool_classes.is_empty() {
            String::new()
        } else {
            format!(" gates=\"{}\"", xml_escape(&s.gated_tool_classes.join(",")))
        };
        out.push_str(&format!(
            "- `{}` (sha256:{}{}): {}\n",
            s.id,
            &s.sha256[..12.min(s.sha256.len())],
            gate_attr,
            s.directive
        ));
    }
    out.push_str("</tier1-directives>\n</raven-startup-skills>\n");
    Ok(out)
}

pub fn build_release(manifest_path: &Path, out_root: &Path) -> Result<BuildReport> {
    let raw = fs::read_to_string(manifest_path)
        .with_context(|| format!("reading manifest {}", manifest_path.display()))?;
    let manifest: SkillPackManifest =
        serde_json::from_str(&raw).context("parsing skill-packs.json")?;

    let mut digest_material = String::new();
    let mut tier0_count = 0usize;
    let mut tier1_count = 0usize;

    for s in &manifest.skills {
        let path = Path::new(&s.skill_md_path);
        let (actual_sha, _) = sha256_file(path)
            .with_context(|| format!("verifying SHA-256 for skill {}", s.id))?;
        if actual_sha != s.sha256 {
            bail!(
                "SHA-256 mismatch for skill `{}`: manifest={} disk={}",
                s.id,
                s.sha256,
                actual_sha
            );
        }
        for r in &s.references {
            let (r_sha, _) = sha256_file(Path::new(&r.abs_path))
                .with_context(|| format!("verifying reference {} for {}", r.rel_path, s.id))?;
            if r_sha != r.sha256 {
                bail!(
                    "Reference SHA-256 mismatch for `{}` ({}): manifest={} disk={}",
                    s.id,
                    r.rel_path,
                    r.sha256,
                    r_sha
                );
            }
        }
        if s.tier == 0 {
            tier0_count += 1;
        } else {
            tier1_count += 1;
        }
        digest_material.push_str(&format!(
            "{}:{}:{}:{}\n",
            s.id, s.tier, s.sha256, s.directive
        ));
    }

    let univ_block = render_startup_block(&manifest.skills, false)?;
    let coding_block = render_startup_block(&manifest.skills, true)?;

    let univ_tokens = estimate_tokens(&univ_block);
    let coding_tokens = estimate_tokens(&coding_block);

    if univ_tokens > UNIVERSAL_STARTUP_CEILING {
        bail!(
            "Universal startup block {} tok exceeds ceiling {}",
            univ_tokens,
            UNIVERSAL_STARTUP_CEILING
        );
    }
    if coding_tokens > CODING_STARTUP_CEILING {
        bail!(
            "Universal+Coding startup block {} tok exceeds ceiling {}",
            coding_tokens,
            CODING_STARTUP_CEILING
        );
    }

    digest_material.push_str(&sha256_bytes(univ_block.as_bytes()));
    digest_material.push_str(&sha256_bytes(coding_block.as_bytes()));
    let full_digest = sha256_bytes(digest_material.as_bytes());
    let pack_digest = full_digest[..16].to_string();

    let release_dir: PathBuf = out_root.join(&pack_digest);
    let tmp_dir: PathBuf = out_root.join(format!(".tmp-{}", pack_digest));
    if tmp_dir.exists() {
        fs::remove_dir_all(&tmp_dir)?;
    }
    fs::create_dir_all(&tmp_dir)?;

    let univ_with_digest = format!("<!-- pack_digest={} -->\n{}", pack_digest, univ_block);
    let coding_with_digest = format!("<!-- pack_digest={} -->\n{}", pack_digest, coding_block);

    let tier1_skills: Vec<ManifestSkill> = manifest
        .skills
        .iter()
        .filter(|s| s.tier == 1)
        .cloned()
        .collect();
    let bm25_index = Bm25fIndex::build(&tier1_skills);
    let bm25_json = serde_json::to_string_pretty(&bm25_index)?;

    let univ_file = tmp_dir.join("startup_universal.md");
    let coding_file = tmp_dir.join("startup_coding.md");
    let bm25_file = tmp_dir.join("bm25f_index.json");

    fs::write(&univ_file, &univ_with_digest)?;
    fs::write(&coding_file, &coding_with_digest)?;
    fs::write(&bm25_file, &bm25_json)?;

    let mut artifacts = BTreeMap::new();
    artifacts.insert(
        "startup_universal.md".to_string(),
        sha256_bytes(univ_with_digest.as_bytes()),
    );
    artifacts.insert(
        "startup_coding.md".to_string(),
        sha256_bytes(coding_with_digest.as_bytes()),
    );
    artifacts.insert(
        "bm25f_index.json".to_string(),
        sha256_bytes(bm25_json.as_bytes()),
    );

    let rel_manifest = ReleaseManifest {
        schema_version: 1,
        pack_digest: pack_digest.clone(),
        universal_startup_tokens: univ_tokens,
        coding_startup_tokens: coding_tokens,
        universal_startup_ceiling: UNIVERSAL_STARTUP_CEILING,
        coding_startup_ceiling: CODING_STARTUP_CEILING,
        skill_count: manifest.skills.len(),
        tier0_count,
        tier1_count,
        skills: manifest.skills,
        artifacts,
    };

    fs::write(
        tmp_dir.join("release_manifest.json"),
        serde_json::to_string_pretty(&rel_manifest)?,
    )?;

    if release_dir.exists() {
        let existing_manifest = release_dir.join("release_manifest.json");
        let already_matches = existing_manifest
            .is_file()
            .then(|| fs::read_to_string(&existing_manifest).ok())
            .flatten()
            .and_then(|s| serde_json::from_str::<ReleaseManifest>(&s).ok())
            .map(|m| m.pack_digest == pack_digest)
            .unwrap_or(false);
        if already_matches {
            let _ = fs::remove_dir_all(&tmp_dir);
        } else {
            fs::remove_dir_all(&release_dir)?;
            fs::rename(&tmp_dir, &release_dir)?;
        }
    } else {
        fs::rename(&tmp_dir, &release_dir)?;
    }

    Ok(BuildReport {
        pack_digest,
        release_dir: release_dir.to_string_lossy().to_string(),
        skill_count: rel_manifest.skill_count,
        tier0_count,
        tier1_count,
        universal_startup_tokens: univ_tokens,
        coding_startup_tokens: coding_tokens,
        universal_startup_ceiling: UNIVERSAL_STARTUP_CEILING,
        coding_startup_ceiling: CODING_STARTUP_CEILING,
    })
}

pub fn run_doctor(release_dir: &Path, targets_path: &Path) -> Result<DoctorReport> {
    crate::catalog::fts_self_test()?;
    let resolved = resolve_release_dir(release_dir)?;
    let release_dir = resolved.as_path();
    let manifest_raw = fs::read_to_string(release_dir.join("release_manifest.json"))
        .with_context(|| format!("reading release_manifest.json in {}", release_dir.display()))?;
    let rel: ReleaseManifest = serde_json::from_str(&manifest_raw)?;

    let mut manifest_integrity_ok = true;
    for (name, expected_sha) in &rel.artifacts {
        let p = release_dir.join(name);
        match sha256_file(&p) {
            Ok((actual, _)) if actual == *expected_sha => {}
            _ => manifest_integrity_ok = false,
        }
    }

    let mut source_drift_skills = Vec::new();
    for s in &rel.skills {
        match sha256_file(Path::new(&s.skill_md_path)) {
            Ok((actual, _)) if actual == s.sha256 => {}
            _ => source_drift_skills.push(s.id.clone()),
        }
    }

    let targets_raw = fs::read_to_string(targets_path)
        .with_context(|| format!("reading targets {}", targets_path.display()))?;
    let targets: Vec<DoctorTarget> = serde_json::from_str(&targets_raw)
        .map_err(|e| anyhow!("invalid targets JSON: {}", e))?;

    let mut statuses = Vec::new();
    let mut all_targets_ok = true;

    for t in targets {
        let p = Path::new(&t.path);
        if !p.is_file() {
            all_targets_ok = false;
            statuses.push(DoctorTargetStatus {
                name: t.name,
                path: t.path,
                exists: false,
                bytes: 0,
                max_bytes: t.max_bytes,
                within_byte_cap: false,
                digest_matches: false,
                drifted: true,
                detail: "target file missing".to_string(),
            });
            continue;
        }
        let content = fs::read_to_string(p)?;
        let bytes = content.len() as u64;
        let within_byte_cap = t.max_bytes.map(|cap| bytes <= cap).unwrap_or(true);
        let expected_digest = t
            .expected_pack_digest
            .as_deref()
            .unwrap_or(&rel.pack_digest);
        let digest_marker = format!("pack_digest={}", expected_digest);
        let digest_matches = content.contains(&digest_marker);
        let drifted = !within_byte_cap || !digest_matches;
        if drifted {
            all_targets_ok = false;
        }
        let detail = if !within_byte_cap {
            format!("exceeds max_bytes ({} > {})", bytes, t.max_bytes.unwrap_or(0))
        } else if !digest_matches {
            format!("missing marker `{}`", digest_marker)
        } else {
            "ok".to_string()
        };
        statuses.push(DoctorTargetStatus {
            name: t.name,
            path: t.path,
            exists: true,
            bytes,
            max_bytes: t.max_bytes,
            within_byte_cap,
            digest_matches,
            drifted,
            detail,
        });
    }

    let ok = manifest_integrity_ok && source_drift_skills.is_empty() && all_targets_ok;
    Ok(DoctorReport {
        ok,
        release_pack_digest: rel.pack_digest,
        manifest_integrity_ok,
        source_drift_skills,
        targets: statuses,
    })
}

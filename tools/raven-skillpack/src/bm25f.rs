//! BM25F index builder and fast local scorer matching Phase 1 weights.

use crate::types::ManifestSkill;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

const W_NAME: f64 = 5.0;
const W_TRIGGERS: f64 = 4.0;
const W_DESC: f64 = 2.0;
const W_HEADINGS: f64 = 1.0;
const W_BODY: f64 = 0.7;
const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bm25fDoc {
    pub skill_id: String,
    pub field_tfs: [HashMap<String, usize>; 5],
    pub field_lens: [usize; 5],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bm25fIndex {
    pub docs: Vec<Bm25fDoc>,
    pub avg_lens: [f64; 5],
    pub idf: HashMap<String, f64>,
}

const STOPWORDS: &[&str] = &[
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for",
    "from", "further", "get", "got", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "itself", "just", "let", "make", "me", "more", "most", "my", "myself", "need", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "please", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "use", "using", "very", "want",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your", "yours", "yourself", "yourselves",
];

fn is_stopword(t: &str) -> bool {
    STOPWORDS.binary_search(&t).is_ok()
}

fn normalize_ascii(tok: &str) -> String {
    if tok.len() <= 3 || tok.chars().all(|c| c.is_ascii_digit()) {
        return tok.to_string();
    }
    if tok.ends_with("ies") && tok.len() > 4 {
        return format!("{}y", &tok[..tok.len() - 3]);
    }
    if (tok.ends_with("sses")
        || tok.ends_with("shes")
        || tok.ends_with("ches")
        || tok.ends_with("xes")
        || tok.ends_with("zes"))
        && tok.len() > 5
    {
        return tok[..tok.len() - 2].to_string();
    }
    if tok.ends_with('s') && !tok.ends_with("ss") && !tok.ends_with("us") && !tok.ends_with("is") {
        return tok[..tok.len() - 1].to_string();
    }
    tok.to_string()
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let lower = text.to_lowercase();
    let mut cur = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

        let flush_ascii = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            if !is_stopword(cur.as_str()) {
                let norm = normalize_ascii(cur.as_str());
                if !is_stopword(norm.as_str()) && norm.len() >= 2 {
                    out.push(norm);
                }
            }
            cur.clear();
        }
    };

    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.len() == 1 {
            out.push(run[0].to_string());
        } else if run.len() >= 2 {
            for w in run.windows(2) {
                let mut s = String::new();
                s.push(w[0]);
                s.push(w[1]);
                out.push(s);
            }
        }
        run.clear();
    };

    for ch in lower.chars() {
        if ch.is_ascii_alphanumeric() {
            flush_cjk(&mut cjk_run, &mut tokens);
            cur.push(ch);
        } else if is_cjk(ch) {
            flush_ascii(&mut cur, &mut tokens);
            cjk_run.push(ch);
        } else {
            flush_ascii(&mut cur, &mut tokens);
            flush_cjk(&mut cjk_run, &mut tokens);
        }
    }
    flush_ascii(&mut cur, &mut tokens);
    flush_cjk(&mut cjk_run, &mut tokens);
    tokens
}

fn is_cjk(ch: char) -> bool {
    let u = ch as u32;
    (0x3400..=0x4DBF).contains(&u)
        || (0x4E00..=0x9FFF).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
}

impl Bm25fIndex {
    pub fn build(skills: &[ManifestSkill]) -> Self {
        let mut docs = Vec::with_capacity(skills.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut sum_lens = [0usize; 5];

        for s in skills {
            let mut id_name = s.id.replace(['-', '_'], " ");
            if s.name != s.id {
                id_name.push(' ');
                id_name.push_str(&s.name.replace(['-', '_'], " "));
            }
            let f0 = tokenize(&id_name);
            let f1 = tokenize(&s.triggers.join(" "));
            let f2 = tokenize(&format!("{} {}", s.description, s.directive));
            let f3 = tokenize(&s.headings.join(" "));
            let f4 = tokenize(&s.opening_body);
            let fields = [f0, f1, f2, f3, f4];

            let mut field_tfs: [HashMap<String, usize>; 5] = Default::default();
            let mut field_lens = [0usize; 5];
            let mut doc_terms: HashSet<String> = HashSet::new();

            for (idx, toks) in fields.into_iter().enumerate() {
                field_lens[idx] = toks.len();
                sum_lens[idx] += toks.len();
                for t in toks {
                    *field_tfs[idx].entry(t.clone()).or_insert(0) += 1;
                    doc_terms.insert(t);
                }
            }
            for t in doc_terms {
                *df.entry(t).or_insert(0) += 1;
            }
            docs.push(Bm25fDoc {
                skill_id: s.id.clone(),
                field_tfs,
                field_lens,
            });
        }

        let n = docs.len().max(1) as f64;
        let mut avg_lens = [1.0f64; 5];
        for i in 0..5 {
            avg_lens[i] = (sum_lens[i] as f64 / n).max(1.0);
        }

        let mut idf = HashMap::new();
        for (term, count) in df {
            let c = count as f64;
            let val = ((n - c + 0.5) / (c + 0.5) + 1.0).ln();
            idf.insert(term, val);
        }

        Self { docs, avg_lens, idf }
    }

    pub fn score_query(
        &self,
        query: &str,
        boosts: &HashMap<String, f64>,
        top_k: usize,
    ) -> Vec<(String, f64)> {
        let q_terms = tokenize(query);
        let weights = [W_NAME, W_TRIGGERS, W_DESC, W_HEADINGS, W_BODY];
        let mut scored: Vec<(String, f64)> = Vec::with_capacity(self.docs.len());

        let mut unique_q = Vec::new();
        let mut seen = HashSet::new();
        for t in q_terms {
            if seen.insert(t.clone()) {
                unique_q.push(t);
            }
        }

        for doc in &self.docs {
            let mut score = 0.0;
            for term in &unique_q {
                let Some(&idf) = self.idf.get(term) else {
                    continue;
                };
                if idf <= 0.0 {
                    continue;
                }
                let mut pseudo_tf = 0.0;
                for fi in 0..5 {
                    if let Some(&tf) = doc.field_tfs[fi].get(term) {
                        let dl = doc.field_lens[fi] as f64;
                        let avg = self.avg_lens[fi];
                        let denom = 1.0 - BM25_B + BM25_B * (dl / avg);
                        pseudo_tf += weights[fi] * (tf as f64 / denom.max(0.001));
                    }
                }
                if pseudo_tf > 0.0 {
                    score += idf * (pseudo_tf * (BM25_K1 + 1.0)) / (pseudo_tf + BM25_K1);
                    if doc.field_tfs[0].contains_key(term) {
                        score += 1.2 * idf;
                    }
                }
            }
            if let Some(&b) = boosts.get(&doc.skill_id) {
                score += b;
            }
            scored.push((doc.skill_id.clone(), score));
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(top_k);
        scored
    }
}

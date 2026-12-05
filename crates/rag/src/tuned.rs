//! Tuned RAG: the strongest RAG configuration we could build on this hardware, to compare
//! MeMo against a well-tuned baseline rather than a single-shot one.
//!
//! Per turn: dense top-`candidates` (memory or full corpus, "title\ntext" embeddings) → reranked
//! by bge-reranker-v2-m3 → the top `k` passages not shown yet are added to the context.
//! The executive then answers (citing passages), searches again with a follow-up query of
//! its own, or abstains. At most `max_turns` retrieval turns; on the last one it must
//! answer or abstain.
//!
//! Design choices were measured before any LLM call (`rag recall`, see recall.rs):
//! reranking adds 4–5 points of recall@9; hybrid dense + full-text retrieval did not help on
//! this benchmark; 20 candidates rerank as well as 50 at half the cost.

use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use pgvector::Vector;
use serde::Deserialize;
use serde_json::{Value, json};
use sqlx::PgPool;

use crate::answers::{AnswerFile, Latency, Question, Record, answer_all};
use crate::chat::{Chat, first_json};
use crate::dataset::Dataset;
use crate::embed::{Embedder, query_text};
use crate::rerank::Reranker;
use crate::retrieve::{self, Hit, Index};

pub const TEMPERATURE: f64 = 0.0;
pub const MAX_TOKENS: u32 = 400;

const SYSTEM_PROMPT: &str = r#"You answer multi-hop questions using only the numbered Wikipedia passages provided. Do not use any outside knowledge, even if you know the answer.

Reply with one JSON object, in one of these forms:
{"action": "answer", "answer": "<short answer: a name, date, number or short phrase, not a sentence>", "sources": [<numbers of the passages that support the answer>], "explanation": "<one or two sentences>"}
{"action": "search", "query": "<a search query for the missing information>", "explanation": "<what is missing>"}
{"action": "abstain", "explanation": "<why the passages are not enough>"}

Answer only if the passages support every step of the reasoning, and cite all the passages you used. If a step is missing and searches remain, search for it. If no searches remain and a step is still missing, abstain."#;

/// Variant: the executive first writes the chain of facts the answer needs, one per hop,
/// each with the passage that states it, and may answer only if every step has one. Aimed
/// at the tuned RAG's main error: answering when only part of the evidence was retrieved.
const EVIDENCE_PROMPT: &str = r#"You answer multi-hop questions using only the numbered Wikipedia passages provided. Do not use any outside knowledge, even if you know the answer.

First write the reasoning chain: one step per hop, each step a fact the answer depends on, with the number of the passage that states it, or null if no passage states it. Then decide.

Reply with one JSON object:
{"chain": [{"fact": "<one fact>", "passage": <number or null>}, ...], "action": "answer" | "search" | "abstain", "answer": "<if answer: a name, date, number or short phrase, not a sentence>", "sources": [<if answer: the passage numbers of the chain>], "query": "<if search: a query for the first missing fact>", "explanation": "<one or two sentences>"}

Rules:
- A step counts only if a passage states it explicitly and is about the same entity (same person, place or work, not just the same name). Never fill a step from memory or by guessing.
- Every step has a passage: answer.
- A step has no passage and searches remain: search for that step only, naming the entities the earlier steps found.
- A step has no passage and no searches remain: abstain."#;

/// The prompts' description of the questions and passages. On NarrativeQA it is replaced by
/// a description of that dataset, the rest of the prompt unchanged (`Prompt::system`).
const MUSIQUE_OPENING: &str =
    "You answer multi-hop questions using only the numbered Wikipedia passages provided.";
const NARRATIVEQA_OPENING: &str = "You answer questions about a story using only the numbered passages of the book or film script provided.";

/// Which system prompt the executive gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Prompt {
    /// Answer, search or abstain, citing passages.
    Standard,
    /// Same actions, after writing the evidence chain hop by hop.
    Evidence,
}

impl Prompt {
    fn system(self, dataset: Dataset) -> String {
        let prompt = match self {
            Prompt::Standard => SYSTEM_PROMPT,
            Prompt::Evidence => EVIDENCE_PROMPT,
        };
        match dataset {
            Dataset::Musique => prompt.to_owned(),
            Dataset::Narrativeqa => prompt.replacen(MUSIQUE_OPENING, NARRATIVEQA_OPENING, 1),
        }
    }

    /// The chain takes output tokens: the evidence variant gets more room.
    fn max_tokens(self) -> u32 {
        match self {
            Prompt::Standard => MAX_TOKENS,
            Prompt::Evidence => 800,
        }
    }
}

pub struct Options<'a> {
    pub dataset: Dataset,
    pub config: &'a str,
    pub k: usize,
    pub candidates: usize,
    pub max_turns: u32,
    pub prompt: Prompt,
    /// `Memory` or `Full`: the indexes embedded as "title\ntext".
    pub index: Index,
    pub concurrency: usize,
    pub instruction: &'a str,
    pub results_dir: &'a Path,
}

#[derive(Deserialize, Default)]
struct Decision {
    #[serde(default)]
    action: String,
    #[serde(default)]
    answer: Option<Value>,
    #[serde(default)]
    sources: Vec<Value>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    explanation: Option<String>,
    /// Evidence variant only: the facts the answer needs, each with its passage number.
    #[serde(default)]
    chain: Vec<ChainStep>,
}

#[derive(Deserialize, Default)]
struct ChainStep {
    #[serde(default)]
    passage: Value,
}

#[derive(Default)]
struct Timings {
    embed: Duration,
    retrieve: Duration,
    rerank: Duration,
    llm: Duration,
}

/// The user message for one turn: the question, every passage shown so far (numbered from
/// 1 in the order they were added), the searches already made, and the turns left.
fn user_message(
    question: &str,
    passages: &[Hit],
    queries: &[String],
    turn: u32,
    max_turns: u32,
) -> String {
    let mut m = format!("Question: {question}\n\nPassages:\n");
    for (i, p) in passages.iter().enumerate() {
        m.push_str(&format!("[{}] {}\n{}\n\n", i + 1, p.title, p.text));
    }
    m.push_str(&format!("Searches made so far: {}\n", queries.join(" | ")));
    if turn < max_turns {
        m.push_str(&format!(
            "Searches left: {}. Reply with the JSON object.",
            max_turns - turn
        ));
    } else {
        m.push_str("No searches left: answer or abstain. Reply with the JSON object.");
    }
    m
}

/// Passage numbers cited by the model → passage IDs. Accepts 3, "3" and "[3]"; ignores
/// numbers that point to no passage; keeps the first occurrence of each.
fn cited_ids(sources: &[Value], passages: &[Hit]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in sources {
        let n = match s {
            Value::Number(n) => n.as_u64(),
            Value::String(t) => t.trim().trim_matches(|c| c == '[' || c == ']').parse().ok(),
            _ => None,
        };
        if let Some(p) = n
            .and_then(|n| (n as usize).checked_sub(1))
            .and_then(|i| passages.get(i))
            && !out.contains(&p.id)
        {
            out.push(p.id.clone());
        }
    }
    out
}

fn answer_text(v: &Option<Value>) -> String {
    match v {
        Some(Value::String(s)) => s.trim().to_owned(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

pub(crate) struct Ctx<'a> {
    pub pool: &'a PgPool,
    pub embedder: &'a Embedder,
    pub reranker: &'a Reranker,
    pub chat: &'a Chat,
    pub opts: &'a Options<'a>,
}

/// One retrieval turn: the top `k` reranked passages for `query` not already shown.
async fn retrieve_turn(
    cx: &Ctx<'_>,
    query: &str,
    shown: &HashSet<String>,
    t: &mut Timings,
) -> Result<Vec<Hit>> {
    let start = Instant::now();
    let v = cx
        .embedder
        .embed(&[query_text(cx.opts.instruction, query)])
        .await?;
    let v = Vector::from(v.into_iter().next().context("no query embedding")?);
    t.embed += start.elapsed();

    let start = Instant::now();
    let hits = retrieve::dense(cx.pool, cx.opts.index, &v, cx.opts.candidates).await?;
    t.retrieve += start.elapsed();

    let start = Instant::now();
    let ranked = cx.reranker.rerank(query, hits).await?;
    t.rerank += start.elapsed();

    Ok(ranked
        .into_iter()
        .map(|(h, _)| h)
        .filter(|h| !shown.contains(&h.id))
        .take(cx.opts.k)
        .collect())
}

pub(crate) async fn answer_one(cx: &Ctx<'_>, q: &Question) -> Result<Record> {
    let t0 = Instant::now();
    let mut t = Timings::default();
    let (mut passages, mut shown, mut queries) = (Vec::<Hit>::new(), HashSet::new(), Vec::new());
    let (mut calls, mut tokens_in, mut tokens_out) = (0u32, 0u64, 0u64);
    let mut query = q.question.clone();
    let mut decision = Decision::default();
    let mut raw = String::new();

    for turn in 1..=cx.opts.max_turns {
        for h in retrieve_turn(cx, &query, &shown, &mut t).await? {
            shown.insert(h.id.clone());
            passages.push(h);
        }
        queries.push(query.clone());

        let messages = [
            json!({"role": "system", "content": cx.opts.prompt.system(cx.opts.dataset)}),
            json!({"role": "user", "content": user_message(&q.question, &passages, &queries, turn, cx.opts.max_turns)}),
        ];
        let start = Instant::now();
        let reply = cx
            .chat
            .complete_json(&messages, TEMPERATURE, cx.opts.prompt.max_tokens())
            .await?;
        t.llm += start.elapsed();
        calls += 1;
        tokens_in += reply.input_tokens;
        tokens_out += reply.output_tokens;
        raw = reply.content;
        decision = first_json(&raw).unwrap_or_default();

        let next = decision
            .query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match (decision.action.as_str(), next) {
            ("search", Some(next)) if turn < cx.opts.max_turns => query = next.to_owned(),
            _ => break,
        }
    }

    // An answer needs text; anything else (abstain, a search on the last turn, output with no
    // complete JSON object) ends without one. Only an explicit "abstain" sets the flag:
    // unparsable output is recorded as an empty answer, which the scorer counts as wrong.
    let answer = if decision.action == "answer" {
        answer_text(&decision.answer)
    } else {
        String::new()
    };
    let abstained = decision.action == "abstain";
    // Cited sources; if the model leaves `sources` empty, the passages of its chain.
    let sources = if answer.is_empty() {
        vec![]
    } else if decision.sources.is_empty() {
        let chain: Vec<Value> = decision.chain.iter().map(|c| c.passage.clone()).collect();
        cited_ids(&chain, &passages)
    } else {
        cited_ids(&decision.sources, &passages)
    };
    let ms = |d: Duration| Some(d.as_millis() as u64);

    Ok(Record {
        qid: q.qid.clone(),
        config: cx.opts.config.to_owned(),
        answer,
        abstained,
        fallback: false,
        latency_ms: Latency {
            embed: ms(t.embed),
            retrieve: ms(t.retrieve),
            rerank: ms(t.rerank),
            llm: ms(t.llm),
            total: t0.elapsed().as_millis() as u64,
            ..Default::default()
        },
        llm_calls: calls,
        input_tokens: tokens_in,
        output_tokens: tokens_out,
        explanation: decision.explanation,
        sources: Some(sources),
        turns: Some(queries.len() as u32),
        queries: Some(queries),
        retrieved: Some(passages.into_iter().map(|h| h.id).collect()),
        raw_output: raw,
        ..Default::default()
    })
}

pub(crate) fn settings(cx: &Ctx<'_>, n: usize, reranker_file: &str) -> Value {
    let o = cx.opts;
    let mut s = json!({
        "config": o.config,
        "method": "tuned RAG: dense → rerank → multi-turn executive with citations and abstention",
        "index": o.index.name(),
        "candidates": o.candidates,
        "k_per_turn": o.k,
        "max_turns": o.max_turns,
        "context": "passages numbered [i], title + text, accumulated over turns",
        "system_prompt": o.prompt.system(o.dataset),
        "response_format": "json_object",
        "temperature": TEMPERATURE,
        "max_tokens": o.prompt.max_tokens(),
        "executive_model": cx.chat.model(),
        "executive_thinking": cx.chat.thinking(),
        "embedding_model": cx.embedder.model(),
        "query_instruction": o.instruction,
        "reranker_model": cx.reranker.model(),
        "reranker_file": reranker_file,
        "subset_size": n,
    });
    // Only recorded for the variant, so runs made before it existed still resume.
    if o.prompt != Prompt::Standard {
        s["prompt"] = json!("evidence chain");
    }
    s
}

#[allow(clippy::too_many_arguments)]
pub async fn run(
    pool: &PgPool,
    embedder: &Embedder,
    reranker: &Reranker,
    chat: &Chat,
    questions: &[Question],
    n: usize,
    dataset: Dataset,
    opts: Options<'_>,
) -> Result<()> {
    let cx = Ctx {
        pool,
        embedder,
        reranker,
        chat,
        opts: &opts,
    };
    let (reranker_file, _) = reranker.server_info().await?;
    let mut run_settings = settings(&cx, n, &reranker_file);
    dataset.tag(&mut run_settings);
    let mut file = AnswerFile::open_run(opts.results_dir, opts.config, &run_settings)?;
    println!(
        "{} (dense top-{} → rerank → top-{} per turn, ≤ {} turns, {})",
        opts.config,
        opts.candidates,
        opts.k,
        opts.max_turns,
        chat.model()
    );
    // Warm-up, so cold start (connections, servers) doesn't land on the first questions.
    let mut warm = Timings::default();
    retrieve_turn(&cx, "warm-up", &HashSet::new(), &mut warm).await?;
    answer_all(&mut file, questions, opts.concurrency, |q| {
        answer_one(&cx, q)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrativeqa_prompts_differ_only_in_the_opening() {
        for prompt in [Prompt::Standard, Prompt::Evidence] {
            let musique = prompt.system(Dataset::Musique);
            let nqa = prompt.system(Dataset::Narrativeqa);
            assert!(musique.starts_with(MUSIQUE_OPENING));
            assert!(nqa.starts_with(NARRATIVEQA_OPENING));
            assert_eq!(
                &musique[MUSIQUE_OPENING.len()..],
                &nqa[NARRATIVEQA_OPENING.len()..]
            );
            assert!(!nqa.contains("Wikipedia") && !nqa.contains("multi-hop"));
        }
    }

    fn hit(id: &str) -> Hit {
        Hit {
            id: id.into(),
            title: format!("T{id}"),
            text: format!("text {id}"),
        }
    }

    #[test]
    fn citations_map_to_passage_ids() {
        let ps = [hit("a"), hit("b"), hit("c")];
        let src = json!([2, "3", "[1]", 2, 9, 0, "x"]);
        assert_eq!(cited_ids(src.as_array().unwrap(), &ps), ["b", "c", "a"]);
    }

    #[test]
    fn decisions_parse_leniently() {
        let d: Decision =
            serde_json::from_str(r#"{"action":"answer","answer":1986,"sources":[1]}"#).unwrap();
        assert_eq!(
            (d.action.as_str(), answer_text(&d.answer).as_str()),
            ("answer", "1986")
        );
        let d: Decision = serde_json::from_str(r#"{"action":"abstain"}"#).unwrap();
        assert!(d.answer.is_none() && d.sources.is_empty());
        let d: Decision = first_json("not json").unwrap_or_default();
        assert_eq!(d.action, "");
        // r7, question 2hop__998_25839: a valid search, then a stray field after the brace.
        let d: Decision = first_json(
            r#"{"chain": [], "action": "search", "query": "USB 2.0 current"}, "explanation": "x"}"#,
        )
        .unwrap();
        assert_eq!(
            (d.action.as_str(), d.query.as_deref()),
            ("search", Some("USB 2.0 current"))
        );
    }

    #[test]
    fn last_turn_forbids_search() {
        let ps = [hit("a")];
        let m = user_message("Q?", &ps, &["Q?".into()], 3, 3);
        assert!(m.contains("[1] Ta\ntext a"));
        assert!(m.ends_with("No searches left: answer or abstain. Reply with the JSON object."));
        assert!(user_message("Q?", &ps, &[], 1, 3).contains("Searches left: 2."));
    }

    #[test]
    fn evidence_chain_parses_and_backs_up_sources() {
        let d: Decision = serde_json::from_str(
            r#"{"chain":[{"fact":"x","passage":2},{"fact":"y","passage":null}],"action":"abstain"}"#,
        )
        .unwrap();
        let ps = [hit("a"), hit("b")];
        let chain: Vec<Value> = d.chain.iter().map(|c| c.passage.clone()).collect();
        assert_eq!(cited_ids(&chain, &ps), ["b"]);
        assert!(EVIDENCE_PROMPT.contains("JSON") && SYSTEM_PROMPT.contains("JSON"));
    }
}

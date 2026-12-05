//! MeMo (arXiv 2605.15156): the executive answers by questioning a small memory model that
//! was fine-tuned on question–answer pairs about the corpus; it never sees a document.
//!
//! A port of MeMo's structured multi-turn evaluation, the protocol behind their reported
//! results: `evaluation_pipeline/structured_multi_turn/eval_msq_trng_structured_multi_step.py`
//! and `evaluation_pipeline/general_eval_prompt_utils.py` of github.com/arunv3rma/MeMo at
//! commit a679d32. Per question:
//!   1. grounding: the executive splits the question into clue questions; the memory
//!      answers each;
//!   2. entity pinning (≤ `max_entity_turns`): the executive ranks candidate entities and
//!      asks the memory more questions until one is confirmed or it gives up;
//!   3. answer seeking (≤ `max_answer_turns`): questions about that entity until the
//!      executive can answer;
//!   4. final synthesis from every memory answer that is not "I don't know".
//!
//! Kept as in their code: the prompts (verbatim, in `memo_prompts/`, checked against their
//! Python by a test), budgets, temperatures and top_p, the memory's raw reply as its answer,
//! one memory call per sub-question (the prompts ask for 3 paraphrases each; their code never
//! sends them), dead ends and candidate streaks, the fallbacks (best candidate, entity pivot,
//! no-entity path), and up to 3 attempts per question when grounding or the final synthesis
//! fails. Differences:
//!   - replies are parsed with `first_json` (their parser fails on any text around the JSON),
//!     so more replies are understood;
//!   - a call that fails at the network level (after the client's retries) fails the
//!     question, which is then re-run, instead of becoming "I don't know" or ending a phase:
//!     an outage must not show up as a weaker MeMo.
//!
//! Variants: `faithful` (their final prompt), `sources-only` (its instruction allowing general
//! knowledge replaced by "use only the memory, else answer I don't know", the rule every
//! other configuration follows). Either way the final answer is a sentence, judged as is (as
//! in the paper); one extra call extracts a short answer for EM/F1 only.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use futures::future::try_join_all;
use serde::Serialize;
use serde_json::{Value, json};

use crate::answers::{AnswerFile, Latency, Question, Record, answer_all};
use crate::chat::{Chat, first_json};

const GROUNDING: &str = include_str!("memo_prompts/grounding.txt");
const ENTITY_PINNING: &str = include_str!("memo_prompts/entity_pinning.txt");
const ENTITY_FIRST_TURN: &str = include_str!("memo_prompts/entity_first_turn.txt");
const ANSWER_SEEKING: &str = include_str!("memo_prompts/answer_seeking.txt");
const FINAL_ANSWER: &str = include_str!("memo_prompts/final_answer.txt");
const MEMORY: &str = include_str!("memo_prompts/memory.txt");

/// Instruction 7 of their final prompt, and its replacement in the sources-only variant.
const GENERAL_KNOWLEDGE_RULE: &str = "7. If the memory bank content is insufficient, you may supplement with general knowledge, but clearly separate this from the memory-based information.";
const SOURCES_ONLY_RULE: &str = "7. Use only the memory bank content. If it is insufficient, set final_answer to \"I don't know\".";

/// Their settings (eval_msq_trng_structured_multi_step.sh; paper, Table 14).
const EXECUTIVE_MAX_TOKENS: u32 = 4096;
const EXECUTIVE_TOP_P: f64 = 0.95;
const MEMORY_MAX_TOKENS: u32 = 512;
const ATTEMPTS: u32 = 3;

#[derive(Clone, Copy, Serialize)]
pub struct Temperatures {
    pub executive_grounding: f64,
    pub memory_grounding: f64,
    pub executive_entity: f64,
    pub memory_entity: f64,
    pub executive_answer: f64,
    pub memory_answer: f64,
    pub executive_final: f64,
}

pub const TEMPERATURES: Temperatures = Temperatures {
    executive_grounding: 0.4,
    memory_grounding: 0.1,
    executive_entity: 0.4,
    memory_entity: 0.1,
    executive_answer: 1.0,
    memory_answer: 0.3,
    executive_final: 0.3,
};

/// Sampling defaults vLLM applied to the memory from its `generation_config.json` (their
/// requests set only the temperature and max_tokens). vLLM's repetition penalty covers the
/// whole context, prompt included: `repeat_last_n` = the server's context per request
/// (1,024 tokens, scripts/serve_memory.sh; llama.cpp refuses -1 here).
fn memory_sampling() -> Value {
    json!({"top_p": 0.8, "top_k": 20, "repeat_penalty": 1.1, "repeat_last_n": 1024})
}

/// Extracts a MuSiQue-style short answer from MeMo's sentence answer, for EM/F1 only.
const EXTRACT_PROMPT: &str = r#"Below are a question and a system's answer to it. Extract the short answer the system gives, as it would appear in a quiz answer key: a name, date, number or short phrase, taken from the system's answer. Do not correct it, complete it or add anything. If the system names several candidates, take the one it presents as its answer. If it gives no answer (it declines or says it does not know), return an empty string.

Reply with one JSON object: {"short_answer": "<short answer or empty>"}"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Variant {
    /// Their protocol as published.
    Faithful,
    /// Final synthesis restricted to the memory's answers.
    SourcesOnly,
}

impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Variant::Faithful => "faithful",
            Variant::SourcesOnly => "sources-only",
        }
    }

    fn final_template(self) -> String {
        match self {
            Variant::Faithful => FINAL_ANSWER.to_owned(),
            Variant::SourcesOnly => FINAL_ANSWER.replace(GENERAL_KNOWLEDGE_RULE, SOURCES_ONLY_RULE),
        }
    }
}

pub struct Options<'a> {
    pub config: &'a str,
    pub variant: Variant,
    pub max_entity_turns: usize,
    pub max_answer_turns: usize,
    pub dead_end_threshold: usize,
    pub concurrency: usize,
    pub results_dir: &'a Path,
}

// ----------------------------------------------------------------------------------------
// Python semantics their code relies on: f-strings, str(), truthiness.

/// An f-string body: `{{` and `}}` are literal braces, `{name}` takes the value of `name`.
fn fill(template: &str, vars: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len() + 4096);
    let mut rest = template;
    while let Some(i) = rest.find(['{', '}']) {
        out.push_str(&rest[..i]);
        let r = &rest[i..];
        if let Some(r2) = r.strip_prefix("{{") {
            out.push('{');
            rest = r2;
        } else if let Some(r2) = r.strip_prefix("}}") {
            out.push('}');
            rest = r2;
        } else if r.starts_with('{') {
            let end = r.find('}').expect("unclosed placeholder in a MeMo prompt");
            let name = &r[1..end];
            let value = vars
                .iter()
                .find(|(k, _)| *k == name)
                .unwrap_or_else(|| panic!("no value for {{{name}}} in a MeMo prompt"))
                .1;
            out.push_str(value);
            rest = &r[end + 1..];
        } else {
            panic!("single '}}' in a MeMo prompt");
        }
    }
    out.push_str(rest);
    out
}

/// Python's `str()` of a JSON value, for the cases their prompts format.
fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `dict.get(key, default)`: the default only when the key is absent (a null stays null).
fn get<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(key))
}

/// Their test for a memory abstention.
fn dont_know(answer: &str) -> bool {
    answer.to_lowercase().contains("i don't know")
}

fn as_list(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}

// ----------------------------------------------------------------------------------------
// Conversation state and prompts (general_eval_prompt_utils.py).

#[derive(Clone, Serialize)]
struct Qa {
    question: String,
    answer: String,
}

#[derive(Clone, Serialize)]
struct Round {
    round: usize,
    phase: &'static str,
    sm_responses: Vec<Qa>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sub_questions_raw: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    raw_lm_response: Option<String>,
}

fn history_str(history: &[Round]) -> String {
    let mut lines = Vec::new();
    for (i, entry) in history.iter().enumerate() {
        let latest = if i == history.len() - 1 {
            " (most recent)"
        } else {
            ""
        };
        lines.push(format!(
            "--- Round {} ({}){latest} ---",
            entry.round, entry.phase
        ));
        if let Some(raw) = entry.raw_lm_response.as_deref().filter(|r| !r.is_empty()) {
            lines.push("  [NOTE: The LM response for this round could not be parsed as JSON. Raw LM output is shown below for context:]".into());
            lines.push(format!("  {}", raw.trim()));
        }
        for qa in &entry.sm_responses {
            let answered = if dont_know(&qa.answer) {
                "I DON'T KNOW"
            } else {
                &qa.answer
            };
            lines.push(format!("  Q: {}", qa.question));
            lines.push(format!("  A: {answered}"));
        }
        lines.push(String::new());
    }
    lines.join("\n").trim().to_owned()
}

/// `_render_facts_by_entity`: facts grouped by entity, groups in order of first appearance.
fn render_facts(facts: &Value) -> String {
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for f in as_list(facts) {
        let (entity, fact) = if f.is_object() {
            let entity = get(f, "entity")
                .filter(|e| truthy(e))
                .map_or("unknown".into(), py_str);
            (entity, get(f, "fact").map(py_str).unwrap_or_default())
        } else {
            ("unknown".into(), py_str(f))
        };
        match groups.iter_mut().find(|(e, _)| *e == entity) {
            Some((_, fs)) => fs.push(fact),
            None => groups.push((entity, vec![fact])),
        }
    }
    let mut lines = Vec::new();
    for (entity, fs) in groups {
        lines.push(format!("  [{entity}]:"));
        lines.extend(fs.into_iter().map(|f| format!("    - {f}")));
    }
    lines.join("\n")
}

fn rank_key(c: &Value) -> f64 {
    get(c, "rank").and_then(Value::as_f64).unwrap_or(999.0)
}

/// Candidates sorted by rank (stable: ties keep the executive's order).
fn candidate_lines(candidates: &Value) -> String {
    let mut cs: Vec<&Value> = as_list(candidates).iter().collect();
    cs.sort_by(|a, b| rank_key(a).total_cmp(&rank_key(b)));
    cs.iter()
        .map(|c| {
            let field = |k: &str, default: &str| get(c, k).map_or(default.to_owned(), py_str);
            format!(
                "  - [{}] {} — {}",
                field("rank", "?"),
                field("name", "?"),
                field("confidence_note", "")
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `_compute_dead_ends`: questions answered "I don't know" at least `threshold` times.
fn dead_ends(history: &[Round], threshold: usize) -> Vec<String> {
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for qa in history.iter().flat_map(|e| &e.sm_responses) {
        if dont_know(&qa.answer) {
            match counts.iter_mut().find(|(q, _)| *q == qa.question) {
                Some((_, n)) => *n += 1,
                None => counts.push((&qa.question, 1)),
            }
        }
    }
    counts
        .into_iter()
        .filter(|(_, n)| *n >= threshold)
        .map(|(q, _)| q.to_owned())
        .collect()
}

/// `_compute_candidate_idk_streaks`: per candidate, its targeted questions answered
/// "I don't know" during entity pinning.
fn idk_streaks(history: &[Round]) -> Vec<(String, usize)> {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for entry in history.iter().filter(|e| e.phase == "entity_pinning") {
        // {question: answer}: a repeated question keeps its last answer.
        let answer_of = |q: &str| {
            entry
                .sm_responses
                .iter()
                .rev()
                .find(|r| r.question == q)
                .map_or("", |r| r.answer.as_str())
        };
        for sq in entry.sub_questions_raw.iter().flatten() {
            let Some(target) = get(sq, "targets_candidate").filter(|t| truthy(t)) else {
                continue;
            };
            let question = get(sq, "question").map(py_str).unwrap_or_default();
            if dont_know(answer_of(&question)) {
                let target = py_str(target);
                match counts.iter_mut().find(|(t, _)| *t == target) {
                    Some((_, n)) => *n += 1,
                    None => counts.push((target, 1)),
                }
            }
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1)); // stable, like Python's sorted
    counts
}

/// `_pick_best_candidate`: the name of the top-ranked candidate.
fn pick_best(candidates: &Value) -> Option<String> {
    let mut cs: Vec<&Value> = as_list(candidates).iter().collect();
    cs.sort_by(|a, b| rank_key(a).total_cmp(&rank_key(b)));
    cs.first()
        .and_then(|c| get(c, "name"))
        .filter(|n| !n.is_null())
        .map(py_str)
}

fn known_facts_section(facts: &Value, heading: &str) -> String {
    if truthy(facts) {
        format!(
            "\n---\n\nKNOWN FACTS (grouped by entity — {heading}):\n{}\n",
            render_facts(facts)
        )
    } else {
        String::new()
    }
}

fn dead_end_section(history: &[Round], threshold: usize, rule: &str) -> String {
    let ends = dead_ends(history, threshold);
    if ends.is_empty() {
        return String::new();
    }
    let lines: Vec<String> = ends.iter().map(|q| format!("  - {q}")).collect();
    format!(
        "\n---\n\nDEAD ENDS — the following questions have received \"I DON'T KNOW\" {threshold} or more times. {rule}\n\n{}\n",
        lines.join("\n")
    )
}

fn grounding_prompt(question: &str) -> String {
    fill(GROUNDING, &[("question", question)])
}

#[allow(clippy::too_many_arguments)]
fn entity_prompt(
    question: &str,
    history: &[Round],
    turns_remaining: usize,
    dead_end_threshold: usize,
    known_facts: &Value,
    candidates: &Value,
    is_first_turn: bool,
) -> String {
    let candidates_section = if truthy(candidates) {
        format!(
            "\n---\n\nCURRENT CANDIDATE ENTITIES (ranked by prior assessment — update these based on new evidence):\n{}\n",
            candidate_lines(candidates)
        )
    } else if is_first_turn {
        ENTITY_FIRST_TURN.to_owned()
    } else {
        String::new()
    };
    let streaks = idk_streaks(history);
    let streak_section = if streaks.is_empty() {
        String::new()
    } else {
        let lines: Vec<String> = streaks
            .iter()
            .map(|(name, n)| format!("  - {name}: {n} targeted IDK(s)"))
            .collect();
        format!(
            "\n---\n\nCANDIDATE IDK STREAKS (count of questions specifically targeting each candidate that returned \"I DON'T KNOW\" — use these when applying decay rules in Step 2):\n{}\n",
            lines.join("\n")
        )
    };
    let turns_warning = if turns_remaining <= 1 {
        format!(
            "\nIMPORTANT: You have {turns_remaining} turn(s) remaining in the entity-pinning phase. If turns_remaining is 0, you MUST set decision to \"exhaust\" regardless of confidence."
        )
    } else {
        format!("\nYou have {turns_remaining} turn(s) remaining in the entity-pinning phase.")
    };
    fill(
        ENTITY_PINNING,
        &[
            ("turns_warning", &turns_warning),
            (
                "known_facts_section",
                &known_facts_section(
                    known_facts,
                    "check that facts attributed to the same entity are consistent with one another",
                ),
            ),
            ("candidates_section", &candidates_section),
            (
                "dead_end_section",
                &dead_end_section(
                    history,
                    dead_end_threshold,
                    "Do NOT ask these again or generate close reformulations of them:",
                ),
            ),
            ("candidate_streak_section", &streak_section),
            ("question", question),
            ("history_str", &history_str(history)),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn answer_prompt(
    question: &str,
    history: &[Round],
    turns_remaining: usize,
    dead_end_threshold: usize,
    known_facts: &Value,
    entity: &str,
    entity_was_confirmed: bool,
    candidates: &Value,
) -> String {
    let entity_preamble = if entity_was_confirmed {
        format!(
            "The entity this question is about has been confirmed as: {entity}\n\nEvery sub-question you generate MUST embed the name \"{entity}\" directly. Never refer to it as \"the entity\", \"they\", \"it\", or any vague reference."
        )
    } else {
        format!(
            "The entity-pinning phase did not reach full confidence. The best candidate identified is: {entity}\n\nTreat this as a working hypothesis. Every sub-question you generate MUST embed the name \"{entity}\" directly. If answer-seeking questions for this candidate consistently return \"I DON'T KNOW\", consider pivoting to an alternative candidate via the entity_pivot field."
        )
    };
    let candidates_section = if truthy(candidates) {
        format!(
            "\n---\n\nALTERNATIVE CANDIDATES (available for pivot if current entity fails):\n{}\n",
            candidate_lines(candidates)
        )
    } else {
        String::new()
    };
    let turns_warning = if turns_remaining <= 1 {
        format!(
            "\nIMPORTANT: You have {turns_remaining} turn(s) remaining. If turns_remaining is 0, you MUST set decision to \"answer\" regardless of confidence."
        )
    } else {
        format!("\nYou have {turns_remaining} turn(s) remaining.")
    };
    fill(
        ANSWER_SEEKING,
        &[
            ("turns_warning", &turns_warning),
            ("entity_preamble", &entity_preamble),
            (
                "known_facts_section",
                &known_facts_section(
                    known_facts,
                    "verify that facts attributed to the same entity are mutually consistent before asking further questions",
                ),
            ),
            ("candidates_section", &candidates_section),
            (
                "dead_end_section",
                &dead_end_section(history, dead_end_threshold, "Do NOT ask these again:"),
            ),
            ("question", question),
            ("history_str", &history_str(history)),
            ("confirmed_entity", entity),
        ],
    )
}

fn final_prompt(
    template: &str,
    responses: &[Qa],
    question: &str,
    known_facts: &Value,
    known_entities: &[String],
) -> String {
    let qa_str = responses
        .iter()
        .map(|qa| format!("Q: {}\nA: {}", qa.question, qa.answer))
        .collect::<Vec<_>>()
        .join("\n\n");
    let facts_block = if truthy(known_facts) {
        format!(
            "\n### Established Facts (grouped by entity — anchor your constraint reasoning to these; facts under the same entity label must be mutually consistent):\n{}\n",
            render_facts(known_facts)
        )
    } else {
        String::new()
    };
    let entities_block = if known_entities.is_empty() {
        String::new()
    } else {
        let lines: Vec<String> = known_entities.iter().map(|e| format!("  - {e}")).collect();
        format!(
            "\n### Identified Entities (confirmed named entities — responses about these should be weighted more highly):\n{}\n",
            lines.join("\n")
        )
    };
    fill(
        template,
        &[
            ("original_question", question),
            ("known_facts_block", &facts_block),
            ("known_entities_block", &entities_block),
            ("qa_str", &qa_str),
        ],
    )
}

fn memory_prompt(question: &str) -> String {
    fill(MEMORY, &[("relf_qn", question)])
}

/// `[item['question'] for item in sub_questions]`; `None` where their code raises.
fn canonical_questions(subs: &Value) -> Option<Vec<String>> {
    subs.as_array()?
        .iter()
        .map(|item| get(item, "question").map(py_str))
        .collect()
}

// ----------------------------------------------------------------------------------------
// The protocol (process_single_question).

pub(crate) struct Ctx<'a> {
    pub executive: &'a Chat,
    pub memory: &'a Chat,
    pub opts: &'a Options<'a>,
}

#[derive(Default)]
struct Usage {
    llm: Duration,
    memory: Duration,
    calls: u32,
    tokens_in: u64,
    tokens_out: u64,
    memory_calls: u32,
    memory_in: u64,
    memory_out: u64,
    /// Every executive call: phase, turn, raw reply.
    log: Vec<Value>,
}

/// One attempt: the final answer, or the protocol error that ended it (their code retries
/// the question on those).
struct Attempt {
    result: std::result::Result<(String, String), String>,
    raw_final: String,
    trace: Value,
}

impl Ctx<'_> {
    async fn executive(
        &self,
        prompt: &str,
        temperature: f64,
        phase: &str,
        u: &mut Usage,
    ) -> Result<String> {
        let start = Instant::now();
        let reply = self
            .executive
            .complete_with(
                &[json!({"role": "user", "content": prompt})],
                temperature,
                EXECUTIVE_MAX_TOKENS,
                &json!({"top_p": EXECUTIVE_TOP_P}),
            )
            .await?;
        u.llm += start.elapsed();
        u.calls += 1;
        u.tokens_in += reply.input_tokens;
        u.tokens_out += reply.output_tokens;
        u.log.push(json!({"phase": phase, "reply": reply.content}));
        Ok(reply.content)
    }

    /// Asks the memory every question at once; its raw reply is the answer.
    async fn ask_memory(
        &self,
        questions: Vec<String>,
        temperature: f64,
        u: &mut Usage,
    ) -> Result<Vec<Qa>> {
        let start = Instant::now();
        let sampling = memory_sampling();
        let replies = try_join_all(questions.iter().map(|q| {
            let messages = [json!({"role": "user", "content": memory_prompt(q)})];
            let sampling = &sampling;
            async move {
                self.memory
                    .complete_with(&messages, temperature, MEMORY_MAX_TOKENS, sampling)
                    .await
            }
        }))
        .await?;
        u.memory += start.elapsed();
        let mut out = Vec::with_capacity(questions.len());
        for (question, reply) in questions.into_iter().zip(replies) {
            u.memory_calls += 1;
            u.memory_in += reply.input_tokens;
            u.memory_out += reply.output_tokens;
            out.push(Qa {
                question,
                answer: reply.content,
            });
        }
        Ok(out)
    }

    async fn attempt(&self, question: &str, u: &mut Usage) -> Result<Attempt> {
        let o = self.opts;
        let t = TEMPERATURES;
        let mut history: Vec<Round> = Vec::new();
        let mut flat: Vec<Qa> = Vec::new();
        let mut known_facts = json!([]);
        let mut candidates = json!([]);
        let failed = |e: &str, history: &[Round]| Attempt {
            result: Err(e.to_owned()),
            raw_final: String::new(),
            trace: json!({"error": e, "history": history}),
        };

        // Turn 0: grounding.
        let raw = self
            .executive(
                &grounding_prompt(question),
                t.executive_grounding,
                "grounding",
                u,
            )
            .await?;
        let Some(items) =
            first_json::<Value>(&raw).and_then(|c| get(&c, "grounding_questions").cloned())
        else {
            return Ok(failed("Turn 0 failed: no grounding_questions", &history));
        };
        let items = match items.as_array() {
            // A list of plain strings is accepted as questions.
            Some(a) if a.first().is_some_and(Value::is_string) => {
                Value::Array(a.iter().map(|q| json!({"question": q})).collect())
            }
            Some(_) => items,
            None => {
                return Ok(failed(
                    "Turn 0 failed: grounding_questions is not a list",
                    &history,
                ));
            }
        };
        let Some(questions) = canonical_questions(&items) else {
            return Ok(failed(
                "Turn 0 failed: a grounding question has no text",
                &history,
            ));
        };
        let answers = self.ask_memory(questions, t.memory_grounding, u).await?;
        flat.extend(answers.iter().cloned());
        history.push(Round {
            round: 0,
            phase: "grounding",
            sm_responses: answers,
            sub_questions_raw: None,
            raw_lm_response: None,
        });

        // Phase 1: entity pinning.
        let mut entity: Option<String> = None;
        let mut confirmed = false;
        let mut stopped = false; // Python's for-else: no break → fall back to the best candidate
        for turn in 0..o.max_entity_turns {
            let prompt = entity_prompt(
                question,
                &history,
                o.max_entity_turns - turn - 1,
                o.dead_end_threshold,
                &known_facts,
                &candidates,
                turn == 0,
            );
            let raw = self
                .executive(&prompt, t.executive_entity, "entity_pinning", u)
                .await?;
            let Some(c) = first_json::<Value>(&raw) else {
                history.push(Round {
                    round: history.len(),
                    phase: "entity_pinning",
                    sm_responses: vec![],
                    sub_questions_raw: None,
                    raw_lm_response: Some(raw),
                });
                continue;
            };
            if let Some(v) = get(&c, "known_facts") {
                known_facts = v.clone();
            }
            if let Some(v) = get(&c, "candidate_entities") {
                candidates = v.clone();
            }
            let flag = get(&c, "entity_confirmed").is_some_and(truthy);
            let name = get(&c, "confirmed_entity").filter(|v| truthy(v));
            let decision = get(&c, "decision").cloned().unwrap_or(json!("exhaust"));
            let subs = get(&c, "sub_questions").cloned().unwrap_or(json!([]));
            if let (true, Some(name)) = (flag, name) {
                entity = Some(py_str(name));
                confirmed = true;
                stopped = true;
                break;
            }
            if decision == "exhaust" || !truthy(&subs) {
                entity = pick_best(&candidates);
                stopped = true;
                break;
            }
            let Some(qs) = canonical_questions(&subs) else {
                stopped = true; // their code: exception → phase ends, no entity
                break;
            };
            let answers = self.ask_memory(qs, t.memory_entity, u).await?;
            flat.extend(answers.iter().cloned());
            history.push(Round {
                round: history.len(),
                phase: "entity_pinning",
                sm_responses: answers,
                sub_questions_raw: Some(as_list(&subs).to_vec()),
                raw_lm_response: None,
            });
        }
        if !stopped {
            entity = pick_best(&candidates);
        }

        // Phase 2: answer seeking (skipped when no candidate at all).
        if let Some(entity) = entity.as_mut() {
            for turn in 0..o.max_answer_turns {
                let prompt = answer_prompt(
                    question,
                    &history,
                    o.max_answer_turns - turn - 1,
                    o.dead_end_threshold,
                    &known_facts,
                    entity,
                    confirmed,
                    &candidates,
                );
                let raw = self
                    .executive(&prompt, t.executive_answer, "answer_seeking", u)
                    .await?;
                let Some(c) = first_json::<Value>(&raw) else {
                    history.push(Round {
                        round: history.len(),
                        phase: "answer_seeking",
                        sm_responses: vec![],
                        sub_questions_raw: None,
                        raw_lm_response: Some(raw),
                    });
                    continue;
                };
                if let Some(v) = get(&c, "known_facts") {
                    known_facts = v.clone();
                }
                let decision = get(&c, "decision").cloned().unwrap_or(json!("answer"));
                let subs = get(&c, "sub_questions").cloned().unwrap_or(json!([]));
                if let Some(pivot) = get(&c, "entity_pivot").filter(|p| truthy(p)) {
                    let pivot = py_str(pivot);
                    if pivot != *entity {
                        *entity = pivot;
                        confirmed = false;
                    }
                }
                if decision == "answer" || !truthy(&subs) {
                    break;
                }
                let Some(qs) = canonical_questions(&subs) else {
                    break;
                };
                let answers = self.ask_memory(qs, t.memory_answer, u).await?;
                flat.extend(answers.iter().cloned());
                history.push(Round {
                    round: history.len(),
                    phase: "answer_seeking",
                    sm_responses: answers,
                    sub_questions_raw: None,
                    raw_lm_response: None,
                });
            }
        }

        // Final synthesis from every memory answer that is not "I don't know".
        let kept: Vec<Qa> = flat
            .into_iter()
            .filter(|qa| !dont_know(&qa.answer))
            .collect();
        let entities: Vec<String> = entity.iter().filter(|e| !e.is_empty()).cloned().collect();
        let prompt = final_prompt(
            &o.variant.final_template(),
            &kept,
            question,
            &known_facts,
            &entities,
        );
        let raw = self
            .executive(&prompt, t.executive_final, "final", u)
            .await?;
        let trace = json!({
            "history": history,
            "confirmed_entity": entity,
            "entity_was_confirmed": confirmed,
            "final_known_facts": known_facts,
        });
        let parsed = first_json::<Value>(&raw);
        let field = |k: &str| parsed.as_ref().and_then(|c| get(c, k)).cloned();
        let result = match (field("final_answer"), field("justification")) {
            (Some(a), Some(j)) => {
                let text = |v: Value| {
                    if v.is_null() {
                        String::new()
                    } else {
                        py_str(&v)
                    }
                };
                Ok((text(a), text(j)))
            }
            _ => Err("Final answer generation failed: no final_answer / justification".to_owned()),
        };
        Ok(Attempt {
            result,
            raw_final: raw,
            trace,
        })
    }

    async fn extract(
        &self,
        question: &str,
        answer: &str,
        u: &mut Usage,
    ) -> Result<(String, Duration)> {
        let start = Instant::now();
        let messages = [
            json!({"role": "system", "content": EXTRACT_PROMPT}),
            json!({"role": "user", "content": format!("Question: {question}\nSystem's answer: {answer}")}),
        ];
        let reply = self.executive.complete_json(&messages, 0.0, 100).await?;
        u.calls += 1;
        u.tokens_in += reply.input_tokens;
        u.tokens_out += reply.output_tokens;
        let short = first_json::<Value>(&reply.content)
            .and_then(|v| get(&v, "short_answer").map(py_str))
            .unwrap_or_default();
        Ok((short.trim().to_owned(), start.elapsed()))
    }
}

pub(crate) async fn answer_one(cx: &Ctx<'_>, q: &Question) -> Result<Record> {
    let t0 = Instant::now();
    let mut u = Usage::default();
    let mut attempts = Vec::new();
    let mut last = None;
    for _ in 0..ATTEMPTS {
        let a = cx.attempt(&q.question, &mut u).await?;
        let ok = a.result.is_ok();
        attempts.push(json!({"error": a.result.as_ref().err(), "trace": a.trace}));
        last = Some(a);
        if ok {
            break;
        }
    }
    let last = last.expect("at least one attempt");
    let protocol_ms = t0.elapsed();
    // After 3 failed attempts their code records an empty answer (scored as wrong).
    let (answer, justification) = last.result.clone().unwrap_or_default();
    let (short, extract_time) = if answer.trim().is_empty() {
        (String::new(), Duration::ZERO)
    } else {
        cx.extract(&q.question, &answer, &mut u).await?
    };
    let ms = |d: Duration| Some(d.as_millis() as u64);
    Ok(Record {
        qid: q.qid.clone(),
        config: cx.opts.config.to_owned(),
        answer: answer.trim().to_owned(),
        short_answer: Some(short),
        abstained: false, // MeMo has no abstention channel: declining is in the text
        fallback: false,
        latency_ms: Latency {
            llm: ms(u.llm),
            memory: ms(u.memory),
            extract: ms(extract_time),
            total: (protocol_ms + extract_time).as_millis() as u64,
            ..Default::default()
        },
        llm_calls: u.calls,
        input_tokens: u.tokens_in,
        output_tokens: u.tokens_out,
        memory_calls: Some(u.memory_calls),
        memory_input_tokens: Some(u.memory_in),
        memory_output_tokens: Some(u.memory_out),
        explanation: Some(justification).filter(|j| !j.is_empty()),
        raw_output: last.raw_final,
        trace: Some(json!({"attempts": attempts, "executive_replies": u.log})),
        ..Default::default()
    })
}

pub(crate) fn settings(cx: &Ctx<'_>, n: usize, memory_file: &str) -> Value {
    let o = cx.opts;
    json!({
        "config": o.config,
        "method": "MeMo structured multi-turn protocol (port of github.com/arunv3rma/MeMo @ a679d32, evaluation_pipeline/structured_multi_turn)",
        "variant": o.variant.name(),
        "final_instruction_7": match o.variant {
            Variant::Faithful => GENERAL_KNOWLEDGE_RULE,
            Variant::SourcesOnly => SOURCES_ONLY_RULE,
        },
        "max_entity_turns": o.max_entity_turns,
        "max_answer_turns": o.max_answer_turns,
        "dead_end_threshold": o.dead_end_threshold,
        "attempts_per_question": ATTEMPTS,
        "temperatures": TEMPERATURES,
        "executive_top_p": EXECUTIVE_TOP_P,
        "executive_max_tokens": EXECUTIVE_MAX_TOKENS,
        "executive_model": cx.executive.model(),
        "executive_thinking": cx.executive.thinking(),
        "memory_model": cx.memory.model(),
        "memory_file": memory_file,
        "memory_sampling": memory_sampling(),
        "memory_max_tokens": MEMORY_MAX_TOKENS,
        "short_answer_prompt": EXTRACT_PROMPT,
        "subset_size": n,
    })
}

pub async fn run(
    executive: &Chat,
    memory: &Chat,
    questions: &[Question],
    n: usize,
    opts: Options<'_>,
) -> Result<()> {
    let cx = Ctx {
        executive,
        memory,
        opts: &opts,
    };
    let memory_file = memory.server_file().await?;
    let mut file = AnswerFile::open_run(
        opts.results_dir,
        opts.config,
        &settings(&cx, n, &memory_file),
    )?;
    println!(
        "{} (MeMo {}, memory {memory_file}, executive {})",
        opts.config,
        opts.variant.name(),
        executive.model()
    );
    answer_all(&mut file, questions, opts.concurrency, |q| {
        answer_one(&cx, q)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_follows_fstring_rules() {
        assert_eq!(fill("{{a}} {a} }}{{", &[("a", "{b}")]), "{a} {b} }{");
    }

    #[test]
    fn sources_only_replaces_exactly_the_general_knowledge_rule() {
        assert_eq!(FINAL_ANSWER.matches(GENERAL_KNOWLEDGE_RULE).count(), 1);
        let t = Variant::SourcesOnly.final_template();
        assert!(!t.contains("general knowledge") && t.contains(SOURCES_ONLY_RULE));
        assert_eq!(
            t.len() as isize - FINAL_ANSWER.len() as isize,
            SOURCES_ONLY_RULE.len() as isize - GENERAL_KNOWLEDGE_RULE.len() as isize
        );
    }

    #[test]
    fn python_semantics() {
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!(1)), "1");
        assert!(!truthy(&json!([])) && truthy(&json!("x")) && !truthy(&json!(0)));
        let cands =
            json!([{"name": "B", "rank": 2}, {"name": "A", "rank": 1}, {"name": "C", "rank": 1}]);
        assert_eq!(pick_best(&cands).as_deref(), Some("A")); // ties keep the given order
        assert_eq!(pick_best(&json!([{"rank": 1}])), None);
        assert_eq!(pick_best(&json!([])), None);
    }

    /// Every prompt matches, byte for byte, the one MeMo's own Python code builds from the
    /// same state (fixtures from scripts/make_memo_prompt_fixtures.py).
    #[test]
    fn prompts_match_memos_python() {
        let fixtures: Value =
            serde_json::from_str(include_str!("memo_prompts/fixtures.json")).unwrap();
        let history = |c: &Value| -> Vec<Round> {
            as_list(&c["history"])
                .iter()
                .map(|e| Round {
                    round: e["round"].as_u64().unwrap() as usize,
                    phase: match e["phase"].as_str().unwrap() {
                        "grounding" => "grounding",
                        "entity_pinning" => "entity_pinning",
                        "answer_seeking" => "answer_seeking",
                        p => panic!("phase {p}"),
                    },
                    sm_responses: as_list(&e["sm_responses"])
                        .iter()
                        .map(|r| Qa {
                            question: r["question"].as_str().unwrap().into(),
                            answer: r["answer"].as_str().unwrap().into(),
                        })
                        .collect(),
                    sub_questions_raw: e.get("sub_questions_raw").map(|s| as_list(s).to_vec()),
                    raw_lm_response: e["raw_lm_response"].as_str().map(Into::into),
                })
                .collect()
        };
        let n = |c: &Value, k: &str| c[k].as_u64().unwrap() as usize;
        let s = |c: &Value, k: &str| c[k].as_str().unwrap().to_owned();
        let cases = as_list(&fixtures["cases"]);
        assert_eq!(cases.len(), 14);
        for c in cases {
            let got: Value = match c["kind"].as_str().unwrap() {
                "entity" => json!(entity_prompt(
                    &s(c, "question"),
                    &history(c),
                    n(c, "turns_remaining"),
                    n(c, "dead_end_threshold"),
                    &c["known_facts"],
                    &c["candidates"],
                    c["is_first_turn"].as_bool().unwrap(),
                )),
                "answer" => json!(answer_prompt(
                    &s(c, "question"),
                    &history(c),
                    n(c, "turns_remaining"),
                    n(c, "dead_end_threshold"),
                    &c["known_facts"],
                    &s(c, "entity"),
                    c["entity_was_confirmed"].as_bool().unwrap(),
                    &c["candidates"],
                )),
                "final" => {
                    let responses: Vec<Qa> = as_list(&c["responses"])
                        .iter()
                        .map(|r| Qa {
                            question: s(r, "question"),
                            answer: s(r, "answer"),
                        })
                        .collect();
                    let entities: Vec<String> =
                        as_list(&c["known_entities"]).iter().map(py_str).collect();
                    // Their kept-answers filter is applied by the caller.
                    json!(final_prompt(
                        FINAL_ANSWER,
                        &responses,
                        &s(c, "question"),
                        &c["known_facts"],
                        &entities,
                    ))
                }
                "grounding" => json!(grounding_prompt(&s(c, "question"))),
                "memory" => json!(memory_prompt(&s(c, "question"))),
                "pick_best" => json!(pick_best(&c["candidates"])),
                k => panic!("kind {k}"),
            };
            assert_eq!(got, c["expected"], "case {}", c["name"]);
        }
    }
}

//! The question set every configuration answers, and the answer files it writes.
//!
//! One `results/<config>/answers.jsonl` per configuration (NarrativeQA: `results/narrativeqa/<config>/`), one line per question:
//! `{qid, config, answer, abstained, fallback, latency_ms, llm_calls, input_tokens,
//! output_tokens, …}` (scored by python/eval). Runs are resumable: questions already in
//! the file are skipped and new answers are appended as they arrive, so a crash or Ctrl-C
//! loses nothing and a question is never written twice.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use std::future::Future;

use anyhow::{Context, Result, ensure};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::dataset::Dataset;

#[derive(Clone, Deserialize)]
pub struct Question {
    pub qid: String,
    pub question: String,
}

/// The first `n` answerable questions (MeMo's order) + the dataset's unanswerable ones
/// (MuSiQue: 50; NarrativeQA: none). `data_dir` is the dataset's folder. Also returns how
/// many answerable questions were taken: fewer than `n` when the dataset is smaller.
pub fn expected(data_dir: &Path, dataset: Dataset, n: usize) -> Result<(Vec<Question>, usize)> {
    let read = |name: &str| -> Result<Vec<Question>> {
        fs::read_to_string(data_dir.join(name))
            .with_context(|| format!("read {name}"))?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| Ok(serde_json::from_str(l)?))
            .collect()
    };
    let mut qs: Vec<Question> = read("questions.jsonl")?.into_iter().take(n).collect();
    let taken = qs.len();
    if let Some(file) = dataset.unanswerable_file() {
        qs.extend(read(file)?);
    }
    Ok((qs, taken))
}

/// The latency of each component of one answer, in milliseconds.
#[derive(Serialize, Default)]
pub struct Latency {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retrieve: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub llm: Option<u64>,
    /// Calls to a memory model (MeMo), wall time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<u64>,
    /// The extra call that extracts a short answer for EM/F1 from a long one: part of the
    /// measurement, not of the system, so subtract it when comparing latencies.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extract: Option<u64>,
    pub total: u64,
}

#[derive(Serialize, Default)]
pub struct Record {
    pub qid: String,
    pub config: String,
    /// Short answer, scored by EM/F1 and the judge. Empty when the system abstains.
    /// Systems that answer in sentences (MeMo) keep their own answer here, judged as is,
    /// and put an extracted short answer in `short_answer`.
    pub answer: String,
    /// Short answer extracted from a sentence-style `answer`, used for EM/F1 only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub short_answer: Option<String>,
    pub abstained: bool,
    pub fallback: bool,
    pub latency_ms: Latency,
    /// Executive calls and tokens.
    pub llm_calls: u32,
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Memory model calls and tokens (MeMo, memory-guided RAG).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_calls: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_output_tokens: Option<u64>,
    /// Longer text accompanying the answer (reasoning, why it abstained); never scored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explanation: Option<String>,
    /// Passage IDs the system cites for its answer (scored by support F1). Absent for
    /// configurations that never cite, so they are not averaged in as 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sources: Option<Vec<String>>,
    /// Search queries issued, in order (multi-turn retrieval).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queries: Option<Vec<String>>,
    /// Retrieval turns used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns: Option<u32>,
    /// Retrieved passage IDs in rank order (diagnostics; not the cited sources).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retrieved: Option<Vec<String>>,
    /// Raw model output, kept for auditing the answer extraction.
    pub raw_output: String,
    /// Full trace of a multi-step protocol (every call and reply), written to
    /// `traces.jsonl` next to the answers rather than into them.
    #[serde(skip)]
    pub trace: Option<Value>,
}

pub struct AnswerFile {
    path: PathBuf,
    done: HashSet<String>,
    out: BufWriter<File>,
    traces: Option<BufWriter<File>>,
}

impl AnswerFile {
    /// Opens `results/<config>/answers.jsonl` for appending; remembers the qids already there.
    pub fn open(results_dir: &Path, config: &str) -> Result<Self> {
        let dir = results_dir.join(config);
        fs::create_dir_all(&dir)?;
        let path = dir.join("answers.jsonl");
        let mut done = HashSet::new();
        if path.exists() {
            for line in fs::read_to_string(&path)?
                .lines()
                .filter(|l| !l.trim().is_empty())
            {
                let v: Value = serde_json::from_str(line)
                    .with_context(|| format!("corrupt line in {}", path.display()))?;
                done.insert(v["qid"].as_str().unwrap_or_default().to_owned());
            }
        }
        let out = BufWriter::new(OpenOptions::new().create(true).append(true).open(&path)?);
        Ok(Self {
            path,
            done,
            out,
            traces: None,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_done(&self, qid: &str) -> bool {
        self.done.contains(qid)
    }

    /// Appends one record and flushes it to disk at once.
    ///
    /// Refuses a record flagged `abstained` that also has answer text: an abstention leaves
    /// `answer` empty and puts any text in `explanation`. The scorer judges any answer text,
    /// whatever the flag says, so such a record would be scored as an answer.
    pub fn write(&mut self, rec: &Record) -> Result<()> {
        ensure!(
            !rec.abstained || rec.answer.trim().is_empty(),
            "{}: abstained with a non-empty answer ({:?}); put the text in `explanation`",
            rec.qid,
            rec.answer
        );
        if !self.done.insert(rec.qid.clone()) {
            anyhow::bail!("{} answered twice", rec.qid);
        }
        // The trace goes first: every recorded answer has one. A crash between the two
        // writes leaves a trace without an answer; the re-run appends a newer one (readers
        // keep the last trace per qid).
        if let Some(trace) = &rec.trace {
            if self.traces.is_none() {
                let path = self.path.with_file_name("traces.jsonl");
                let f = OpenOptions::new().create(true).append(true).open(path)?;
                self.traces = Some(BufWriter::new(f));
            }
            let w = self.traces.as_mut().expect("opened above");
            serde_json::to_writer(
                &mut *w,
                &serde_json::json!({"qid": rec.qid, "trace": trace}),
            )?;
            w.write_all(b"\n")?;
            w.flush()?;
        }
        serde_json::to_writer(&mut self.out, rec)?;
        self.out.write_all(b"\n")?;
        self.out.flush()?;
        Ok(())
    }
}

impl AnswerFile {
    /// Opens the answers file of a run and pins its settings: `settings.json` is written
    /// next to the answers on the first run; resuming with different settings is refused,
    /// so one answers file never mixes two setups.
    pub fn open_run(results_dir: &Path, config: &str, settings: &Value) -> Result<Self> {
        let file = Self::open(results_dir, config)?;
        let path = file.path().with_file_name("settings.json");
        if path.exists() {
            let stored: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
            ensure!(
                &stored == settings,
                "{} exists with different settings; use another --config or delete the folder.\nstored: {stored}\nnow:    {settings}",
                path.display()
            );
        } else {
            fs::write(&path, serde_json::to_string_pretty(settings)? + "\n")?;
        }
        Ok(file)
    }
}

/// Answers every question not yet in the file, `concurrency` at a time, appending each
/// record as soon as it is ready. A failed question is reported and skipped (re-run to
/// retry it); the run then ends with an error.
pub async fn answer_all<'q, F, Fut>(
    file: &mut AnswerFile,
    questions: &'q [Question],
    concurrency: usize,
    answer: F,
) -> Result<()>
where
    F: Fn(&'q Question) -> Fut,
    Fut: Future<Output = Result<Record>>,
{
    let todo: Vec<&Question> = questions.iter().filter(|q| !file.is_done(&q.qid)).collect();
    println!(
        "{} questions, {} already answered, {} to do",
        questions.len(),
        questions.len() - todo.len(),
        todo.len()
    );
    let total = todo.len();
    let (mut done, mut failed) = (0usize, Vec::new());
    let mut stream = futures::stream::iter(todo.into_iter().map(|q| {
        let fut = answer(q);
        async move { (q, fut.await) }
    }))
    .buffer_unordered(concurrency);
    while let Some((q, result)) = stream.next().await {
        match result {
            Ok(rec) => {
                file.write(&rec)?;
                done += 1;
                if done % 50 == 0 || done == total {
                    println!("  {done}/{total}");
                }
            }
            Err(e) => {
                eprintln!("  ! {}: {e:#}", q.qid);
                failed.push(q.qid.clone());
            }
        }
    }
    println!("written: {}", file.path().display());
    ensure!(
        failed.is_empty(),
        "{} questions failed; re-run to retry them",
        failed.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(qid: &str, answer: &str, abstained: bool) -> Record {
        Record {
            qid: qid.into(),
            answer: answer.into(),
            abstained,
            ..Default::default()
        }
    }

    #[test]
    fn write_refuses_abstention_with_text_and_duplicates() {
        let dir = std::env::temp_dir().join(format!("answers-test-{}", std::process::id()));
        let mut f = AnswerFile::open(&dir, "c").unwrap();
        let err = f.write(&record("q1", "I don't know", true)).unwrap_err();
        assert!(
            err.to_string()
                .contains("abstained with a non-empty answer")
        );
        f.write(&record("q1", "", true)).unwrap(); // the refused record did not count as done
        f.write(&record("q2", " ", true)).unwrap();
        f.write(&record("q3", "Paris", false)).unwrap();
        assert!(f.write(&record("q3", "Lyon", false)).is_err());
        let lines = fs::read_to_string(f.path()).unwrap().lines().count();
        assert_eq!(lines, 3);
        fs::remove_dir_all(&dir).unwrap();
    }
}

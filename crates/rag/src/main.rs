//! Retrieval-augmented generation baselines: indexing and (later) the RAG configurations.
//!
//!     cargo run --release -p rag -- index        # build or update the retrieval index
//!     cargo run --release -p rag -- recall       # recall of supporting paragraphs in the top-k
//!     cargo run --release -p rag -- simple       # simple RAG as in the MeMo paper → results/<config>/
//!     cargo run --release -p rag -- tuned        # tuned RAG (rerank, multi-turn, citations) → results/<config>/
//!     cargo run --release -p rag -- memo         # MeMo's protocol with its memory model → results/<config>/
//!     cargo run --release -p rag -- latency results/<config>…   # latency, one question at a time
//!
//! `--dataset narrativeqa` (any command but recall and latency): NarrativeQA instead of
//! MuSiQue, from data/narrativeqa/ into results/narrativeqa/, with its own database and
//! query instruction (NARRATIVEQA_DATABASE_URL, NARRATIVEQA_EMBEDDING_QUERY_INSTRUCTION;
//! see dataset.rs).
//!
//! Configuration comes from `.env` (see .env.example): DATABASE_URL, EMBEDDING_BASE_URL,
//! EMBEDDING_MODEL, EMBEDDING_QUERY_INSTRUCTION, RERANKER_*, EXECUTIVE_* and SUBSET_SIZE,
//! RESULTS_DIR, MEMO_OFFICIAL_* and MEMO_* (MeMo's budgets).

mod answers;
mod chat;
mod dataset;
mod embed;
mod index;
mod latency;
mod memo;
mod recall;
mod rerank;
mod retrieve;
mod simple;
mod tuned;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sqlx::postgres::PgPoolOptions;

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "data")]
    data_dir: PathBuf,
    /// Benchmark: musique (data/, results/) or narrativeqa (data/narrativeqa/,
    /// results/narrativeqa/, and NARRATIVEQA_DATABASE_URL and
    /// NARRATIVEQA_EMBEDDING_QUERY_INSTRUCTION instead of the unprefixed ones).
    #[arg(long, value_enum, default_value = "musique", global = true)]
    dataset: dataset::Dataset,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Load the corpus into Postgres and embed every passage missing a vector.
    Index {
        /// Clear and rebuild all vectors when the embedding model changed.
        #[arg(long)]
        reembed: bool,
    },
    /// Recall of the gold supporting paragraphs in the top-k, per index variant (no LLM).
    Recall {
        /// Number of questions (MeMo's order); default SUBSET_SIZE, else 1000.
        #[arg(long)]
        n: Option<usize>,
        #[arg(long, value_delimiter = ',', default_value = "2,5,9,20")]
        k: Vec<usize>,
        /// Retrieval variants to compare (see `recall.rs`).
        #[arg(long, value_delimiter = ',', default_value = recall::DEFAULT_VARIANTS)]
        variants: Vec<String>,
        /// Hybrid candidates given to the reranker.
        #[arg(long, default_value_t = 50)]
        candidates: usize,
    },
    /// Simple RAG as in the MeMo paper: top-k dense passages → one executive call.
    Simple {
        /// Index to retrieve from (paper = the paper's duplicated index).
        #[arg(long, value_enum, default_value = "paper")]
        index: retrieve::Index,
        /// Passages given to the executive (the paper's baselines: 9).
        #[arg(long, default_value_t = 9)]
        k: usize,
        /// Name of the results folder; default `rag-simple-<index>-k<k>`.
        #[arg(long)]
        config: Option<String>,
        /// Number of questions (MeMo's order); default SUBSET_SIZE, else 1000 (NarrativeQA
        /// has 293). MuSiQue's 50 unanswerable questions are always added.
        #[arg(long)]
        n: Option<usize>,
        /// Questions in flight at once.
        #[arg(long, default_value_t = 4)]
        concurrency: usize,
    },
    /// Tuned RAG: dense → rerank → multi-turn executive that cites passages and may abstain.
    Tuned {
        /// New passages added to the context per turn.
        #[arg(long, default_value_t = 9)]
        k: usize,
        /// Dense candidates reranked per turn.
        #[arg(long, default_value_t = 20)]
        candidates: usize,
        /// Retrieval turns; default EXECUTIVE_MAX_TURNS, else 3.
        #[arg(long)]
        max_turns: Option<u32>,
        /// Name of the results folder.
        #[arg(long, default_value = "rag-tuned")]
        config: String,
        /// Number of questions (MeMo's order); default SUBSET_SIZE, else 1000 (NarrativeQA
        /// has 293).
        #[arg(long)]
        n: Option<usize>,
        /// Questions in flight at once.
        #[arg(long, default_value_t = 4)]
        concurrency: usize,
        /// System prompt: standard, or evidence (write the chain of facts first).
        #[arg(long, value_enum, default_value = "standard")]
        prompt: tuned::Prompt,
        /// Corpus searched: memory (the paper's benchmark corpus) or full (MuSiQue: all 11,655
        /// paragraphs; NarrativeQA: the same as memory).
        #[arg(long, value_enum, default_value = "memory")]
        index: retrieve::Index,
    },
    /// MeMo: the executive questions MeMo's memory model through their 3-stage protocol.
    Memo {
        /// faithful (their prompts) or sources-only (no general knowledge in the final answer).
        #[arg(long, value_enum)]
        variant: memo::Variant,
        /// Name of the results folder; default `memo-<variant>`.
        #[arg(long)]
        config: Option<String>,
        /// Number of the 1,000 questions; default SUBSET_SIZE, else 1000.
        #[arg(long)]
        n: Option<usize>,
        /// Questions in flight at once.
        #[arg(long, default_value_t = 8)]
        concurrency: usize,
        /// Trial runs: answer only the first N questions (answerable first). Only into a
        /// `scratch-*` folder, so a partial run never mixes with a real one.
        #[arg(long)]
        questions: Option<usize>,
    },
    /// Latency: configurations answer a sample of questions one at a time, interleaved
    /// (see latency.rs). Each is rebuilt from its accuracy run's settings.json.
    Latency {
        /// Results folders of the configurations to time.
        #[arg(required = true)]
        folders: Vec<PathBuf>,
        /// Questions in the sample.
        #[arg(long, default_value_t = 100)]
        n: usize,
        /// Take every n-th of the 1,000 questions.
        #[arg(long, default_value_t = 10)]
        every: usize,
        /// Output folder for this session; must not exist yet.
        #[arg(long)]
        out: PathBuf,
    },
}

fn subset_size(n: Option<usize>) -> usize {
    n.unwrap_or_else(|| {
        std::env::var("SUBSET_SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000)
    })
}

/// The dataset's retrieval store, for the commands that search (MeMo's protocol does not).
async fn connect(dataset: dataset::Dataset) -> Result<sqlx::PgPool> {
    PgPoolOptions::new()
        .max_connections(8)
        .connect(&env(&dataset.env_var("DATABASE_URL"))?)
        .await
        .context("cannot reach Postgres: is it running? (scripts/db.sh up)")
}

fn env(key: &str) -> Result<String> {
    std::env::var(key).with_context(|| format!("{key} not set (see .env.example)"))
}

#[tokio::main]
async fn main() -> Result<()> {
    // A missing .env is fine (variables may come from the shell); a malformed one is not.
    match dotenvy::dotenv() {
        Ok(_) => {}
        Err(e) if e.not_found() => {}
        Err(e) => return Err(e).context("cannot parse .env"),
    }
    let cli = Cli::parse();
    let dataset = cli.dataset;
    let data_dir = dataset.data_dir(&cli.data_dir);
    let results_dir = dataset.results_dir(&PathBuf::from(
        std::env::var("RESULTS_DIR").unwrap_or_else(|_| "results".into()),
    ));

    match cli.command {
        Command::Index { reembed } => {
            let pool = connect(dataset).await?;
            let embedder = embed::Embedder::from_env()?;
            let instruction = env(&dataset.env_var("EMBEDDING_QUERY_INSTRUCTION"))?;
            index::run(
                &pool,
                &embedder,
                index::Options {
                    dataset,
                    data_dir: &data_dir,
                    reembed,
                    query_instruction: &instruction,
                },
            )
            .await
        }
        Command::Recall {
            n,
            k,
            variants,
            candidates,
        } => {
            anyhow::ensure!(
                dataset == dataset::Dataset::Musique,
                "recall needs gold supporting passages: MuSiQue only"
            );
            let pool = connect(dataset).await?;
            let embedder = embed::Embedder::from_env()?;
            let instruction = index::query_setup(
                &pool,
                dataset,
                &embedder,
                &env(&dataset.env_var("EMBEDDING_QUERY_INSTRUCTION"))?,
            )
            .await?;
            let reranker = if variants.iter().any(|v| v.ends_with("-rerank")) {
                Some(rerank::Reranker::from_env()?)
            } else {
                None
            };
            recall::run(
                &pool,
                &embedder,
                reranker.as_ref(),
                &data_dir,
                recall::Options {
                    n: subset_size(n),
                    ks: &k,
                    variants: &variants,
                    candidates,
                    instruction: &instruction,
                },
            )
            .await
        }
        Command::Simple {
            index,
            k,
            config,
            n,
            concurrency,
        } => {
            let pool = connect(dataset).await?;
            let embedder = embed::Embedder::from_env()?;
            let instruction = index::query_setup(
                &pool,
                dataset,
                &embedder,
                &env(&dataset.env_var("EMBEDDING_QUERY_INSTRUCTION"))?,
            )
            .await?;
            let chat = chat::Chat::from_env()?;
            let (questions, n) = answers::expected(&data_dir, dataset, subset_size(n))?;
            let config = config.unwrap_or_else(|| format!("rag-simple-{}-k{k}", index.name()));
            simple::run(
                &pool,
                &embedder,
                &chat,
                &questions,
                n,
                dataset,
                simple::Options {
                    index,
                    k,
                    config: &config,
                    concurrency,
                    instruction: &instruction,
                    results_dir: &results_dir,
                },
            )
            .await
        }
        Command::Tuned {
            k,
            candidates,
            max_turns,
            config,
            n,
            concurrency,
            prompt,
            index,
        } => {
            let pool = connect(dataset).await?;
            // The tuned RAG embeds and shows passages as "title\ntext"; the paper indexes are
            // text-only embeddings (and `paper` has duplicates).
            anyhow::ensure!(
                matches!(index, retrieve::Index::Memory | retrieve::Index::Full),
                "the tuned RAG searches the memory or full index, not {}",
                index.name()
            );
            let embedder = embed::Embedder::from_env()?;
            let instruction = index::query_setup(
                &pool,
                dataset,
                &embedder,
                &env(&dataset.env_var("EMBEDDING_QUERY_INSTRUCTION"))?,
            )
            .await?;
            let reranker = rerank::Reranker::from_env()?;
            let chat = chat::Chat::from_env()?;
            let max_turns = max_turns
                .or_else(|| {
                    std::env::var("EXECUTIVE_MAX_TURNS")
                        .ok()
                        .and_then(|v| v.parse().ok())
                })
                .unwrap_or(3);
            let (questions, n) = answers::expected(&data_dir, dataset, subset_size(n))?;
            tuned::run(
                &pool,
                &embedder,
                &reranker,
                &chat,
                &questions,
                n,
                dataset,
                tuned::Options {
                    dataset,
                    config: &config,
                    k,
                    candidates,
                    max_turns,
                    prompt,
                    index,
                    concurrency,
                    instruction: &instruction,
                    results_dir: &results_dir,
                },
            )
            .await
        }
        Command::Memo {
            variant,
            config,
            n,
            concurrency,
            questions: limit,
        } => {
            let budget = |key: &str, default: usize| -> Result<usize> {
                match std::env::var(key) {
                    Ok(v) => v.parse().with_context(|| format!("{key}={v:?}")),
                    Err(_) => Ok(default),
                }
            };
            // MeMo on NarrativeQA needs MeMo's NarrativeQA memory, not served yet.
            anyhow::ensure!(
                dataset == dataset::Dataset::Musique,
                "memo runs on MuSiQue only for now"
            );
            let executive = chat::Chat::from_env()?;
            let memory = chat::Chat::memory_from_env("MEMO_OFFICIAL")?;
            let (mut questions, n) = answers::expected(&data_dir, dataset, subset_size(n))?;
            let config = config.unwrap_or_else(|| format!("memo-{}", variant.name()));
            if let Some(k) = limit {
                anyhow::ensure!(
                    config.starts_with("scratch-"),
                    "--questions is for trials: use a scratch-* --config"
                );
                questions.truncate(k);
            }
            memo::run(
                &executive,
                &memory,
                &questions,
                n,
                memo::Options {
                    config: &config,
                    variant,
                    // MeMo's defaults (their eval script and paper, appendix J.1): 7 / 8 / 3.
                    max_entity_turns: budget("MEMO_MAX_ENTITY_TURNS", 7)?,
                    max_answer_turns: budget("MEMO_MAX_ANSWER_TURNS", 8)?,
                    dead_end_threshold: budget("MEMO_DEAD_END_THRESHOLD", 3)?,
                    concurrency,
                    results_dir: &results_dir,
                },
            )
            .await
        }
        Command::Latency {
            folders,
            n,
            every,
            out,
        } => {
            anyhow::ensure!(
                dataset == dataset::Dataset::Musique,
                "latency is measured on MuSiQue only"
            );
            let pool = connect(dataset).await?;
            let embedder = embed::Embedder::from_env()?;
            let instruction = index::query_setup(
                &pool,
                dataset,
                &embedder,
                &env(&dataset.env_var("EMBEDDING_QUERY_INSTRUCTION"))?,
            )
            .await?;
            let reranker = rerank::Reranker::from_env()?;
            let (reranker_file, _) = reranker.server_info().await?;
            let chat = chat::Chat::from_env()?;
            latency::run(
                &latency::Env {
                    pool: &pool,
                    embedder: &embedder,
                    reranker: &reranker,
                    chat: &chat,
                    instruction: &instruction,
                    reranker_file: &reranker_file,
                },
                &data_dir,
                latency::Options {
                    folders: &folders,
                    n,
                    every,
                    out: &out,
                },
            )
            .await
        }
    }
}

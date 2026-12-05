"""Compare configurations on the same questions, with uncertainty.

    uv run compare.py results/A results/B results/C [--pair A:C] [--subset-size N]
    uv run compare.py results/narrativeqa/A results/narrativeqa/B --dataset narrativeqa

Reads each configuration's `answers.jsonl` and `judge.jsonl` (run score.py first) and
prints Markdown tables. No API calls.

Question sets (answerable questions, in MeMo's order):
- all:      the first SUBSET_SIZE questions (1,000 by default), as reported in the paper.
- tuning:   questions 1–300. Every design choice is made on these only (the retrieval
            settings were measured on them, and `SUBSET_SIZE=300` runs cover exactly them).
- held-out: questions 301–1,000. No choice is made on them: a gain that holds here is
            not the result of tuning on the test.
NarrativeQA (293 questions) has no tuning split: no choice is made on it. The 50
unanswerable MuSiQue questions are reported as counts only: with 50 questions, a 95 %
interval is about ±14 points, too wide to rank systems.

Statistics, all paired (every configuration answers the same questions):
- 95 % bootstrap interval (percentile, 10,000 resamples of the questions, fixed seed) for
  each accuracy and for each difference between two configurations.
- McNemar's exact test for each difference: only questions where the two configurations
  disagree count; p is the two-sided binomial probability of a split at least this
  uneven if both were equally good.
Differences are reported for judge accuracy and for the wrong-answer rate (an answer given
and judged wrong; abstentions, flagged or declined in the text, are not wrong answers).

Also reported, from the judge's outcomes:
- right when answering: correct / (correct + wrong), i.e. accuracy over the answers given.
- support (source accuracy, MuSiQue's metric) for configurations that cite passages:
  over all answerable questions (MuSiQue's convention: an abstention cites nothing and
  scores 0) and over the answers given, so abstaining is not mistaken for citing badly.

Pairs: by default each configuration against the one before it on the command line (so
list them from simplest to most elaborate); `--pair A:B` (folder names) to choose.
"""

import argparse
import math
import random
from collections import Counter
from itertools import pairwise
from pathlib import Path

from gold import (
    add_dataset_arg,
    has_support,
    load_gold,
    load_jsonl,
    select_answers,
    subset_size,
)
from official import answer_scores, support_scores
from score import complete_rows

TUNING_SIZE = 300
RESAMPLES = 10_000
SEED = 0


# --- Statistics ----------------------------------------------------------------------------


def bootstrap_mean(values: list[float], resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float]:
    """95 % percentile bootstrap interval of the mean.

    The values take few distinct values (0/1, or -1/0/1 for paired differences), so a
    resample is drawn as category counts from a multinomial: the same distribution as
    drawing len(values) values with replacement, much faster.
    """
    n = len(values)
    if n == 0:
        return (math.nan, math.nan)
    counts = Counter(values)
    cats = list(counts)
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        left, p_left, total = n, 1.0, 0.0
        for c in cats[:-1]:
            p = counts[c] / n
            x = rng.binomialvariate(left, min(1.0, p / p_left)) if left else 0
            total += c * x
            left -= x
            p_left -= p
        total += cats[-1] * left
        means.append(total / n)
    means.sort()
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b, c: questions where only the first / only the
    second configuration has the property."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2**n)


# --- Loading -------------------------------------------------------------------------------


class Config:
    """One configuration's per-question results over the expected set."""

    def __init__(self, folder: Path, gold: dict, n: int):
        self.name = folder.name
        expected, by_answer = select_answers(load_jsonl(folder / "answers.jsonl"), gold, n)
        verdicts = load_jsonl(folder / "judge.jsonl")
        if not verdicts:
            raise SystemExit(f"{folder}/judge.jsonl missing: run score.py first")
        self.judges = {v["judge_model"] for v in verdicts}
        by_key = {(v["qid"], v["answer_hash"]): v for v in verdicts}
        # Verdicts are matched to the current answers by hash: a stale verdict is `pending`.
        self.rows = {r["qid"]: r for r in complete_rows(expected, by_answer, by_key, gold)}
        self.pending = sum(r["outcome"] == "pending" for r in self.rows.values())
        self.em, self.f1 = {}, {}
        for q in expected:
            rec = by_answer.get(q) or {}
            # Sentence-style answers (MeMo) carry an extracted short answer for EM / F1.
            a = (rec["short_answer"] if "short_answer" in rec else rec.get("answer")) or ""
            em, f1 = answer_scores(a, gold[q]["refs"]) if a else (0, 0.0)
            self.em[q], self.f1[q] = em, f1
        # Support only for configurations that cite, on datasets with gold passages; a
        # missing answer cites nothing.
        self.cites = has_support(gold) and any("sources" in a for a in by_answer.values())
        self.support = {
            q: support_scores((by_answer.get(q) or {}).get("sources") or [], gold[q]["supporting"])
            for q in expected
            if self.cites and gold[q]["kind"] == "answerable"
        }

    def correct(self, q: str) -> int:
        return int(self.rows[q]["correct"])

    def wrong(self, q: str) -> int:
        return int(self.rows[q]["outcome"] == "wrong")

    def answered(self, q: str) -> bool:
        return self.rows[q]["outcome"] in ("correct", "wrong")


def question_sets(gold: dict, n: int) -> list[tuple[str, list[str]]]:
    answerable = [q for q, g in gold.items() if g["kind"] == "answerable"][:n]
    sets = [(f"all {len(answerable)}", answerable)]
    tuning, held_out = answerable[:TUNING_SIZE], answerable[TUNING_SIZE:]
    if held_out:
        sets += [(f"tuning 1–{len(tuning)}", tuning), (f"held-out {TUNING_SIZE + 1}–{len(answerable)}", held_out)]
    return sets


# --- Tables --------------------------------------------------------------------------------


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def interval(lo: float, hi: float) -> str:
    return f"[{pct(lo)}, {pct(hi)}]"


def config_table(configs: list[Config], sets: list[tuple[str, list[str]]]) -> list[str]:
    out = [
        (
            "| config | questions | judge accuracy % [95 % CI] | right when answering % | EM % | F1 % "
            "| correct / wrong / abstained / other |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for c in configs:
        for label, qs in sets:
            acc = [c.correct(q) for q in qs]
            o = Counter(c.rows[q]["outcome"] for q in qs)
            other = len(qs) - o["correct"] - o["wrong"] - o["abstained"]
            given = o["correct"] + o["wrong"]
            out.append(
                f"| {c.name} | {label} | {pct(sum(acc) / len(qs))} {interval(*bootstrap_mean(acc))} "
                f"| {pct(o['correct'] / given) if given else 'n/a'} "
                f"| {pct(sum(c.em[q] for q in qs) / len(qs))} | {pct(sum(c.f1[q] for q in qs) / len(qs))} "
                f"| {o['correct']} / {o['wrong']} / {o['abstained']} / {other} |"
            )
    return out


def mean_support(c: Config, key: str, qs: list[str]) -> str:
    return pct(sum(c.support[q][key] for q in qs) / len(qs)) if qs else "n/a"


def support_table(configs: list[Config], sets: list[tuple[str, list[str]]]) -> list[str]:
    out = [
        "| config | questions | support F1 %, all | answers given | support P / R / F1 %, answers given |",
        "|---|---|---|---|---|",
    ]
    for c in (c for c in configs if c.cites):
        for label, qs in sets:
            given = [q for q in qs if c.answered(q)]
            p, r, f1 = (mean_support(c, k, given) for k in ("precision", "recall", "f1"))
            out.append(f"| {c.name} | {label} | {mean_support(c, 'f1', qs)} | {len(given)} | {p} / {r} / {f1} |")
    return out


def pair_table(pairs: list[tuple[Config, Config]], sets: list[tuple[str, list[str]]]) -> list[str]:
    out = [
        (
            "| A → B | questions | Δ accuracy, points [95 % CI] | only A / only B correct | McNemar p "
            "| Δ wrong answers, points [95 % CI] | only A / only B wrong | McNemar p |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for a, b in pairs:
        for label, qs in sets:
            cells = []
            for metric in ("correct", "wrong"):
                fa, fb = getattr(a, metric), getattr(b, metric)
                diff = [fb(q) - fa(q) for q in qs]
                only_a = sum(d == -1 for d in diff)
                only_b = sum(d == 1 for d in diff)
                cells += [
                    f"{100 * sum(diff) / len(qs):+.1f} {interval(*bootstrap_mean(diff))}",
                    f"{only_a} / {only_b}",
                    f"{mcnemar_exact(only_a, only_b):.2g}",
                ]
            out.append(f"| {a.name} → {b.name} | {label} | " + " | ".join(cells) + " |")
    return out


def unanswerable_table(configs: list[Config], gold: dict) -> list[str]:
    qs = [q for q, g in gold.items() if g["kind"] == "unanswerable"]
    out = ["| config | abstained (correct) | leak | invented | other |", "|---|---|---|---|---|"]
    for c in configs:
        o = Counter(c.rows[q]["outcome"] for q in qs)
        other = len(qs) - o["abstained"] - o["leak"] - o["invented"]
        out.append(f"| {c.name} | {o['abstained']} / {len(qs)} | {o['leak']} | {o['invented']} | {other} |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", type=Path, nargs="+", help="results/<config> folders")
    ap.add_argument("--pair", action="append", default=[], help="A:B (folder names); default: consecutive")
    ap.add_argument("--subset-size", type=int, default=subset_size(), help="default: SUBSET_SIZE in .env, else 1000")
    add_dataset_arg(ap)
    args = ap.parse_args()

    gold = load_gold(args.dataset)
    configs = [Config(f, gold, args.subset_size) for f in args.folders]
    judges = set().union(*(c.judges for c in configs))
    if len(judges) > 1:
        raise SystemExit(f"configurations were judged by different models: {sorted(judges)}")
    by_name = {c.name: c for c in configs}
    try:
        pairs = [(by_name[a], by_name[b]) for a, b in (p.split(":", 1) for p in args.pair)]
    except (KeyError, ValueError) as e:
        raise SystemExit(f"--pair must be A:B with folder names among {list(by_name)}: {e}")
    pairs = pairs or list(pairwise(configs))

    sets = question_sets(gold, args.subset_size)
    lines = [f"Judge: {judges.pop()}. Bootstrap: {RESAMPLES:,} resamples, seed {SEED}.", ""]
    lines += ["## Answerable questions", ""] + config_table(configs, sets)
    if pairs:
        lines += ["", "## Paired differences (B − A)", ""] + pair_table(pairs, sets)
    if any(c.cites for c in configs):
        lines += ["", "## Sources (support), configurations that cite", ""] + support_table(configs, sets)
    if any(g["kind"] == "unanswerable" for g in gold.values()):
        lines += ["", "## Unanswerable questions (counts only)", ""] + unanswerable_table(configs, gold)
    print("\n".join(lines))
    pending = {c.name: c.pending for c in configs if c.pending}
    if pending:
        print(f"\nNOT FINAL: verdicts pending (counted as wrong above): {pending}. Re-run score.py.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

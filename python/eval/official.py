"""MuSiQue's official metrics: answer EM / F1 and support (source) P / R / F1 / EM.

    uv run official.py results/<config>/answers.jsonl

Writes `official.jsonl` next to the answers and prints a summary. No API calls.

The functions reproduce the official MuSiQue evaluation (CC BY 4.0), checked to give
identical scores:
- answer EM / F1: SQuAD-style normalisation, max over the answer and its aliases
  https://github.com/stonybrooknlp/musique/blob/922ac98f19a201998dbdae6d7f2887a5258dbdeb/metrics/answer.py
- support P / R / F1 / EM: set overlap between the cited paragraphs (`sources`) and the
  gold supporting paragraphs. We use it as the "source accuracy" metric. MuSiQue uses
  per-question paragraph indices; we use our stable paragraph IDs (see crates/corpus).
  https://github.com/stonybrooknlp/musique/blob/922ac98f19a201998dbdae6d7f2887a5258dbdeb/metrics/support.py

Scope, as in the official script (evaluate_v1.0.py in the same repo): answerable
questions only. Unanswerable questions are scored by the judge (score.py), on abstention.
Systems that answer in sentences (MeMo) carry an extracted `short_answer`; EM / F1 use it
(the judge still scores their own `answer`). Support is computed only for records that carry a `sources` field; a system that never
cites paragraphs (e.g. a memory model answering alone) gets `null`, not 0.

Scores are over the expected set (the first SUBSET_SIZE questions, `--subset-size`): an
expected question with no answer counts as EM = F1 = 0 (support 0 if the configuration cites).
"""

import argparse
import collections
import json
import re
import string
from pathlib import Path

from gold import (
    add_dataset_arg,
    has_support,
    load_gold,
    load_jsonl,
    select_answers,
    subset_size,
)

# --- Answer metrics (MuSiQue's metrics/answer.py) ------------------------------------------


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def get_tokens(s: str) -> list[str]:
    return normalize_answer(s).split() if s else []


def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks, pred_toks = get_tokens(a_gold), get_tokens(a_pred)
    if not gold_toks or not pred_toks:
        return float(gold_toks == pred_toks)
    num_same = sum((collections.Counter(gold_toks) & collections.Counter(pred_toks)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def answer_scores(prediction: str, golds: list[str]) -> tuple[int, float]:
    """(EM, F1), each the max over the answer and its aliases."""
    return (
        max(compute_exact(g, prediction) for g in golds),
        max(compute_f1(g, prediction) for g in golds),
    )


# --- Support metrics (MuSiQue's metrics/support.py) ----------------------------------------


def support_scores(predicted: list[str], gold: list[str]) -> dict[str, float]:
    pred, gold_set = set(predicted), set(gold)
    tp = len(pred & gold_set)
    fp = len(pred - gold_set)
    fn = len(gold_set - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    em = 1.0 if fp + fn == 0 else 0.0
    if not pred and not gold_set:
        f1, em = 1.0, 1.0
    return {"precision": p, "recall": r, "f1": f1, "em": em}


# --- CLI -----------------------------------------------------------------------------------


def score(rec: dict, g: dict) -> dict:
    text = rec["short_answer"] if "short_answer" in rec else rec.get("answer")
    em, f1 = answer_scores(text or "", g["refs"])
    out = {"qid": rec["qid"], "config": rec.get("config"), "em": em, "f1": f1, "support": None}
    if "sources" in rec and g["supporting"] is not None:
        out["support"] = support_scores(rec["sources"] or [], g["supporting"])
    return out


def summarise(rows: list[dict], gold_support: bool = True) -> None:
    n = len(rows)
    missing = sum(bool(r.get("missing")) for r in rows)
    print(f"answerable n={n} (missing={missing})  EM={sum(r['em'] for r in rows) / n:.1%}  F1={sum(r['f1'] for r in rows) / n:.1%}")
    sup = [r["support"] for r in rows if r["support"] is not None]
    if sup:
        avg = {k: sum(s[k] for s in sup) / len(sup) for k in ("precision", "recall", "f1", "em")}
        print(
            f"support    n={len(sup)}  P={avg['precision']:.1%}  R={avg['recall']:.1%}  "
            f"F1={avg['f1']:.1%}  EM={avg['em']:.1%}"
        )
    elif gold_support:
        print("support    n/a (no `sources` field in the answers)")
    else:
        print("support    n/a (no gold passages in this dataset)")


def missing_row(qid: str, cites: bool) -> dict:
    """An expected question with no answer: scored as wrong (and as citing nothing, if the
    configuration cites at all)."""
    support = dict.fromkeys(("precision", "recall", "f1", "em"), 0.0) if cites else None
    return {"qid": qid, "config": None, "em": 0, "f1": 0.0, "support": support, "missing": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path)
    ap.add_argument("--subset-size", type=int, default=subset_size(), help="default: SUBSET_SIZE in .env, else 1000")
    add_dataset_arg(ap)
    args = ap.parse_args()

    gold = load_gold(args.dataset)
    expected, by_qid = select_answers(load_jsonl(args.answers), gold, args.subset_size)
    cites = has_support(gold) and any("sources" in a for a in by_qid.values())
    rows = [
        score(by_qid[q], gold[q]) if q in by_qid else missing_row(q, cites)
        for q in expected
        if gold[q]["kind"] == "answerable"
    ]
    if not rows:
        raise SystemExit("no answerable questions expected")

    out_path = args.answers.with_name("official.jsonl")
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"written: {out_path}")
    summarise(rows, has_support(gold))


if __name__ == "__main__":
    main()

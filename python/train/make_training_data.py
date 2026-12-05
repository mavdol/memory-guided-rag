# /// script
# requires-python = ">=3.11"
# dependencies = ["ijson>=3.2"]
# ///
"""Training data for our memory: MeMo's own QA pairs, each answer with its source paragraphs.

    uv run python/train/make_training_data.py --kind singledoc --out <file.jsonl>

Input: MeMo's published MuSiQue QA pairs (huggingface.co/datasets/Glow-AI/MeMo, rev e1f4b45,
training_qas/musique/msq_subset1000_numsamplingepochs1_step1-5_with_N_neg_docs.json), the data
their MuSiQue memories were trained on. Two kinds of entries:
- single-paragraph pairs (their steps 1–4: facts, consolidation, verification, entity
  surfacing), 129,600 pairs: the source is the paragraph they were generated from (`doc_id`);
- cross-document pairs (step 5), 535,008 pairs: generated from the QA pairs of a whole
  "document group", which for MuSiQue is one test question's paragraphs (supporting + hard
  negatives). The file only records the group, not which paragraphs each pair uses, so these
  need a per-pair attribution first (`--kind all`, not available yet).

Output, one line per pair: {"question", "answer", "sources": [our paragraph IDs], "kind",
"memo_doc_id"}. `answer` is MeMo's answer text unchanged, so a memory trained on this file
differs from theirs only by also naming its sources. MeMo's paragraph IDs are positional
(`2hop__13548_13529_para5_chunk0`); data/memo_id_map.json maps them to ours.

Streams the input (ijson): the file is 288 MB and this must not crowd an 8 GB Mac that is
serving a model.
"""

import argparse
import json
from pathlib import Path

import ijson

ROOT = Path(__file__).resolve().parents[2]
QA_FILE = ROOT / "data/raw/memo/msq_subset1000_numsamplingepochs1_step1-5_with_N_neg_docs.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["singledoc"], required=True)
    ap.add_argument("--qa-file", type=Path, default=QA_FILE)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    id_map = json.loads((ROOT / "data/memo_id_map.json").read_text())
    counts = {"entries": 0, "skipped_error": 0, "skipped_crossdoc": 0, "pairs": 0, "skipped_empty": 0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.qa_file.open("rb") as f, args.out.open("w") as out:
        for rec in ijson.items(f, "qa_pairs_cache.item"):
            counts["entries"] += 1
            if "error" in rec:  # failed generations, skipped by their training script too
                counts["skipped_error"] += 1
                continue
            if rec.get("type") == "crossdoc":
                counts["skipped_crossdoc"] += 1
                continue
            source = id_map[rec["doc_id"]]
            for pair in rec.get("qa_pairs") or []:
                q = (pair.get("question") or "").strip()
                a = (pair.get("answer") or "").strip()
                if not q or not a:  # as their training script
                    counts["skipped_empty"] += 1
                    continue
                out.write(json.dumps({"question": q, "answer": a, "sources": [source],
                                      "kind": "singledoc", "memo_doc_id": rec["doc_id"]},
                                     ensure_ascii=False) + "\n")
                counts["pairs"] += 1
    print(json.dumps(counts))
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()

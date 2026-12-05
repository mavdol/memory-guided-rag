"""Prompts produced by MeMo's own Python code, to test our Rust port against (crates/rag/src/memo.rs).

    python3 scripts/make_memo_prompt_fixtures.py

Fetches MeMo's prompt builders and helper functions from GitHub at the commit we ported
(no other dependency: only the function definitions are executed), runs them on hand-made
conversation states that exercise every branch (unparsable replies, "I don't know"
answers, dead ends, candidate ranks and ties, IDK streaks, facts with and without entities,
last turns, confirmed and unconfirmed entities), and writes inputs + expected prompts to
crates/rag/src/memo_prompts/fixtures.json. The Rust test rebuilds every prompt and compares
it byte for byte.
"""

import ast
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a679d322cf7723185f14603a67595bf0bdf98c69"
BASE = f"https://raw.githubusercontent.com/arunv3rma/MeMo/{COMMIT}/"
OUT = ROOT / "crates/rag/src/memo_prompts/fixtures.json"


def functions(path: str, names: set[str]) -> dict:
    """The named top-level functions of a file of their repo, executed without its imports."""
    with urllib.request.urlopen(BASE + path) as r:
        tree = ast.parse(r.read().decode())
    module = ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], [])
    scope: dict = {}
    exec(compile(module, path, "exec"), scope)  # noqa: S102  (their function definitions, pinned commit)
    missing = names - scope.keys()
    assert not missing, missing
    return scope


utils = functions(
    "evaluation_pipeline/general_eval_prompt_utils.py",
    {"_render_facts_by_entity", "_compute_dead_ends", "generate_grounding_subquestions",
     "generate_entity_pinning_prompt", "generate_answer_seeking_prompt", "format_LM_final_answer"},
)
helpers = functions(
    "evaluation_pipeline/structured_multi_turn/eval_msq_trng_structured_multi_step.py",
    {"_compute_candidate_idk_streaks", "_pick_best_candidate"},
)
memory = functions("data_synthesis_pipeline/model_utils.py", {"prepare_prompt_for_checking_mem_knowledge"})

QUESTION = "When was the person who Messi's goals in Copa del Rey compared to get signed by Barcelona?"

grounding = {"round": 0, "phase": "grounding", "sm_responses": [
    {"question": "Who are players whose Copa del Rey goals were compared to Messi's?",
     "answer": '{"answer": "Diego Maradona", "reasoning": "Messi\'s goal was compared to Maradona\'s."}'},
    {"question": "Which club signed the player in question?", "answer": "I don't know"},
]}
entity_1 = {"round": 1, "phase": "entity_pinning", "sm_responses": [
    {"question": "Who scored a goal against Getafe similar to Maradona's?", "answer": "  I don't know.  "},
    {"question": "Which club signed the player in question?", "answer": '{"answer": "I DON\'T KNOW", "reasoning": ""}'},
    {"question": "When did Barcelona sign Diego Maradona?", "answer": "Barcelona signed Diego Maradona in June 1982."},
], "sub_questions_raw": [
    {"question": "Who scored a goal against Getafe similar to Maradona's?", "targets_candidate": "Lionel Messi"},
    {"question": "Which club signed the player in question?", "targets_candidate": "Diego Maradona"},
    {"question": "When did Barcelona sign Diego Maradona?", "targets_candidate": None},
]}
unparsable = {"round": 2, "phase": "entity_pinning", "sm_responses": [],
              "raw_lm_response": "  Sure! Here is my analysis {not json  \n"}
answer_1 = {"round": 3, "phase": "answer_seeking", "sm_responses": [
    {"question": "Which club signed the player in question?", "answer": "i don't know"},
]}
long_history = [grounding, entity_1, unparsable, answer_1]

facts = [
    {"fact": "Messi's goal against Getafe was compared to Maradona's 1986 goal.", "entity": "Diego Maradona"},
    {"fact": "Barcelona signed him in June 1982.", "entity": "Diego Maradona"},
    {"fact": "An unlabelled fact.", "entity": None},
    {"fact": "Plays for Barcelona.", "entity": "Lionel Messi"},
    "A plain-string fact",
    {"entity": "Lionel Messi"},
]
candidates = [
    {"name": "Lionel Messi", "rank": 2, "confidence_note": "the subject of the comparison"},
    {"name": "Diego Maradona", "rank": 1, "confidence_note": "matches the comparison"},
    {"name": "Johan Cruyff", "rank": 1},
    {"name": "Unranked", "confidence_note": "no rank"},
    {"name": "Null rank", "rank": None, "confidence_note": "rank is null"},
]

cases = []


def entity(name, history, turns_remaining, threshold, known_facts, cands, first):
    streaks = helpers["_compute_candidate_idk_streaks"](history)
    cases.append({"kind": "entity", "name": name, "question": QUESTION, "history": history,
                  "turns_remaining": turns_remaining, "dead_end_threshold": threshold,
                  "known_facts": known_facts, "candidates": cands, "is_first_turn": first,
                  "expected": utils["generate_entity_pinning_prompt"](
                      QUESTION, history, turns_remaining, threshold, known_facts, cands, first, streaks)})


def answer(name, history, turns_remaining, threshold, known_facts, ent, confirmed, cands):
    cases.append({"kind": "answer", "name": name, "question": QUESTION, "history": history,
                  "turns_remaining": turns_remaining, "dead_end_threshold": threshold,
                  "known_facts": known_facts, "entity": ent, "entity_was_confirmed": confirmed,
                  "candidates": cands,
                  "expected": utils["generate_answer_seeking_prompt"](
                      QUESTION, history, turns_remaining, threshold, known_facts, ent, confirmed, cands)})


entity("first turn, nothing known", [grounding], 6, 3, [], [], True)
entity("later turn, nothing known", [grounding, entity_1], 5, 3, [], [], False)
entity("full state, dead ends, streaks, last turns", long_history, 1, 2, facts, candidates, False)
entity("turns remaining 0", long_history, 0, 1, facts, candidates[:2], False)
answer("confirmed entity", long_history, 7, 3, facts, "Diego Maradona", True, candidates)
answer("best guess, last turn, dead ends", long_history, 1, 2, [], "Diego Maradona", False, [])
answer("turns remaining 0", [grounding], 0, 3, facts[:2], "", False, candidates[:1])

responses = [r for e in long_history for r in e["sm_responses"]]
for name, kf, ents in [("no facts, no entity", [], []), ("facts and entity", facts, ["Diego Maradona"])]:
    cases.append({"kind": "final", "name": name, "question": QUESTION, "responses": responses,
                  "known_facts": kf, "known_entities": ents,
                  "expected": utils["format_LM_final_answer"](responses, QUESTION, kf, ents)})
cases.append({"kind": "grounding", "name": "grounding", "question": QUESTION,
              "expected": utils["generate_grounding_subquestions"](QUESTION)})
cases.append({"kind": "memory", "name": "memory", "question": "Who founded {Barcelona}?",
              "expected": memory["prepare_prompt_for_checking_mem_knowledge"]("Who founded {Barcelona}?")})
for name, cands in [("ranked with ties", candidates[:4]), ("empty", []), ("no name", [{"rank": 1}])]:
    cases.append({"kind": "pick_best", "name": name, "candidates": cands,
                  "expected": helpers["_pick_best_candidate"](cands)[0]})

OUT.write_text(json.dumps({"memo_commit": COMMIT, "cases": cases}, indent=1, ensure_ascii=False) + "\n")
print(f"{len(cases)} cases → {OUT.relative_to(ROOT)}")

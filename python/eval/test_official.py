"""Offline unit tests for MuSiQue's official metrics: uv run pytest

Expected values were checked against MuSiQue's reference implementation
(metrics/answer.py and metrics/support.py in https://github.com/stonybrooknlp/musique).
"""

import pytest

from gold import has_support, load_gold
from official import answer_scores, normalize_answer, score, support_scores


def test_normalisation():
    assert normalize_answer("The Mississippi River Delta.") == "mississippi river delta"
    assert normalize_answer("  An  apple,  a day ") == "apple day"


def test_exact_match_uses_aliases():
    refs = ["Rockland County", "Rockland County, New York"]
    assert answer_scores("rockland county, new york", refs) == (1, 1.0)
    assert answer_scores("the Rockland County.", refs) == (1, 1.0)


def test_f1_is_partial_and_takes_best_alias():
    em, f1 = answer_scores("He was signed in June 1982", ["June 1982"])
    assert em == 0
    assert f1 == pytest.approx(2 * (2 / 6) * 1 / ((2 / 6) + 1))  # P=2/6, R=1
    assert answer_scores("Time Warner", ["Time Warner Cable", "Time Warner"]) == (1, 1.0)


def test_wrong_and_empty_answers():
    assert answer_scores("Westchester County", ["Rockland County"])[0] == 0
    assert answer_scores("", ["1986"]) == (0, 0.0)
    assert answer_scores("I don't know", ["1986"]) == (0, 0.0)


def test_support_scores():
    assert support_scores(["a", "b"], ["a", "b"]) == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "em": 1.0}
    s = support_scores(["a", "x"], ["a", "b", "c"])
    assert (s["precision"], s["recall"], s["em"]) == (0.5, pytest.approx(1 / 3), 0.0)
    assert s["f1"] == pytest.approx(0.4)
    assert support_scores([], ["a"])["f1"] == 0.0
    assert support_scores([], []) == {"precision": 0.0, "recall": 0.0, "f1": 1.0, "em": 1.0}
    assert support_scores(["a", "a"], ["a"])["em"] == 1.0  # duplicates are ignored


def test_support_is_null_without_sources_field():
    g = {"refs": ["1986"], "supporting": ["p#1"]}
    assert score({"qid": "q", "answer": "1986"}, g)["support"] is None
    assert score({"qid": "q", "answer": "1986", "sources": []}, g)["support"]["f1"] == 0.0


def test_em_uses_the_short_answer_of_sentence_answers():
    g = {"refs": ["June 1982"], "supporting": []}
    sentence = "Maradona was signed by Barcelona in June 1982, for a record fee."
    assert score({"qid": "q", "answer": sentence}, g)["em"] == 0.0
    assert score({"qid": "q", "answer": sentence, "short_answer": "June 1982"}, g)["em"] == 1.0
    # An empty short answer (the system declined) scores 0, not the sentence.
    assert score({"qid": "q", "answer": sentence, "short_answer": ""}, g)["f1"] == 0.0


def test_narrativeqa_has_two_references_and_no_support():
    gold = load_gold("narrativeqa")
    assert len(gold) == 293
    assert all(g["kind"] == "answerable" and len(g["refs"]) == 2 for g in gold.values())
    # No gold passages: cited sources must not be scored (as 0 or otherwise).
    assert not has_support(gold)
    qid, g = next(iter(gold.items()))
    assert score({"qid": qid, "answer": g["refs"][1], "sources": ["x#1"]}, g)["support"] is None
    assert has_support(load_gold("musique"))

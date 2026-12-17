import pytest

from llmrouter.classifier import EASY, HARD, MEDIUM, classify, true_label
from llmrouter.evaluate import classifier_accuracy


@pytest.mark.parametrize("prompt,label", [
    ("Translate the word 'house' into Spanish.", EASY),
    ("Is this review positive or negative? 'Great value'", EASY),
    ("Explain gradient descent to a new analyst, with one example.", MEDIUM),
    ("Write a SQL query on table orders that returns the top 5 rows.", MEDIUM),
    ("Find every bug and explain the fix:\n```\ndef f(x):\n    return x/0\n```", HARD),
])
def test_clear_cases(prompt, label):
    assert classify(prompt).label == label


def test_signals_explain_the_label():
    g = classify("Step by step, prove this and show your reasoning.")
    assert any("hard words" in s for s in g.signals)
    assert 0 <= g.score <= 1


def test_known_trap_long_easy_looks_harder_than_it_is(requests_):
    long_easy = [r for r in requests_ if r.kind == "long_easy"]
    assert long_easy and all(classify(r.prompt).label != EASY for r in long_easy)


def test_known_trap_short_proof_looks_easier_than_it_is(requests_):
    short_hard = [r for r in requests_ if r.kind == "short_hard"]
    assert short_hard and all(classify(r.prompt).label != HARD for r in short_hard)


def test_accuracy_on_workload(requests_):
    acc, table = classifier_accuracy(requests_)
    assert acc >= 0.85
    assert sum(sum(row.values()) for row in table.values()) == len(requests_)


@pytest.mark.parametrize("d,label", [(0.1, EASY), (0.39, EASY), (0.4, MEDIUM),
                                     (0.69, MEDIUM), (0.7, HARD), (0.95, HARD)])
def test_true_label_buckets(d, label):
    assert true_label(d) == label

from src.evaluator import RAGEvaluator
from src.guardrails import HallucinationGuardrail

CONTEXT = ["The server error ERR-9021 causes automated database failover."]


def test_grounded_answer_passes():
    ok, score = HallucinationGuardrail.verify_groundedness(
        "Error ERR-9021 causes automated database failover.", CONTEXT
    )
    assert ok and score > 0.6


def test_unrelated_answer_is_flagged():
    ok, score = HallucinationGuardrail.verify_groundedness(
        "Engineers should reboot the central router manually.", CONTEXT
    )
    assert not ok and score < 0.6


def test_whole_words_not_substrings():
    # "fail" is a substring of "failover" but not the same word; the old check counted it as grounded
    ok, score = HallucinationGuardrail.verify_groundedness("fail serve auto", CONTEXT)
    assert score == 0.0 and not ok


def test_evaluator_metrics():
    m = RAGEvaluator().run_evaluation(
        "What causes database failover?", "ERR-9021 causes database failover.", CONTEXT
    )
    assert m["answer_faithfulness"] == 1.0
    assert m["context_relevance"] == 1.0

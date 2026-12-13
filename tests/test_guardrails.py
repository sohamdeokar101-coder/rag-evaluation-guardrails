from src.evaluator import RAGEvaluator
from src.guardrails import HallucinationGuardrail


def test_guardrail_groundedness():
    context = ["The server error ERR-9021 causes automated database failover."]
    valid_answer = "Error ERR-9021 causes automated database failover."
    hallucinated_answer = "Engineers should reboot the central router manually."

    is_grounded, score = HallucinationGuardrail.verify_groundedness(valid_answer, context)
    assert is_grounded is True
    assert score > 0.5

    is_grounded_h, score_h = HallucinationGuardrail.verify_groundedness(
        hallucinated_answer, context
    )
    assert is_grounded_h is False
    assert score_h < 0.5


def test_rag_evaluator_metrics():
    query = "What causes database failover?"
    context = ["Error ERR-9021 causes automated database failover."]
    answer = "Error ERR-9021 causes database failover."

    evaluator = RAGEvaluator()
    metrics = evaluator.run_evaluation(query, answer, context)

    assert metrics["answer_faithfulness"] > 0.5
    assert metrics["context_relevance"] > 0.5

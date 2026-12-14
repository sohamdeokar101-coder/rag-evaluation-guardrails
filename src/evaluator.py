from collections.abc import Iterable, Sequence

from src.text import content_tokens


def hit_at_k(ranked_ids: Sequence[str], relevant: Iterable[str], k: int) -> float:
    return float(bool(set(ranked_ids[:k]) & set(relevant)))


def reciprocal_rank(ranked_ids: Sequence[str], relevant: Iterable[str]) -> float:
    rel = set(relevant)
    for i, cid in enumerate(ranked_ids, start=1):
        if cid in rel:
            return 1.0 / i
    return 0.0


class RAGEvaluator:
    """Lexical answer metrics, computed on whole words (not substrings)."""

    @staticmethod
    def evaluate_faithfulness(answer: str, context_chunks: list[str]) -> float:
        """Share of the answer's content words that appear in the retrieved context."""
        terms = content_tokens(answer)
        if not terms or not context_chunks:
            return 0.0
        ctx = set().union(*(content_tokens(c) for c in context_chunks))
        return round(len(terms & ctx) / len(terms), 4)

    @staticmethod
    def evaluate_context_relevance(query: str, context_chunks: list[str]) -> float:
        """Share of the query's content words found in the retrieved context."""
        terms = content_tokens(query)
        if not terms or not context_chunks:
            return 0.0
        ctx = set().union(*(content_tokens(c) for c in context_chunks))
        return round(len(terms & ctx) / len(terms), 4)

    def run_evaluation(
        self, query: str, answer: str, context_chunks: list[str]
    ) -> dict[str, float]:
        return {
            "answer_faithfulness": self.evaluate_faithfulness(answer, context_chunks),
            "context_relevance": self.evaluate_context_relevance(query, context_chunks),
        }

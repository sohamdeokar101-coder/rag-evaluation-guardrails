class RAGEvaluator:
    """Calculates RAG Evaluation metrics: Answer Faithfulness & Context Relevance."""

    @staticmethod
    def evaluate_faithfulness(answer: str, context_chunks: list[str]) -> float:
        """Calculates Answer Faithfulness (ratio of claim tokens present in source context)."""
        if not answer or not context_chunks:
            return 0.0
        context_all = " ".join(context_chunks).lower()
        answer_tokens = [w.lower() for w in answer.split() if len(w) > 3]
        if not answer_tokens:
            return 1.0
        matches = sum(1 for token in answer_tokens if token in context_all)
        return round(matches / len(answer_tokens), 4)

    @staticmethod
    def evaluate_context_relevance(query: str, context_chunks: list[str]) -> float:
        """Calculates Context Relevance (ratio of query keywords retrieved in context)."""
        if not query or not context_chunks:
            return 0.0
        query_words = set(query.lower().split()) - {
            "what",
            "is",
            "the",
            "how",
            "to",
            "in",
            "and",
            "or",
        }
        if not query_words:
            return 1.0
        context_all = " ".join(context_chunks).lower()
        matches = sum(1 for word in query_words if word in context_all)
        return round(matches / len(query_words), 4)

    def run_evaluation(
        self, query: str, answer: str, context_chunks: list[str]
    ) -> dict[str, float]:
        """Runs evaluation suite returning Answer Faithfulness & Context Relevance scores."""
        faithfulness = self.evaluate_faithfulness(answer, context_chunks)
        relevance = self.evaluate_context_relevance(query, context_chunks)
        return {"answer_faithfulness": faithfulness, "context_relevance": relevance}

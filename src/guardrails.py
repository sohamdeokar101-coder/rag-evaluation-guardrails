class HallucinationGuardrail:
    """Guardrail node verifying strict answer grounding against retrieved source context."""

    @staticmethod
    def verify_groundedness(
        answer: str, context_chunks: list[str], threshold: float = 0.5
    ) -> tuple[bool, float]:
        """
        Evaluates token overlap between generated answer and retrieved source contexts.
        Returns (is_grounded, confidence_score).
        """
        if not answer or not context_chunks:
            return False, 0.0

        answer_words = set(answer.lower().split())
        # Remove common stop words for clean token matching
        stopwords = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "in",
            "on",
            "of",
            "and",
            "or",
            "to",
            "for",
            "with",
            "this",
            "that",
        }
        meaningful_answer_words = answer_words - stopwords

        if not meaningful_answer_words:
            return True, 1.0

        context_text = " ".join(context_chunks).lower()
        matched_words = [word for word in meaningful_answer_words if word in context_text]

        confidence_score = round(len(matched_words) / len(meaningful_answer_words), 4)
        is_grounded = confidence_score >= threshold

        return is_grounded, confidence_score

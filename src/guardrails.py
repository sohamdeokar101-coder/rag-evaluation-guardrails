from typing import List, Tuple

from src.text import content_tokens


class HallucinationGuardrail:
    """Flags answers whose content words are mostly absent from the retrieved context.

    This is a lexical check: it catches answers that drift away from the sources, but it
    cannot tell whether a correctly worded sentence is logically supported. An NLI or
    LLM-judge check would be the next step.
    """

    @staticmethod
    def verify_groundedness(answer: str, context_chunks: List[str], threshold: float = 0.6) -> Tuple[bool, float]:
        if not answer or not context_chunks:
            return False, 0.0
        answer_terms = content_tokens(answer)
        if not answer_terms:
            return True, 1.0
        context_terms = set().union(*(content_tokens(c) for c in context_chunks))
        score = round(len(answer_terms & context_terms) / len(answer_terms), 4)
        return score >= threshold, score

import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.guardrails import HallucinationGuardrail
from src.retriever import HybridRetriever

load_dotenv()

PROMPT = """Answer the question using ONLY the context below. Cite sources as [source, page].
If the context does not contain the answer, reply exactly: "Not found in the provided documents."

Context:
{context}

Question: {question}
"""


class GuardedRAGPipeline:
    """Hybrid retrieval -> LLM answer with citations -> groundedness guardrail."""

    def __init__(
        self, retriever: HybridRetriever, client: OpenAI | None = None, model: str | None = None
    ):
        self.retriever = retriever
        self.client = client or OpenAI(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), api_key="ollama"
        )
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

    def query(self, question: str, source: str | None = None, top_k: int = 3) -> dict[str, Any]:
        docs = self.retriever.search(question, top_k=top_k, source=source)
        if not docs:
            return {
                "query": question,
                "answer": "Not found in the provided documents.",
                "is_grounded": True,
                "confidence_score": 1.0,
                "citations": [],
                "retrieved_context": [],
            }

        context = "\n".join(f"[{d['source']}, page {d['page']}] {d['text']}" for d in docs)
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                messages=[
                    {"role": "user", "content": PROMPT.format(context=context, question=question)}
                ],
            )
            raw = (resp.choices[0].message.content or "").strip()
        except Exception as exc:  # surface connection problems instead of a fake answer
            raise RuntimeError(f"LLM call failed ({self.model}): {exc}") from exc

        texts = [d["text"] for d in docs]
        grounded, score = HallucinationGuardrail.verify_groundedness(raw, texts)
        return {
            "query": question,
            "answer": raw
            if grounded
            else "Answer withheld: it was not sufficiently grounded in the retrieved documents.",
            "raw_answer": raw,
            "is_grounded": grounded,
            "confidence_score": score,
            "citations": [
                {"source": d["source"], "page": d["page"], "chunk_id": d["chunk_id"]} for d in docs
            ],
            "retrieved_context": texts,
        }

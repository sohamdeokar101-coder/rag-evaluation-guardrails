import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.guardrails import HallucinationGuardrail
from src.vector_store import MetadataVectorStore

load_dotenv()


class GuardedRAGPipeline:
    """Production RAG Pipeline with citation formatting and hallucination guardrails."""

    def __init__(self, vector_store: MetadataVectorStore):
        self.vector_store = vector_store
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.model_name = os.getenv("OLLAMA_MODEL", "qwen3-vl:4b")
        self.client = OpenAI(base_url=base_url, api_key="ollama")

    def query(self, user_query: str, source_filter: str = None) -> dict[str, Any]:
        """Executes vector retrieval, context citation assembly, LLM generation, and guardrail check."""
        retrieved_docs = self.vector_store.search(user_query, top_k=3, source_filter=source_filter)

        if not retrieved_docs:
            return {
                "answer": "No relevant documents found in context.",
                "confidence_score": 0.0,
                "is_grounded": True,
                "citations": [],
            }

        # Build context and citations
        context_texts = [doc["text"] for doc in retrieved_docs]
        citations = [{"source": doc["source"], "page": doc["page"]} for doc in retrieved_docs]

        context_str = "\n".join(
            [
                f"[Source: {doc['source']}, Page {doc['page']}] {doc['text']}"
                for doc in retrieved_docs
            ]
        )

        prompt = f"""
Answer the query factual and concise using ONLY the provided context snippets.

Context:
{context_str}

Query: {user_query}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            raw_answer = response.choices[0].message.content.strip()
        except Exception as e:
            raw_answer = f"Error generating answer: {str(e)}"

        # Run Hallucination Guardrail Check
        is_grounded, confidence_score = HallucinationGuardrail.verify_groundedness(
            raw_answer, context_texts
        )

        final_answer = (
            raw_answer
            if is_grounded
            else "⚠️ Answer flagged by guardrail: Output was not strictly grounded in retrieved context."
        )

        return {
            "query": user_query,
            "answer": final_answer,
            "confidence_score": confidence_score,
            "is_grounded": is_grounded,
            "citations": citations,
            "retrieved_context": context_texts,
        }

"""Demo: index the field service handbook, ask a question, show citations and guardrail result.

Needs an OpenAI-compatible LLM endpoint (default: local Ollama, see .env.example).
"""

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.dense_retriever import sentence_transformer_embedder
from src.evaluator import RAGEvaluator
from src.pipeline import GuardedRAGPipeline
from src.retriever import HybridRetriever

console = Console()


def main(question: str):
    corpus = [
        json.loads(l)
        for l in Path("benchmark/corpus.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    pipeline = GuardedRAGPipeline(HybridRetriever(corpus, sentence_transformer_embedder()))
    try:
        result = pipeline.query(question)
    except RuntimeError as exc:
        console.print(
            f"[red]{exc}[/red]\nStart Ollama (`ollama serve`) or set OLLAMA_BASE_URL in .env."
        )
        sys.exit(1)

    table = Table(title="Retrieved chunks (hybrid BM25 + dense, RRF)")
    for col in ("Rank", "Chunk", "Source"):
        table.add_column(col)
    for i, c in enumerate(result["citations"], 1):
        table.add_row(str(i), c["chunk_id"], f"{c['source']}, p. {c['page']}")
    console.print(table)
    console.print(
        Panel(
            result["answer"],
            title=f"Answer (grounded: {result['is_grounded']}, score {result['confidence_score']})",
        )
    )
    console.print(
        RAGEvaluator().run_evaluation(question, result["raw_answer"], result["retrieved_context"])
    )


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "What does inverter fault INV-302 mean and can I restart it?")

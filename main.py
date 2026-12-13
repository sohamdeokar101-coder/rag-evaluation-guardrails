from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.evaluator import RAGEvaluator
from src.pipeline import GuardedRAGPipeline
from src.vector_store import MetadataVectorStore

console = Console()


def main():
    console.print(
        Panel(
            "🛡️ RAG Pipeline with Hallucination Guardrails & Evaluation Engine", style="bold green"
        )
    )

    store = MetadataVectorStore()

    # Seed Document Chunks with Source & Page Metadata
    sample_docs = [
        {
            "id": "doc1_p1",
            "text": "ACME server error ERR-9021 triggers automatic database failover within 30 seconds.",
            "source": "acme_ops_manual.pdf",
            "page": 12,
        },
        {
            "id": "doc1_p2",
            "text": "Engineers must issue 'kubectl rollout restart deployment/acme-service' when memory exceeds 85%.",
            "source": "acme_ops_manual.pdf",
            "page": 14,
        },
    ]

    store.add_documents(sample_docs)
    console.print("📄 Seeded sample documents into vector store with metadata (source, page).")

    pipeline = GuardedRAGPipeline(store)
    evaluator = RAGEvaluator()

    query = "What happens when error ERR-9021 occurs?"
    console.print(f"\n[bold yellow]❓ Query:[/bold yellow] {query}")

    result = pipeline.query(query, source_filter="acme_ops_manual.pdf")
    metrics = evaluator.run_evaluation(query, result["answer"], result["retrieved_context"])

    # Output Citations Table
    citation_table = Table(title="Retrieved Document Metadata Citations")
    citation_table.add_column("Document Source", style="cyan")
    citation_table.add_column("Page", style="magenta")
    for cite in result["citations"]:
        citation_table.add_row(cite["source"], str(cite["page"]))
    console.print(citation_table)

    # Output Guardrail and Metric Results
    console.print(Panel(result["answer"], title="💡 Generated RAG Answer", border_style="green"))

    eval_table = Table(title="Evaluation & Guardrail Metrics")
    eval_table.add_column("Metric", style="bold yellow")
    eval_table.add_column("Score / Flag", style="bold green")
    eval_table.add_row("Is Grounded (Guardrail)", str(result["is_grounded"]))
    eval_table.add_row("Confidence Score", str(result["confidence_score"]))
    eval_table.add_row("Answer Faithfulness", str(metrics["answer_faithfulness"]))
    eval_table.add_row("Context Relevance", str(metrics["context_relevance"]))

    console.print(eval_table)


if __name__ == "__main__":
    main()

from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from src.dense_retriever import sentence_transformer_embedder
from src.evaluator import RAGEvaluator
from src.pipeline import GuardedRAGPipeline
from src.retriever import HybridRetriever

app = FastAPI(title="Hybrid RAG with evaluation and hallucination guardrail")
_state = {"chunks": [], "pipeline": None, "embed": None}
_evaluator = RAGEvaluator()


class Chunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    page: int = 1


class Query(BaseModel):
    query: str
    source: Optional[str] = None


@app.post("/ingest")
def ingest(chunks: List[Chunk]):
    _state["chunks"].extend(c.model_dump() for c in chunks)
    # BM25 needs the whole corpus, so the index is rebuilt on each ingest (fine for small corpora)
    if _state["embed"] is None:  # load the embedding model on first use
        _state["embed"] = sentence_transformer_embedder()
    _state["pipeline"] = GuardedRAGPipeline(HybridRetriever(_state["chunks"], _state["embed"], db_path="data/chroma_db"))
    return {"ingested": len(chunks), "total_chunks": len(_state["chunks"])}


@app.post("/query")
def query(q: Query):
    if _state["pipeline"] is None:
        return {"error": "No documents ingested yet. POST to /ingest first."}
    result = _state["pipeline"].query(q.query, source=q.source)
    result["evaluation_metrics"] = _evaluator.run_evaluation(q.query, result["raw_answer"], result["retrieved_context"])
    return result

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from src.vector_store import MetadataVectorStore
from src.pipeline import GuardedRAGPipeline
from src.evaluator import RAGEvaluator

app = FastAPI(title="Context-Aware RAG with Evaluation & Hallucination Guardrails")

store = MetadataVectorStore()
pipeline = GuardedRAGPipeline(vector_store=store)
evaluator = RAGEvaluator()


class DocumentIngest(BaseModel):
    id: str
    text: str
    source: str
    page: int


class QueryRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None


@app.post("/ingest")
def ingest_documents(documents: List[DocumentIngest]):
    docs = [doc.dict() for doc in documents]
    store.add_documents(docs)
    return {"message": f"Successfully ingested {len(documents)} document chunk(s)."}


@app.post("/query")
def process_query(req: QueryRequest):
    result = pipeline.query(req.query, source_filter=req.source_filter)
    metrics = evaluator.run_evaluation(req.query, result["answer"], result["retrieved_context"])
    result["evaluation_metrics"] = metrics
    return result
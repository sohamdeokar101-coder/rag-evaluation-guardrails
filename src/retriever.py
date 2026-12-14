from typing import Any

from src.dense_retriever import DenseRetriever, EmbedFn
from src.fusion import reciprocal_rank_fusion
from src.sparse_retriever import SparseBM25Retriever


class HybridRetriever:
    """BM25 + dense embeddings, combined with Reciprocal Rank Fusion.

    mode: "bm25", "dense" or "hybrid". The benchmark compares all three.
    """

    def __init__(self, chunks: list[dict[str, Any]], embed: EmbedFn, db_path: str | None = None):
        self.chunks = chunks
        self.sparse = SparseBM25Retriever(chunks)
        self.dense = DenseRetriever(embed, db_path=db_path)
        self.dense.add_chunks(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid",
        source: str | None = None,
        candidates: int = 10,
    ) -> list[dict[str, Any]]:
        if mode == "dense":
            return self.dense.search(query, top_k=top_k, source=source)
        sparse = self.sparse.search(query, top_k=candidates)
        if source:
            sparse = [c for c in sparse if c["source"] == source]
        if mode == "bm25":
            return sparse[:top_k]
        if mode != "hybrid":
            raise ValueError(f"unknown mode: {mode}")
        dense = self.dense.search(query, top_k=candidates, source=source)
        return reciprocal_rank_fusion(dense, sparse, top_k=top_k)

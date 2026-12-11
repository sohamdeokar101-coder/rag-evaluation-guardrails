from typing import Any, Dict, List

from rank_bm25 import BM25Okapi

from src.text import tokenize


class SparseBM25Retriever:
    """BM25 keyword retriever. Strong on exact identifiers such as error codes and commands."""

    def __init__(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        self.corpus_tokens = [tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.bm25:
            return []
        q = tokenize(query)
        scores = self.bm25.get_scores(q)
        q_set = set(q)
        hits = [
            {**self.chunks[i], "sparse_score": float(s)}
            for i, s in enumerate(scores)
            if q_set & set(self.corpus_tokens[i])  # at least one shared term
        ]
        hits.sort(key=lambda c: c["sparse_score"], reverse=True)
        return hits[:top_k]

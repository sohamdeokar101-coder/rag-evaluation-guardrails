from typing import Any, Callable, Dict, List, Optional, Sequence

import chromadb

EmbedFn = Callable[[Sequence[str]], List[List[float]]]


def sentence_transformer_embedder(model_name: str = "all-MiniLM-L6-v2") -> EmbedFn:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(list(texts), normalize_embeddings=True).tolist()


class DenseRetriever:
    """Embedding search in ChromaDB (cosine), with an optional filter on the source document."""

    def __init__(self, embed: EmbedFn, db_path: Optional[str] = None, collection: str = "chunks"):
        self.embed = embed
        client = chromadb.PersistentClient(path=db_path) if db_path else chromadb.EphemeralClient()
        try:  # an ephemeral client is shared per process, so start clean
            if not db_path:
                client.delete_collection(collection)
        except Exception:
            pass
        self.collection = client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=self.embed([c["text"] for c in chunks]),
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"], "page": int(c.get("page", 1))} for c in chunks],
        )

    def search(self, query: str, top_k: int = 5, source: Optional[str] = None) -> List[Dict[str, Any]]:
        n = self.collection.count()
        if n == 0:
            return []
        res = self.collection.query(
            query_embeddings=self.embed([query]),
            n_results=min(top_k, n),
            where={"source": source} if source else None,
        )
        return [
            {
                "chunk_id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "source": res["metadatas"][0][i]["source"],
                "page": res["metadatas"][0][i]["page"],
                "dense_distance": res["distances"][0][i],
            }
            for i in range(len(res["ids"][0]))
        ]

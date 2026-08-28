import os
from typing import List, Dict, Any, Optional
import chromadb
from sentence_transformers import SentenceTransformer


class MetadataVectorStore:
    """ChromaDB Vector Store supporting metadata filtering (document source, page numbers)."""

    def __init__(self, db_path: str = "data/chroma_db", collection_name: str = "guarded_docs"):
        os.makedirs(db_path, exist_ok=True)
        self.client = chromadb.PersistentClient(path=db_path)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, docs: List[Dict[str, Any]]):
        """
        Ingests document chunks with metadata into ChromaDB.
        Expected doc keys: id, text, source, page
        """
        if not docs:
            return

        ids = [doc["id"] for doc in docs]
        texts = [doc["text"] for doc in docs]
        metadatas = [{"source": doc["source"], "page": int(doc["page"])} for doc in docs]
        embeddings = self.embedder.encode(texts).tolist()

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

    def search(self, query: str, top_k: int = 3, source_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Queries vector database with optional document source metadata filtering."""
        if self.collection.count() == 0:
            return []

        query_emb = self.embedder.encode([query]).tolist()
        where_clause = {"source": source_filter} if source_filter else None

        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=min(top_k, self.collection.count()),
            where=where_clause
        )

        retrieved = []
        if results and results["documents"]:
            for idx in range(len(results["documents"][0])):
                retrieved.append({
                    "id": results["ids"][0][idx],
                    "text": results["documents"][0][idx],
                    "source": results["metadatas"][0][idx]["source"],
                    "page": results["metadatas"][0][idx]["page"],
                    "distance": results["distances"][0][idx] if "distances" in results else 0.0
                })

        return retrieved
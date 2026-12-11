from typing import List, Dict, Any


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    k: int = 60,
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Combines dense and sparse ranked lists using Reciprocal Rank Fusion (RRF).
    Formula: RRF_Score(d) = sum(1 / (k + rank(d)))
    """
    rrf_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}

    # 1. Process Dense Vector Ranks
    for rank, chunk in enumerate(dense_results, start=1):
        chunk_id = chunk["chunk_id"]
        chunk_map[chunk_id] = chunk
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (k + rank))

    # 2. Process Sparse BM25 Ranks
    for rank, chunk in enumerate(sparse_results, start=1):
        chunk_id = chunk["chunk_id"]
        if chunk_id not in chunk_map:
            chunk_map[chunk_id] = chunk
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (k + rank))

    # 3. Sort chunks by descending RRF score
    sorted_chunks = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

    fused_results = []
    for chunk_id, score in sorted_chunks[:top_k]:
        chunk_data = chunk_map[chunk_id].copy()
        chunk_data["rrf_score"] = round(score, 6)
        fused_results.append(chunk_data)

    return fused_results
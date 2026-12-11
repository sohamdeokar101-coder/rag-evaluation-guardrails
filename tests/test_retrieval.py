import json
from pathlib import Path

import pytest

from src.evaluator import hit_at_k, reciprocal_rank
from src.fusion import reciprocal_rank_fusion
from src.ingestion import chunk_text
from src.retriever import HybridRetriever
from src.sparse_retriever import SparseBM25Retriever


def test_bm25_matches_identifier(chunks):
    hits = SparseBM25Retriever(chunks).search("ERR-9021", top_k=1)
    assert hits[0]["chunk_id"] == "c1"


def test_rrf_prefers_items_in_both_lists():
    dense = [{"chunk_id": "a"}, {"chunk_id": "b"}]
    sparse = [{"chunk_id": "b"}, {"chunk_id": "c"}]
    assert reciprocal_rank_fusion(dense, sparse, top_k=2)[0]["chunk_id"] == "b"


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_retriever_modes(chunks, fake_embed, mode):
    r = HybridRetriever(chunks, fake_embed)
    assert r.search("ERR-9021 database failover", top_k=1, mode=mode)[0]["chunk_id"] == "c1"


def test_source_filter(chunks, fake_embed):
    r = HybridRetriever(chunks, fake_embed)
    results = r.search("approved two weeks", top_k=3, source="ops.txt")
    assert results and all(c["source"] == "ops.txt" for c in results)


def test_metrics():
    assert hit_at_k(["x", "y"], ["y"], 1) == 0.0
    assert hit_at_k(["x", "y"], ["y"], 2) == 1.0
    assert reciprocal_rank(["x", "y"], ["y"]) == 0.5
    assert reciprocal_rank(["x"], ["z"]) == 0.0


def test_chunking_overlap():
    pieces = chunk_text("abcdefghij", chunk_size=4, overlap=1)
    assert pieces[:3] == ["abcd", "defg", "ghij"]


def test_benchmark_labels_point_to_real_chunks():
    bench = Path(__file__).parents[1] / "benchmark"
    ids = {json.loads(l)["chunk_id"] for l in (bench / "corpus.jsonl").read_text().splitlines()}
    qs = [json.loads(l) for l in (bench / "questions.jsonl").read_text().splitlines()]
    assert len(qs) == 30
    assert all(set(q["relevant"]) <= ids for q in qs)

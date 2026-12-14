"""Retrieval benchmark: BM25 vs dense vs hybrid (RRF) on a hand-labelled question set.

Run: python -m benchmark.run_benchmark
Needs no LLM. Downloads the all-MiniLM-L6-v2 embedding model on first run.
"""

import json
import os
from pathlib import Path
from statistics import mean

from src.dense_retriever import sentence_transformer_embedder
from src.evaluator import hit_at_k, reciprocal_rank
from src.retriever import HybridRetriever

HERE = Path(__file__).parent
MODES = ["bm25", "dense", "hybrid"]
GROUPS = {"identifier": range(0, 8), "paraphrased": range(8, 22), "mixed": range(22, 30)}


def load(name):
    with open(HERE / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def evaluate(retriever, questions, k=3, candidates=10):
    rows = {}
    for mode in MODES:
        per_q = []
        for q in questions:
            ids = [
                c["chunk_id"] for c in retriever.search(q["question"], top_k=candidates, mode=mode)
            ]
            per_q.append(
                {
                    "hit1": hit_at_k(ids, q["relevant"], 1),
                    "hitk": hit_at_k(ids, q["relevant"], k),
                    "rr": reciprocal_rank(ids, q["relevant"]),
                }
            )
        rows[mode] = per_q
    return rows


def to_markdown(rows, k=3):
    lines = [
        f"| Retriever | Hit@1 | Hit@{k} | MRR | Hit@1 identifier | Hit@1 paraphrased | Hit@1 mixed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, per_q in rows.items():
        g = {name: mean(per_q[i]["hit1"] for i in idx) for name, idx in GROUPS.items()}
        lines.append(
            f"| {mode} | {mean(r['hit1'] for r in per_q):.2f} | {mean(r['hitk'] for r in per_q):.2f} | "
            f"{mean(r['rr'] for r in per_q):.2f} | {g['identifier']:.2f} | {g['paraphrased']:.2f} | {g['mixed']:.2f} |"
        )
    return "\n".join(lines)


def main():
    corpus, questions = load("corpus.jsonl"), load("questions.jsonl")
    retriever = HybridRetriever(corpus, sentence_transformer_embedder())
    table = to_markdown(evaluate(retriever, questions))
    header = f"Retrieval benchmark: {len(questions)} questions over {len(corpus)} chunks\n\n"
    print(header + table)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "benchmark.md").write_text(header + table + "\n", encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("## " + header + table + "\n")


if __name__ == "__main__":
    main()

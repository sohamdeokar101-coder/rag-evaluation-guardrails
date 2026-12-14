# Hybrid RAG with retrieval benchmark and hallucination guardrail

[![CI](https://github.com/sohamdeokar101-coder/rag-evaluation-guardrails/actions/workflows/ci.yml/badge.svg)](https://github.com/sohamdeokar101-coder/rag-evaluation-guardrails/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A retrieval-augmented generation (RAG) service that combines **BM25 keyword search** and **dense embeddings** with Reciprocal Rank Fusion. It answers with **source and page citations** and **withholds answers** that aren't grounded in the retrieved text. A **retrieval benchmark** checks whether hybrid search actually beats each method on its own. On this corpus it doesn't, and the README explains why.

## Architecture

```
documents (.txt/.pdf) ──► chunking (source, page, chunk_id)
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
        BM25 (rank-bm25)              Dense (MiniLM + ChromaDB, cosine)
               └───────────────┬───────────────┘
                               ▼
                 Reciprocal Rank Fusion (k = 60)
                               ▼
              LLM answer with [source, page] citations
                               ▼
         Groundedness guardrail ──► answer, or "withheld"
                               ▼
              FastAPI: POST /ingest, POST /query
```

## Retrieval benchmark

`benchmark/` holds a hand-written field service handbook for solar, battery, wallbox and heat pump installations (24 chunks), and **30 labelled questions** in three groups:

- **identifier** (8): error codes and exact terms, such as "What does INV-302 mean?"
- **paraphrased** (14): everyday wording that shares few words with the source, such as "My electric car stops charging after an hour"
- **mixed** (8)

```bash
python -m benchmark.run_benchmark
```

Results from [GitHub Actions](https://github.com/sohamdeokar101-coder/rag-evaluation-guardrails/actions/workflows/ci.yml) (all-MiniLM-L6-v2, top 10 candidates per retriever, RRF k = 60):

| Retriever | Hit@1 | Hit@3 | MRR | Hit@1 identifier | Hit@1 paraphrased | Hit@1 mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.77 | 0.90 | 0.83 | 1.00 | 0.57 | 0.88 |
| Dense | **0.97** | **1.00** | **0.98** | 1.00 | **0.93** | 1.00 |
| Hybrid (RRF) | 0.87 | 0.93 | 0.91 | 1.00 | 0.71 | 1.00 |

**What this shows.** On this corpus, dense retrieval alone wins, and plain RRF *lowers* its accuracy. All three methods handle error codes perfectly. On paraphrased questions BM25 ranks wrong chunks highly because of shared everyday words, and equal-weight RRF pulls those chunks up. The next step is a weighted fusion (or BM25 used only when the query contains an identifier), tuned on a separate dev set rather than these 30 questions.

The corpus is small and written for this project, so treat the numbers as a sanity check of the retrieval design, not a general claim.

## Guardrail and metrics

- **Guardrail.** The share of the answer's content words (stopwords removed, whole words only) found in the retrieved chunks. Below 0.6, the answer is withheld. This is a lexical check: it catches answers that drift away from the sources, but it can't verify logic. An NLI model or LLM-as-judge is the natural next step.
- **Answer faithfulness / context relevance.** The same word-level overlap, reported per query by the API.
- **Retrieval metrics.** Hit@1, Hit@3 and MRR against the labelled chunk ids.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # points to a local Ollama server by default
python -m pytest -q             # 13 tests, no model download needed
python -m benchmark.run_benchmark
python main.py "What does inverter fault INV-302 mean?"   # needs Ollama running
uvicorn src.api:app --reload    # POST /ingest, POST /query
```

## Project structure

```
src/sparse_retriever.py  BM25
src/dense_retriever.py   embeddings in ChromaDB (persistent or in-memory)
src/fusion.py            Reciprocal Rank Fusion
src/retriever.py         bm25 | dense | hybrid behind one interface
src/guardrails.py        groundedness check
src/evaluator.py         Hit@k, MRR, faithfulness, relevance
src/pipeline.py          retrieval -> LLM -> guardrail
src/api.py               FastAPI service
benchmark/               corpus, labelled questions, benchmark script
tests/                   offline tests (a hashed fake embedder replaces the model)
```

This repository combines the earlier `hybrid-search-rag-system` (BM25, dense and RRF retrieval) with this one (guardrail, evaluation and API).

## Development

```bash
pip install ruff pytest
ruff check .      # lint
ruff format .     # auto-format
pytest            # tests
```

## License

Released under the [MIT License](LICENSE).

# 🛡️ Context-Aware RAG with Evaluation Engine & Hallucination Guardrails

[![CI](https://github.com/sohamdeokar101-coder/rag-evaluation-guardrails/actions/workflows/ci.yml/badge.svg)](https://github.com/sohamdeokar101-coder/rag-evaluation-guardrails/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)


[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4+-orange.svg)](https://www.trychroma.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![PyTest](https://img.shields.io/badge/PyTest-Passed-brightgreen.svg)](https://docs.pytest.org/)



A production-grade Retrieval-Augmented Generation (RAG) system engineered with automated hallucination guardrails, page-level citation tracking, and continuous retrieval evaluation metrics. By evaluating **Answer Faithfulness** and **Context Relevance** at runtime, this system detects and flags ungrounded completions before they reach end users.

---

## 🏛️ System Architecture & Execution Flow

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                      DOCUMENT INGESTION & METADATA INDEX                 │
│  • Metadata Extraction: Document Source (PDF) & Page Numbers             │
│  • ChromaDB Storage with Dense Embedding Vectors                         │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │ Query & Metadata Filter (e.g., source="ops.pdf")
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                     VECTOR SEARCH RETRIEVAL NODE                         │
│  • Similarity Vector Search over Context Snippets                        │
│  • Retained Context & Citation Extraction (Source + Page)                │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │ Retained Chunks + Raw Prompt
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                   LLM GENERATION & CITATION ASSEMBLY                     │
│  • Prompting restricted strictly to context snippets                     │
│  • Candidate Answer Generation                                           │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │ Generated Text + Retained Context
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                   HALLUCINATION GUARDRAIL NODE                           │
│  • Token & Semantic Groundedness Verification                            │
│  • Flag Check: IF Grounded -> Return Answer; ELSE -> Trigger Alert       │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │ Final Verified Answer & Citations
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                   AUTOMATED EVALUATION ENGINE                            │
│  • Answer Faithfulness Score (Ratio of Answer Tokens Grounded)           │
│  • Context Relevance Score (Ratio of Query Intent Covered in Context)    │
└──────────────────────────────────────────────────────────────────────────┘

Key Features

Metadata-Filtered Vector Storage: Ingests document chunks while persisting structured metadata (document source name, page numbers) into ChromaDB for granular citation tracking.

Hallucination Guardrail Node: Intercepts LLM outputs to verify that candidate answers are strictly grounded in retrieved context prior to returning responses.

Quantitative Metric Evaluation: Computes real-time scores for Answer Faithfulness and Context Relevance to benchmark retrieval quality.

Production FastAPI Service: Exposes /ingest and /query endpoints returning cited metadata, confidence scores, and guardrail flags.

Repository Layout
rag-evaluation-guardrails/
├── src/
│   ├── __init__.py
│   ├── vector_store.py   # ChromaDB store with source & page metadata filtering
│   ├── guardrails.py     # Hallucination node verifying strict context grounding
│   ├── pipeline.py       # RAG pipeline with LLM integration & citation formatting
│   ├── evaluator.py      # Metric suite calculating Faithfulness & Context Relevance
│   └── api.py            # FastAPI service exposing ingestion & query routes
├── tests/
│   ├── __init__.py
│   └── test_guardrails.py# PyTest suite for guardrail validation and metrics
├── main.py               # Main CLI execution script with Rich terminal rendering
├── requirements.txt      # Production dependencies
├── .env                  # Environment configuration
├── .gitignore            # Version control exclusions
└── README.md             # Architecture overview & setup instructions

Tech Stack

Vector Database: ChromaDB

Embeddings: SentenceTransformers (all-MiniLM-L6-v2)

LLM Orchestration: Local Ollama / OpenAI API

API Framework: FastAPI & Uvicorn

UI & Terminal Logs: Rich Console

Testing: PyTest

Quickstart Guide

1. Setup Environment
# Clone repository
git clone [https://github.com/sohamdeokar101-coder/rag-evaluation-guardrails.git](https://github.com/sohamdeokar101-coder/rag-evaluation-guardrails.git)
cd rag-evaluation-guardrails

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

2. Execute Pipeline Script
Run main.py to seed sample operational document chunks with source/page metadata, execute vector retrieval, evaluate hallucination guardrails, and display metrics:
python main.py

Sample Terminal Analytics Output
╭──────────────────────────────────────────────────────────────────────────╮
│ 🛡️ RAG Pipeline with Hallucination Guardrails & Evaluation Engine        |
╰──────────────────────────────────────────────────────────────────────────╯
📄 Seeded sample documents into vector store with metadata (source, page).

❓ Query: What happens when error ERR-9021 occurs?

  Retrieved Document Metadata Citations  
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━┓
┃ Document Source     ┃ Page ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━┩
│ acme_ops_manual.pdf │ 12   │
│ acme_ops_manual.pdf │ 14   │
└─────────────────────┴──────┘

╭──────────────────────────────── 💡 Generated RAG Answer ─────────────────────────────────╮
│ Automatic database failover within 30 seconds.                                           │
╰──────────────────────────────────────────────────────────────────────────────────────────╯

      Evaluation & Guardrail Metrics      
┏━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┓
┃ Metric                  ┃ Score / Flag ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━┩
│ Is Grounded (Guardrail) │ True         │
│ Confidence Score        │ 1.0          │
│ Answer Faithfulness     │ 1.0          │
│ Context Relevance       │ 0.6          │
└─────────────────────────┴──────────────┘

---

## 🧪 Development

```bash
cp .env.example .env   # then fill in your local settings (never commit .env)
pip install ruff pytest
ruff check .      # lint
ruff format .     # auto-format
pytest            # run the test suite
```

Every push and pull request runs the same checks in GitHub Actions (`.github/workflows/ci.yml`).

## 📄 License

Released under the [MIT License](LICENSE).

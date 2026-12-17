# 🤖 Agentic AI Crash Course — Python + Gemini

A beginner-friendly, **up-to-date (Dec 2026)** code companion for the *Agentic AI with Security* crash course.
Every module has runnable Python, a `notes.md` that breaks the code down line by line, plain-English concept
explanations, and interview questions.

> Built with the **Gemini Interactions API**, **LangChain 1.x**, **LangGraph 1.x**, **mem0 2.x**,
> **NeMo Guardrails 0.25** and **DeepEval 4.x**. No deprecated APIs.

---

## 🗺️ Roadmap

```mermaid
flowchart LR
    A["00 Gemini basics"] --> B["01 RAG agent<br/>(LangGraph)"]
    B --> C["02 Vectorless RAG"]
    B --> D["03 Reranking"]
    B --> E["04 Memory<br/>(mem0)"]
    B --> F["05 Guardrails"]
    F --> G["06 Gateways"]
    D --> H["07 Evals"]
    C --> H
    G --> H

    classDef core fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef quality fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef safety fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class A,B core
    class C,D,E,H quality
    class F,G safety
```

*(If the diagram shows as plain text in VS Code, install the recommended extension **Markdown Preview Mermaid Support**
— VS Code will suggest it automatically — then press `Ctrl/Cmd+Shift+V`. GitHub renders it natively.)*

## 📚 Modules

| # | Folder | You will learn | Needs |
|---|--------|----------------|-------|
| 00 | `00_gemini_basics` | Gemini Interactions API, structured output, embeddings | Gemini key |
| 01 | `01_rag_langgraph` | RAG, chunking, vector search, tool-calling agent as a graph | Gemini key |
| 02 | `02_vectorless_rag` | Reasoning-based retrieval over a document tree (no embeddings) | Gemini key |
| 03 | `03_reranking` | Why vector search is "close but not right", and how rerankers fix it | Gemini key |
| 04 | `04_memory_mem0` | Long-term memory for assistants (per-user, semantic) | Gemini key |
| 05 | `05_guardrails` | Input/output safety rails: DIY **and** NeMo Guardrails | Gemini key |
| 06 | `06_gateways` | Retries, fallbacks, caching, load-balancing; Portkey | Gemini key (+ Portkey optional) |
| 07 | `07_evals` | Measuring RAG quality with LLM judges and DeepEval | Gemini key |

Suggested order: **00 → 01 → 03 → 02 → 04 → 05 → 06 → 07**.

## 🚀 Quick start

Requires **Python 3.11 – 3.13** (NeMo Guardrails does not support 3.14 yet).
Check yours first: `python3 --version`. **macOS ships Python 3.9, which is too old** — you would see
`No matching distribution found for google-genai>=3.0`. Install a newer one:

```bash
# macOS (Homebrew)
brew install python@3.12
# no Homebrew? download Python 3.12 from https://www.python.org/downloads/
```

Then, from the project folder (delete any old `.venv` made with an older Python: `rm -rf .venv`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python --version                   # must say 3.11, 3.12 or 3.13
pip install --upgrade pip
pip install -r requirements.txt    # note the "s": requirements.txt

cp .env.example .env               # then paste your key from https://aistudio.google.com/apikey
python 00_gemini_basics/hello_interactions.py
```

Run the offline tests any time (no API key, no internet needed):

```bash
pytest
```

## 🔑 Keys and models

| Variable | Purpose | Default |
|----------|---------|---------|
| `GEMINI_API_KEY` | your Google AI Studio key | *(required)* |
| `GEMINI_MODEL` | chat model | `gemini-3.8-flash` (stable alternative: `gemini-3.6-flash`) |
| `GEMINI_EMBED_MODEL` | embedding model | `gemini-embedding-001` |

Model names change quickly. If you get a "model not found" error, check
<https://ai.google.dev/gemini-api/docs/models> and set `GEMINI_MODEL` in `.env`.

## 🆕 What's different from the original video code

| In the video | Here | Why |
|---|---|---|
| Groq LLM, Jina reranker, PageIndex cloud | Gemini for everything (others optional) | One key to manage |
| `generateContent` style calls | **Interactions API** (`client.interactions.create`) | Google's recommended API for new code; the old one is labelled *legacy* |
| `langchain-community` FAISS | `InMemoryVectorStore` from `langchain-core` | `langchain-community` is being sunset |
| `google-generativeai` package | `google-genai` | The old package is deprecated |
| mem0 `search(user_id=…, limit=…)` | `search(query, filters={"user_id": …}, top_k=…)` | mem0 2.x changed the read API |
| NeMo `LLMRails` + Colang 1.0 | `Guardrails` class (IORails engine) + `config.yml` rails | `LLMRails` and Colang were deprecated in 0.25.0 |
| Old pins (`langchain<0.4`, `langgraph<0.3`) | LangChain 1.x / LangGraph 1.x | Current stable releases |

## 🔒 Security note about the original repos

Some of the original course repos contain **API keys committed in plain text** (in notebooks and a `.env` file).
Never reuse those keys, and never commit your own. This project reads keys only from `.env`, which is git-ignored.

## 🧪 What has been tested

All 24 tests in `tests/` run **offline** (fake models, fake embeddings, simulated failures) and verify the logic of
every module: graph wiring, tree building, reranker parsing, guardrail rules, gateway retry/fallback/cache, eval
scoring, mem0 + Qdrant start-up, and NeMo's regex rails. Calls that need the live Gemini API were not run by the
author of this package; if one fails on your machine, the most likely cause is a model name (see above).

## 🗂️ Project layout

```
agentic-ai-crash-course/
├── README.md
├── requirements.txt
├── .env.example
├── common/gemini.py          # shared helpers: ask(), ask_json(), embed()
├── 00_gemini_basics/         # notes.md + 3 scripts
├── 01_rag_langgraph/         # notes.md + ingest / agent / chat / Streamlit app
├── 02_vectorless_rag/        # notes.md + tree index + vectorless pipeline
├── 03_reranking/             # notes.md + 3 rerankers + LangGraph pipeline
├── 04_memory_mem0/           # notes.md + memory assistant + CLI + demo
├── 05_guardrails/            # notes.md + DIY rails + NeMo configs
├── 06_gateways/              # notes.md + mini gateway + Portkey demo
├── 07_evals/                 # notes.md + DeepEval + DIY judge
└── tests/                    # offline test-suite
```

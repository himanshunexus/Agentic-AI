# 03 · Reranking

> **Goal:** fix the classic RAG problem — vector search returns chunks that *look* related but don't *answer* the question — by adding a second, more careful scoring step.

## 1. Big picture

```mermaid
flowchart LR
    Q["❓ Query"] --> R1["🔍 Stage 1: Retrieve<br/>vector search, top 8<br/>fast · approximate"]
    R1 --> R2["⚖️ Stage 2: Rerank<br/>read query + each chunk together<br/>slow · precise"]
    R2 --> TOP["🏆 Top 3"]
    TOP --> GEN["🤖 Generate answer"]
```

```
 10,000 chunks ──vector search──► 8 candidates ──reranker──► best 3 ──► LLM
                  (cheap, fuzzy)                (careful)
```

### Why the first stage gets it wrong

In `corpus.py` most chunks *repeat the query's words* ("attention", "tokens", "relationships") but only **one** actually explains the maths. A bi-encoder compares two *separately made* vectors, so word-heavy decoys can outrank the real answer.

## 2. Concepts in plain English

| Term | Meaning |
|------|---------|
| **Bi-encoder** | Embeds the query and each document **separately**, then compares vectors. Very fast; what vector search uses. |
| **Cross-encoder** | Reads the query **and** a document **together** and outputs one relevance score. Much more accurate, but you can't pre-compute it, so it's slow. |
| **Reranker** | A second-stage model that reorders the retrieved candidates. |
| **Top-K / Top-N** | K = how many you retrieve (8). N = how many you keep after reranking (3). |
| **Recall vs precision** | Stage 1 should have high *recall* (don't miss the answer). Stage 2 raises *precision* (put the best first). |
| **LLM-as-reranker** | Asking an LLM to score each passage. Flexible, no extra service, but slower and costs tokens. |

## 3. Code breakdown

### `corpus.py`
`DOCS` (10 chunks), `ANSWER_INDEX = 6` (the real answer) and `QUERY`. Designed so you can *see* the failure.

### `rerankers.py` — three interchangeable rerankers

All share one signature: `(query, docs, top_n) -> [(original_index, score), ...]` best first, so you can swap them.

**1. Gemini (default — only needs your Gemini key)**

```python
class DocScore(BaseModel):
    index: int
    score: float    # 0..10

def rerank_with_gemini(query, docs, top_n=4, json_fn=ask_json):
    listing = "\n".join(f"[{i}] {d}" for i, d in enumerate(docs))
    result = json_fn(prompt, DocScores)
    valid = [s for s in result.scores if 0 <= s.index < len(docs)]
    ranked = sorted(valid, key=lambda s: s.score, reverse=True)[:top_n]
```
* We number the passages so the model can refer to them by `index`.
* The prompt says *"score how well it ANSWERS (not just shares words)"* — this is what beats the decoys.
* We **drop invalid indexes** (a model may hallucinate `99`) and sort best-first.

**2. Jina API** (`rerank_with_jina`) — a dedicated reranking model behind an HTTP API. Needs `JINA_API_KEY`. Fast and cheap per call.

**3. Local cross-encoder** (`rerank_with_local_cross_encoder`) — free, runs on your laptop (`pip install sentence-transformers`, ~90 MB download). Great privacy and cost, needs CPU/GPU.

### `rerank_graph.py` — a 3-node LangGraph

```python
class RagState(TypedDict, total=False):
    query: str
    retrieved: list[str]
    reranked: list[str]
    answer: str
```
Unlike module 01's `MessagesState`, here the state is a **custom `TypedDict`** — each node writes its own key. `total=False` means keys may be missing until a node fills them.

```python
START → retrieve → rerank → generate → END
```
A straight line (no loop). `build_rerank_graph` takes `rerank_fn` and `answer_fn` as arguments so tests can plug in fakes.

### `rerank_demo.py`
Prints the rank of the real answer **before** and **after** reranking, then runs the full graph. Look for `<-- the real answer`.

## 4. Run it

```bash
python 03_reranking/rerank_demo.py
```

What to look for: the real answer should rank higher after step 2 than after step 1. (Exact ranks depend on the embedding model, so your step-1 order may differ from mine; the point is the improvement.)

## 5. Choosing a reranker

| Option | Quality | Speed | Cost | Setup |
|--------|---------|-------|------|-------|
| Gemini LLM | good | slow | tokens | none |
| Jina / Cohere API | very good | fast | per-call | API key |
| Local cross-encoder | good | medium | free | model download |

Other options in the wild: Cohere Rerank, Voyage Rerank, BGE rerankers, Vertex AI Ranking API.

## 6. Common mistakes

| Symptom | Fix |
|---------|-----|
| Reranking the whole corpus | Only rerank the top-K (8–50). Cross-encoders are too slow for everything. |
| Retrieving only 3 then reranking | Retrieve **more** (K) than you keep (N), otherwise reranking has nothing to reorder. |
| Scores inconsistent between runs | LLM scores vary a little. Use ranks, not raw scores; or use a dedicated reranker. |
| Passing the whole document | Rerank *chunks*; cross-encoders have input limits. |

## 7. Interview questions

**Q1. Why add a reranker if we already have vector search?**
Vector search (bi-encoder) is fast but approximate. A reranker (cross-encoder) reads query and passage together for much better precision, applied only to a short candidate list.

**Q2. Bi-encoder vs cross-encoder?**
Bi-encoder: separate embeddings, pre-computable, fast, less accurate. Cross-encoder: joint scoring, not pre-computable, slow, more accurate.

**Q3. Why not use a cross-encoder for the whole corpus?**
Cost is O(N) model calls per query — too slow. So: cheap retrieval first, expensive rerank on top-K.

**Q4. How do you pick K and N?**
K large enough that the answer is almost always inside (measure recall@K); N small enough to keep the prompt focused. Typical: K=20–50, N=3–5.

**Q5. What metrics show reranking helps?**
Recall@K, MRR, nDCG for retrieval; faithfulness/answer relevancy for end-to-end (module 07).

**Q6. What is hybrid search?**
Combining keyword (BM25) and vector scores, often followed by reranking.

## 8. Further reading
* Sentence-Transformers cross-encoders: <https://www.sbert.net>

"""Three ways to rerank. Default = Gemini (needs only your Gemini key)."""
from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field  # noqa: E402

from common.gemini import ask_json  # noqa: E402


class DocScore(BaseModel):
    index: int = Field(description="0-based index of the passage as listed in the prompt")
    score: float = Field(description="Relevance from 0 (useless) to 10 (fully answers the question)")


class DocScores(BaseModel):
    scores: list[DocScore]


def rerank_with_gemini(query: str, docs: list[str], top_n: int = 4, json_fn=ask_json) -> list[tuple[int, float]]:
    """LLM-as-reranker. Returns [(original_index, score), ...] best first."""
    listing = "\n".join(f"[{i}] {d}" for i, d in enumerate(docs))
    prompt = (
        "Score how well each passage ANSWERS the question (not just shares words with it).\n"
        "Give every passage a score from 0 to 10.\n\n"
        f"Question: {query}\n\nPassages:\n{listing}"
    )
    result = json_fn(prompt, DocScores)
    valid = [s for s in result.scores if 0 <= s.index < len(docs)]
    ranked = sorted(valid, key=lambda s: s.score, reverse=True)[:top_n]
    return [(s.index, s.score) for s in ranked]


def rerank_with_jina(query: str, docs: list[str], top_n: int = 4) -> list[tuple[int, float]]:
    """Optional: dedicated reranker API (needs JINA_API_KEY)."""
    import requests

    response = requests.post(
        "https://api.jina.ai/v1/rerank",
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={"model": "jina-reranker-v2-base-multilingual", "query": query, "top_n": top_n, "documents": docs},
        timeout=30,
    )
    response.raise_for_status()
    return [(r["index"], r["relevance_score"]) for r in response.json()["results"]]


def rerank_with_local_cross_encoder(query: str, docs: list[str], top_n: int = 4) -> list[tuple[int, float]]:
    """Optional: free local model (pip install sentence-transformers; downloads ~90 MB)."""
    from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    scores = model.predict([(query, d) for d in docs])
    ranked = sorted(enumerate(scores), key=lambda p: p[1], reverse=True)[:top_n]
    return [(i, float(s)) for i, s in ranked]

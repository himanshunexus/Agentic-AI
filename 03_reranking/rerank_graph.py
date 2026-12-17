"""LangGraph pipeline:  retrieve  ->  rerank  ->  generate."""
from __future__ import annotations

from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph


class RagState(TypedDict, total=False):
    query: str
    retrieved: list[str]   # top-K from the fast vector search
    reranked: list[str]    # top-N after the careful reranker
    answer: str


def build_rerank_graph(
    vectorstore,
    rerank_fn: Callable[[str, list[str], int], list[tuple[int, float]]],
    answer_fn: Callable[[str, list[str]], str],
    top_k: int = 8,
    top_n: int = 3,
):
    def retrieve(state: RagState) -> dict:
        docs = vectorstore.similarity_search(state.get("query", ""), k=top_k)
        return {"retrieved": [d.page_content for d in docs]}

    def rerank(state: RagState) -> dict:
        retrieved = state.get("retrieved", [])
        ranked = rerank_fn(state.get("query", ""), retrieved, top_n)
        return {"reranked": [retrieved[i] for i, _ in ranked]}

    def generate(state: RagState) -> dict:
        return {"answer": answer_fn(state.get("query", ""), state.get("reranked", []))}

    g = StateGraph(RagState)
    g.add_node("retrieve", retrieve)
    g.add_node("rerank", rerank)
    g.add_node("generate", generate)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "generate")
    g.add_edge("generate", END)
    return g.compile()

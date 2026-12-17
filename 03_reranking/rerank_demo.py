"""See reranking fix a bad vector-search ordering.

Run:  python 03_reranking/rerank_demo.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from corpus import ANSWER_INDEX, DOCS, QUERY  # noqa: E402
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402
from rerank_graph import build_rerank_graph  # noqa: E402
from rerankers import rerank_with_gemini  # noqa: E402

from common.gemini import ask, get_embeddings  # noqa: E402


def answer_fn(query: str, passages: list[str]) -> str:
    context = "\n\n".join(passages)
    return ask(f"Answer using ONLY this context.\n\nContext:\n{context}\n\nQuestion: {query}")


def main() -> None:
    store = InMemoryVectorStore.from_texts(DOCS, get_embeddings())

    print("=== Step 1: plain vector search (bi-encoder), top 8 ===")
    hits = store.similarity_search_with_score(QUERY, k=8)
    order = [DOCS.index(d.page_content) for d, _ in hits]
    for rank, ((doc, score), idx) in enumerate(zip(hits, order), 1):
        mark = "  <-- the real answer" if idx == ANSWER_INDEX else ""
        print(f"{rank}. score={score:.3f} idx={idx}{mark}")
    print(f"Answer chunk is at rank {order.index(ANSWER_INDEX) + 1}")

    print("\n=== Step 2: rerank those 8 with Gemini ===")
    texts = [d.page_content for d, _ in hits]
    for rank, (i, score) in enumerate(rerank_with_gemini(QUERY, texts, top_n=8), 1):
        mark = "  <-- the real answer" if order[i] == ANSWER_INDEX else ""
        print(f"{rank}. relevance={score:.1f} idx={order[i]}{mark}")

    print("\n=== Step 3: full pipeline (retrieve -> rerank -> generate) ===")
    graph = build_rerank_graph(store, lambda q, d, n: rerank_with_gemini(q, d, n), answer_fn, top_k=8, top_n=3)
    print(graph.invoke({"query": QUERY})["answer"])


if __name__ == "__main__":
    main()

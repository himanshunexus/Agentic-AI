from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from corpus import ANSWER_INDEX, DOCS
from rerank_graph import build_rerank_graph
from rerankers import DocScore, DocScores, rerank_with_gemini


def test_rerank_orders_by_score_and_drops_bad_indexes():
    def fake_json(prompt, schema):
        return DocScores(scores=[DocScore(index=0, score=2), DocScore(index=1, score=9), DocScore(index=99, score=10)])

    assert rerank_with_gemini("q", ["a", "b"], top_n=2, json_fn=fake_json) == [(1, 9), (0, 2)]


def test_graph_runs_retrieve_rerank_generate():
    store = InMemoryVectorStore.from_texts(DOCS, DeterministicFakeEmbedding(size=32))
    answer_chunk = DOCS[ANSWER_INDEX]

    def fake_rerank(query, docs, n):
        best = docs.index(answer_chunk) if answer_chunk in docs else 0
        return [(best, 10.0)]

    graph = build_rerank_graph(store, fake_rerank, lambda q, ps: f"{len(ps)} passage(s)", top_k=10, top_n=1)
    out = graph.invoke({"query": "anything"})
    assert out["answer"] == "1 passage(s)" and out["reranked"] == [answer_chunk]

import pytest

pytest.importorskip("mem0")


def test_memory_boots_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    import memory_agent as m

    cfg = m.build_config(tmp_path)
    assert cfg["vector_store"]["config"]["embedding_model_dims"] == cfg["embedder"]["config"]["embedding_dims"] == 768
    assistant = m.MemoryAssistant(cfg)  # builds Qdrant files locally; no network needed
    assert assistant.all_memories("nobody") == []

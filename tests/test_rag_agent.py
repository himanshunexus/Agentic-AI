from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent import build_agent, run_question
from vectorstore import build_index, load_chunks, load_index, save_index


class ScriptedModel(BaseChatModel):
    """Pretends to be an LLM: first asks for a tool, then gives a final answer."""

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if any(m.type == "tool" for m in messages):
            msg = AIMessage(content="The result is 42.")
        else:
            msg = AIMessage(content="", tool_calls=[{"name": "multiply", "args": {"a": 6, "b": 7}, "id": "c1"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_chunks_have_source():
    chunks = load_chunks()
    assert len(chunks) >= 5 and chunks[0].metadata["source"] == "ai_concepts.txt"


def test_index_roundtrip(tmp_path):
    emb = DeterministicFakeEmbedding(size=16)
    store = build_index(emb)
    save_index(store, tmp_path / "s.json")
    again = load_index(emb, tmp_path / "s.json")
    assert again.similarity_search("RAG", k=2)


def test_agent_loops_through_tool():
    emb = DeterministicFakeEmbedding(size=16)
    agent = build_agent(ScriptedModel(), build_index(emb))
    answer, trace = run_question(agent, "What is 6 times 7?")
    assert answer == "The result is 42."
    assert trace == [{"tool": "multiply", "args": {"a": 6, "b": 7}}]

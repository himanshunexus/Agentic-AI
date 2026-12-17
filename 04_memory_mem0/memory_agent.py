"""A chat assistant with long-term memory (mem0 + Qdrant + Gemini).

mem0 v2 notes (different from older tutorials):
  * read APIs take filters={"user_id": ...} and top_k (NOT user_id=/limit=)
  * add() still takes user_id=...
"""
from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE / ".data"
DATA_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MEM0_DIR", str(DATA_DIR / "mem0_home"))  # must be set before importing mem0
os.environ.setdefault("MEM0_TELEMETRY", "False")

from mem0 import Memory  # noqa: E402

from common.gemini import ask, get_api_key, get_embed_model_name, get_model_name  # noqa: E402

EMBED_DIMS = 768  # gemini-embedding-001 can output 768 dims; must match Qdrant's size

SYSTEM = (
    "You are a friendly personal assistant. Use the MEMORIES below when they are relevant, "
    "but do not mention that you have a memory system.\n\nMEMORIES:\n{memories}"
)


def build_config(data_dir: pathlib.Path = DATA_DIR) -> dict:
    return {
        "llm": {"provider": "gemini", "config": {"model": get_model_name(), "api_key": get_api_key()}},
        "embedder": {
            "provider": "gemini",
            "config": {"model": get_embed_model_name(), "api_key": get_api_key(), "embedding_dims": EMBED_DIMS},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "assistant_memories",
                "path": str(data_dir / "qdrant"),  # local files, no server needed
                "embedding_model_dims": EMBED_DIMS,
                "on_disk": True,
            },
        },
    }


class MemoryAssistant:
    def __init__(self, config: dict | None = None):
        self.memory = Memory.from_config(config or build_config())

    def recall(self, user_id: str, query: str, top_k: int = 5) -> list[str]:
        found = self.memory.search(query, filters={"user_id": user_id}, top_k=top_k)
        return [item["memory"] for item in found.get("results", [])]

    def chat(self, user_id: str, message: str) -> tuple[str, list[str]]:
        memories = self.recall(user_id, message)
        block = "\n".join(f"- {m}" for m in memories) or "(nothing yet)"
        reply = ask(message, system_instruction=SYSTEM.format(memories=block))
        # mem0 reads the exchange and stores only the useful facts
        self.memory.add(
            [{"role": "user", "content": message}, {"role": "assistant", "content": reply}],
            user_id=user_id,
        )
        return reply, memories

    def all_memories(self, user_id: str) -> list[dict]:
        return self.memory.get_all(filters={"user_id": user_id}).get("results", [])

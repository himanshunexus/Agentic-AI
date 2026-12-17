"""Scripted tour of mem0: add -> search -> get_all -> update -> delete -> isolation.

Run:  python 04_memory_mem0/demo.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from memory_agent import MemoryAssistant  # noqa: E402


def main() -> None:
    bot = MemoryAssistant()
    alice, bob = "alice", "bob"

    print("1) Teach Alice's assistant some facts")
    bot.chat(alice, "I'm vegetarian, I live in Pune and I'm preparing for backend interviews.")
    bot.chat(bob, "I love steak and I'm a night-shift nurse.")

    print("\n2) What was stored for Alice?")
    for m in bot.all_memories(alice):
        print("  -", m["memory"])

    print("\n3) Recall in a NEW question (semantic search, no keyword match needed)")
    print("  ", bot.recall(alice, "What should I cook for dinner?"))

    print("\n4) Isolation: Alice's memories never leak to Bob")
    print("  ", bot.recall(bob, "What should I cook for dinner?"))

    print("\n5) Update + delete")
    items = bot.all_memories(alice)
    if items:
        first = items[0]["id"]
        bot.memory.update(first, "Alice is vegetarian and lives in Mumbai")
        print("  updated:", (bot.memory.get(first) or {}).get("memory"))
        bot.memory.delete(first)
        print("  deleted, remaining:", len(bot.all_memories(alice)))


if __name__ == "__main__":
    main()

"""Chat in the terminal. Memories survive restarts.

Run:  python 04_memory_mem0/cli.py --user mahi
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from memory_agent import MemoryAssistant  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="demo_user")
    user = parser.parse_args().user
    assistant = MemoryAssistant()
    print(f"Chatting as '{user}'. Commands: /memories, /quit")
    while True:
        text = input("\nYou: ").strip()
        if text in {"/quit", ""}:
            break
        if text == "/memories":
            for m in assistant.all_memories(user):
                print(f"  - {m['memory']}  (id={m['id']})")
            continue
        reply, used = assistant.chat(user, text)
        if used:
            print(f"  [recalled {len(used)} memories]")
        print(f"Assistant: {reply}")


if __name__ == "__main__":
    main()

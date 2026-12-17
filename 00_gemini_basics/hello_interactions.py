"""Your first Gemini calls with the Interactions API.

Run:  python 00_gemini_basics/hello_interactions.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common.gemini import ask, chat_turn, get_model_name  # noqa: E402


def main() -> None:
    print(f"Using model: {get_model_name()}\n")

    # 1) One-shot question
    print("1) One-shot:")
    print(ask("Explain RAG in two sentences for a beginner."))

    # 2) System instruction = rules the model must follow
    print("\n2) With a system instruction:")
    print(ask("What is a vector database?", system_instruction="Answer like a friendly teacher, max 3 sentences."))

    # 3) Multi-turn chat. The *server* remembers the conversation; we only pass
    #    the id of the previous turn (chat_turn returns it for us).
    print("\n3) Multi-turn:")
    _, turn1_id = chat_turn("Hi, my name is Mahi.")
    reply, _ = chat_turn("What is my name?", previous_id=turn1_id)
    print(reply)


if __name__ == "__main__":
    main()

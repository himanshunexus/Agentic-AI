"""Terminal chat with the agent.

Run:  python 01_rag_langgraph/chat.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from agent import build_agent, run_question  # noqa: E402
from vectorstore import load_index  # noqa: E402

from common.gemini import get_chat_model, get_embeddings  # noqa: E402


def main() -> None:
    agent = build_agent(get_chat_model(), load_index(get_embeddings()))
    print("Ask about AI/ML or do math. Type 'quit' to exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit", ""}:
            break
        answer, trace = run_question(agent, question)
        for step in trace:
            print(f"  [tool] {step['tool']}({step['args']})")
        print(f"Agent: {answer}")


if __name__ == "__main__":
    main()

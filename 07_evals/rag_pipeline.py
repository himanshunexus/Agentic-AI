"""A minimal RAG system that we will evaluate (swap in your own!)."""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402

from common.gemini import ask, get_embeddings  # noqa: E402

HANDBOOK = [
    "Every full-time employee receives 24 days of paid annual leave per year. Up to 5 unused days can be carried over.",
    "Employees receive 10 paid sick days per year. A doctor's note is required after 3 consecutive days.",
    "Primary caregivers receive 16 weeks of paid parental leave. Secondary caregivers receive 6 weeks.",
    "Submit expense receipts within 30 days of the purchase. Reimbursements are paid in the next payroll cycle.",
    "Economy class is required for flights under 6 hours. Book travel through the company portal.",
    "Passwords must be at least 14 characters and unique per service. Use the company password manager.",
]


class RagSystem:
    def __init__(self):
        self.store = InMemoryVectorStore.from_texts(HANDBOOK, get_embeddings())

    def retrieve(self, question: str, k: int = 3) -> list[str]:
        return [d.page_content for d in self.store.similarity_search(question, k=k)]

    def answer(self, question: str) -> tuple[str, list[str]]:
        contexts = self.retrieve(question)
        prompt = (
            "Answer using ONLY the context. If the answer is not in the context, say you don't know.\n\n"
            "Context:\n" + "\n".join(contexts) + f"\n\nQuestion: {question}"
        )
        return ask(prompt), contexts

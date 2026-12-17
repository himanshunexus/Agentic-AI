"""Embeddings turn text into numbers; similar meaning = similar numbers.

Run:  python 00_gemini_basics/embeddings_demo.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common.gemini import cosine, embed  # noqa: E402

SENTENCES = [
    "How do I reset my password?",
    "I forgot my login credentials.",
    "What is the capital of France?",
]


def main() -> None:
    vectors = embed(SENTENCES, task_type="SEMANTIC_SIMILARITY")
    print(f"Each vector has {len(vectors[0])} numbers.\n")
    for i in range(len(SENTENCES)):
        for j in range(i + 1, len(SENTENCES)):
            print(f"{cosine(vectors[i], vectors[j]):.3f}  {SENTENCES[i]!r} vs {SENTENCES[j]!r}")


if __name__ == "__main__":
    main()

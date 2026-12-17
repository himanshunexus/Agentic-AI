"""A from-scratch LLM-as-judge, so you can see what DeepEval does inside.

Run:  python 07_evals/diy_judge.py
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from pydantic import BaseModel, Field  # noqa: E402

from common.gemini import ask_json  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


class Judgement(BaseModel):
    reasoning: str = Field(description="Brief step-by-step justification")
    faithful: bool = Field(description="Every claim in the answer is supported by the context")
    relevant: bool = Field(description="The answer addresses the question")
    correct: bool = Field(description="The answer agrees with the expected answer")


def judge(question: str, answer: str, contexts: list[str], expected: str, json_fn=ask_json) -> Judgement:
    prompt = (
        "You are a strict evaluator of a RAG system. Judge the ANSWER.\n"
        f"Question: {question}\nExpected answer: {expected}\nContext:\n" + "\n".join(contexts)
        + f"\n\nAnswer to judge: {answer}"
    )
    return json_fn(prompt, Judgement)


def summarize(results: list[Judgement]) -> dict:
    n = len(results) or 1
    return {
        "faithfulness": sum(r.faithful for r in results) / n,
        "relevancy": sum(r.relevant for r in results) / n,
        "correctness": sum(r.correct for r in results) / n,
    }


def main() -> None:
    from rag_pipeline import RagSystem

    rag = RagSystem()
    results = []
    for row in json.loads((HERE / "golden_set.json").read_text()):
        answer, contexts = rag.answer(row["question"])
        verdict = judge(row["question"], answer, contexts, row["expected"])
        results.append(verdict)
        print(f"- {row['question']}\n  answer={answer[:90]!r}\n  {verdict.model_dump(exclude={'reasoning'})}")
    print("\nSummary:", summarize(results))


if __name__ == "__main__":
    main()

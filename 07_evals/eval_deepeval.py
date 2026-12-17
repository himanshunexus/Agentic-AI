"""Evaluate the RAG system with DeepEval, using Gemini as the judge.

Run:  python 07_evals/eval_deepeval.py
"""
import json
import pathlib
import sys
from typing import Any, cast

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from deepeval import evaluate  # noqa: E402
from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import GeminiModel  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402
from rag_pipeline import RagSystem  # noqa: E402

from common.gemini import get_api_key, get_model_name  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    judge = GeminiModel(model=get_model_name(), api_key=get_api_key())
    metrics = [
        FaithfulnessMetric(threshold=0.7, model=judge),         # answer supported by the context?
        AnswerRelevancyMetric(threshold=0.7, model=judge),      # answer addresses the question?
        ContextualPrecisionMetric(threshold=0.7, model=judge),  # relevant chunks ranked first?
        ContextualRecallMetric(threshold=0.7, model=judge),     # retrieved enough to answer?
    ]
    rag = RagSystem()
    cases = []
    for row in json.loads((HERE / "golden_set.json").read_text()):
        answer, contexts = rag.answer(row["question"])
        cases.append(
            LLMTestCase(
                input=row["question"],
                actual_output=answer,
                expected_output=row["expected"],
                retrieval_context=cast(Any, contexts),
            )
        )
    evaluate(test_cases=cases, metrics=metrics)


if __name__ == "__main__":
    main()

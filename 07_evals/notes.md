# 07 · Evals — measuring whether your AI app is actually good

> **Goal:** replace "it seems fine" with **numbers**. You will score a RAG system on faithfulness, relevancy and retrieval quality using an **LLM as the judge** — first with **DeepEval**, then from scratch.

## 1. Big picture

```mermaid
flowchart LR
    G["📋 Golden set<br/>question + expected answer"] --> RUN["▶️ Run your RAG system"]
    RUN --> OUT["answer + retrieved chunks"]
    OUT --> J["⚖️ LLM judge (Gemini)<br/>scores each metric"]
    G --> J
    J --> R["📊 Scores per metric<br/>pass / fail vs threshold"]
    R -->|"fix chunking, prompts,<br/>reranker, model…"| RUN
```

```
 golden set ─► your RAG ─► (answer, contexts) ─► JUDGE LLM ─► scores ─► change something ─► re-run
```

Evals are the **feedback loop** that tells you whether chunk size, a reranker (module 03) or a new model really helped.

## 2. Concepts in plain English

| Term | Meaning |
|------|---------|
| **Eval** | An automatic test for AI behaviour (like a unit test, but scored, not exact-match). |
| **Golden set** | Hand-written questions with expected answers. Start with 20–50 real ones. |
| **LLM-as-judge** | Using an LLM to grade outputs against criteria. |
| **Test case** | One row: `input`, `actual_output`, `expected_output`, `retrieval_context`. |
| **Threshold** | Minimum score to pass (e.g. 0.7). |
| **Retriever metrics** | Did we fetch the right chunks? |
| **Generator metrics** | Did the LLM use them well? |

### The four RAG metrics we run

| Metric | Question it answers | Looks at | Fixes it points to |
|--------|---------------------|----------|---------------------|
| **Faithfulness** | Is every claim in the answer supported by the retrieved context? (anti-hallucination) | answer + context | Stricter prompt, better grounding |
| **Answer relevancy** | Does the answer actually address the question? | question + answer | Prompt, answer style |
| **Contextual precision** | Are the *relevant* chunks ranked **above** irrelevant ones? | contexts order + expected | **Reranking**, better retrieval |
| **Contextual recall** | Did retrieval fetch *everything needed* for the expected answer? | contexts + expected | Bigger K, chunking, hybrid search |

**Reading the scores:** low *recall* → retriever misses facts. Low *precision* → good chunks buried. Low *faithfulness* → generator is inventing. Low *relevancy* → generator is off-topic.

## 3. Code breakdown

### `golden_set.json`
Four rows, including a **trap**: *"What is the capital of Mars?"* — the correct behaviour is to say it doesn't know. Always include questions your system should **refuse or not know**.

### `rag_pipeline.py`
A tiny RAG system (`RagSystem.answer(question) -> (answer, contexts)`) over a six-line handbook. Returning the **contexts** matters: retrieval metrics need to see what was retrieved. Replace this class with your own system to evaluate it.

### `eval_deepeval.py` — with the DeepEval framework

```python
judge = GeminiModel(model=get_model_name(), api_key=get_api_key())
metrics = [FaithfulnessMetric(threshold=0.7, model=judge), AnswerRelevancyMetric(...), ContextualPrecisionMetric(...), ContextualRecallMetric(...)]
```
DeepEval defaults to OpenAI as the judge; passing `model=judge` swaps in **Gemini**.

```python
LLMTestCase(
    input=row["question"],
    actual_output=answer,
    expected_output=row["expected"],
    retrieval_context=contexts,
)
evaluate(test_cases=cases, metrics=metrics)
```
* `retrieval_context` = chunks the retriever returned (used by faithfulness and the contextual metrics).
* `expected_output` is required by the contextual precision/recall metrics.
* `evaluate` runs every metric on every case and prints a table with scores, pass/fail and the judge's **reason** — read the reasons, they tell you what to fix.

DeepEval also integrates with `pytest` (`deepeval test run test_file.py`) so evals can run in CI.

### `diy_judge.py` — what is inside the box

```python
class Judgement(BaseModel):
    reasoning: str    # reasoning FIRST improves judge accuracy
    faithful: bool
    relevant: bool
    correct: bool
```
One judge call per row returns structured booleans; `summarize` averages them into rates. This is the whole idea behind DeepEval, minus the polish: **prompt + schema + average**.

## 4. Run it

```bash
python 07_evals/eval_deepeval.py       # framework version
python 07_evals/diy_judge.py           # from-scratch version
pytest tests/test_evals.py             # offline checks of the scoring logic
```

## 5. Trusting your judge (important!)

LLM judges are useful but imperfect:

* **Self-preference bias** — a model may favour its own style. Use a different/stronger model as judge than the one generating answers when possible.
* **Position & verbosity bias** — longer answers can score higher. Judge against criteria, not length.
* **Non-determinism** — scores wobble. Use many cases and compare *averages* before/after a change.
* **Validate the judge** — hand-grade ~20 cases and check the judge agrees.
* **Cost** — each metric is one or more LLM calls per case; start small.

## 6. Good eval habits

1. Build the golden set from **real user questions**, including hard and adversarial ones.
2. Change **one thing at a time** (chunk size, reranker, prompt) and re-run.
3. Keep results in git or a dashboard to see trends.
4. Evaluate **retrieval and generation separately** to know where to fix.
5. Run evals in CI so regressions fail the build.
6. Beyond RAG: evaluate agents (right tool? right arguments?), safety (module 05), and cost/latency (module 06).

## 7. Common mistakes

| Symptom | Fix |
|---------|-----|
| All scores 1.0 | Golden set too easy, or judge too lenient. Add hard cases. |
| Contextual metrics error about missing fields | Provide `expected_output` and `retrieval_context`. |
| DeepEval tries to use OpenAI | Pass `model=judge` to every metric. |
| Scores differ every run | Normal; use more cases, compare averages. |
| Judge model = generator model, scores inflated | Use a different or stronger judge. |
| Only testing happy paths | Include unanswerable and malicious questions. |

## 8. Interview questions

**Q1. How do you evaluate a RAG system?**
Separately score retrieval (contextual precision/recall, recall@K, MRR) and generation (faithfulness, answer relevancy, correctness) on a golden set, then iterate one change at a time.

**Q2. What is faithfulness (groundedness)?**
The proportion of claims in the answer that are supported by the retrieved context — the main hallucination metric for RAG.

**Q3. Low contextual recall vs low contextual precision?**
Recall low: retriever missed needed information (raise K, improve chunking/hybrid search). Precision low: relevant chunks are ranked too low (add a reranker).

**Q4. What is LLM-as-judge and what are its pitfalls?**
An LLM scores outputs against criteria. Pitfalls: self-preference, verbosity/position bias, variance, and cost — mitigate with a stronger/different judge, clear rubrics, human spot-checks.

**Q5. Why include "unanswerable" questions in the golden set?**
To check the system refuses/admits ignorance instead of hallucinating.

**Q6. How do you use evals in CI/CD?**
Run the golden set on every change and fail the pipeline if metrics drop below thresholds.

**Q7. Offline vs online evaluation?**
Offline: fixed dataset before release. Online: monitoring real traffic (feedback, sampled judge scores, A/B tests).

## 9. Further reading
* DeepEval docs: <https://deepeval.com/docs/getting-started>
* RAGAS (another RAG eval library): <https://docs.ragas.io>

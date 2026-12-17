import json

from diy_judge import HERE, Judgement, judge, summarize


def test_golden_set_shape():
    rows = json.loads((HERE / "golden_set.json").read_text())
    assert len(rows) >= 4 and all({"question", "expected"} <= r.keys() for r in rows)


def test_judge_and_summary():
    fake = lambda prompt, schema: Judgement(reasoning="r", faithful=True, relevant=True, correct=False)  # noqa: E731
    j = judge("q", "a", ["ctx"], "e", json_fn=fake)
    s = summarize([j, Judgement(reasoning="", faithful=False, relevant=True, correct=True)])
    assert s == {"faithfulness": 0.5, "relevancy": 1.0, "correctness": 0.5}

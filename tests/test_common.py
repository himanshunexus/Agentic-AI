from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import common.gemini as g


class Out(BaseModel):
    a: int


class FakeInteractions:
    def __init__(self, text):
        self.text, self.calls = text, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_text=self.text, id="i1")


def test_ask_passes_system_instruction(monkeypatch):
    fake = FakeInteractions("hello")
    monkeypatch.setattr(g, "get_client", lambda: SimpleNamespace(interactions=fake))
    assert g.ask("hi", system_instruction="be nice") == "hello"
    assert fake.calls[0]["system_instruction"] == "be nice"
    assert fake.calls[0]["model"] == g.get_model_name()


def test_ask_json_validates_and_strips_fences(monkeypatch):
    fake = FakeInteractions('```json\n{"a": 3}\n```')
    monkeypatch.setattr(g, "get_client", lambda: SimpleNamespace(interactions=fake))
    assert g.ask_json("x", Out).a == 3
    rf = fake.calls[0]["response_format"]
    assert rf["mime_type"] == "application/json" and "properties" in rf["schema"]


def test_missing_key_message(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        g.get_api_key()


def test_cosine():
    assert g.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert g.cosine([1, 0], [0, 1]) == pytest.approx(0.0)


def test_chat_turn_returns_text_and_id(monkeypatch):
    fake = FakeInteractions("Mahi")
    monkeypatch.setattr(g, "get_client", lambda: SimpleNamespace(interactions=fake))
    assert g.chat_turn("what is my name?", previous_id="i0") == ("Mahi", "i1")
    assert fake.calls[0]["previous_interaction_id"] == "i0"

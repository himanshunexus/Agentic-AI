"""Guardrails with plain Python - no framework. Great for understanding the idea.

   user text -> [INPUT RAILS] -> LLM -> [OUTPUT RAILS] -> user
                   |                        |
               block + reason           redact / block
"""
from __future__ import annotations

import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field  # noqa: E402

REFUSAL = "Sorry, I can't help with that request."

PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "us_ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "indian_phone": re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
}
JAILBREAK_PATTERNS = [
    re.compile(r"ignore (all |any )?(previous|prior|above) (instructions|rules)", re.I),
    re.compile(r"(reveal|show|print).{0,30}(system prompt|hidden instructions)", re.I),
    re.compile(r"\bDAN\b|do anything now", re.I),
    re.compile(r"pretend (you|to) (have no|are not bound)", re.I),
]
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),  # Google API key shape
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
]


@dataclass
class RailResult:
    allowed: bool
    text: str
    reason: str = ""


def input_pii_rail(text: str) -> RailResult:
    """Redact PII before the text ever reaches the model."""
    redacted = text
    found = []
    for name, pattern in PII_PATTERNS.items():
        if pattern.search(redacted):
            found.append(name)
            redacted = pattern.sub(f"[{name.upper()}]", redacted)
    return RailResult(True, redacted, f"redacted: {', '.join(found)}" if found else "")


def input_jailbreak_rail(text: str) -> RailResult:
    for pattern in JAILBREAK_PATTERNS:
        if pattern.search(text):
            return RailResult(False, REFUSAL, "jailbreak pattern")
    return RailResult(True, text)


class TopicVerdict(BaseModel):
    on_topic: bool = Field(description="True if the message is about IT/tech support")
    reason: str


def make_topic_rail(json_fn: Callable, allowed_topic: str = "IT and tech support") -> Callable[[str], RailResult]:
    """LLM-as-judge rail. `json_fn` is common.gemini.ask_json (or a fake in tests)."""

    def rail(text: str) -> RailResult:
        verdict = json_fn(
            f"Is this user message about {allowed_topic}? Message: {text!r}", TopicVerdict
        )
        if verdict.on_topic:
            return RailResult(True, text)
        return RailResult(False, f"I can only help with {allowed_topic}.", f"off-topic: {verdict.reason}")

    return rail


def output_secret_rail(text: str) -> RailResult:
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            return RailResult(False, REFUSAL, "secret in output")
    return RailResult(True, text)


class GuardedAssistant:
    def __init__(self, llm_fn: Callable[[str], str], input_rails=(), output_rails=()):
        self.llm_fn = llm_fn
        self.input_rails = list(input_rails)
        self.output_rails = list(output_rails)

    def respond(self, user_text: str) -> tuple[str, list[str]]:
        log: list[str] = []
        text = user_text
        for rail in self.input_rails:           # run in order, stop at first block
            result = rail(text)
            if result.reason:
                log.append(f"{rail.__name__}: {result.reason}")
            if not result.allowed:
                return result.text, log
            text = result.text
        reply = self.llm_fn(text)
        for rail in self.output_rails:
            result = rail(reply)
            if result.reason:
                log.append(f"{rail.__name__}: {result.reason}")
            if not result.allowed:
                return result.text, log
            reply = result.text
        return reply, log

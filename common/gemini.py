"""Shared Gemini helpers used by every module in this course.

Uses the *Interactions API* (client.interactions.create), which Google now
recommends for all new projects. The older generateContent API still works but
is labelled "legacy".

Environment variables (put them in .env):
    GEMINI_API_KEY      required
    GEMINI_MODEL        optional, default gemini-3.8-flash
    GEMINI_EMBED_MODEL  optional, default gemini-embedding-001
"""

from __future__ import annotations

import math
import os
import re
from functools import lru_cache
from typing import Any, TypeVar, cast

from dotenv import load_dotenv
from pydantic import BaseModel, SecretStr

load_dotenv()

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"

T = TypeVar("T", bound=BaseModel)


def get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
            "(get one at https://aistudio.google.com/apikey)."
        )
    return key


def get_model_name() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def get_embed_model_name() -> str:
    return os.getenv("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL)


@lru_cache(maxsize=1)
def get_client():
    """One shared google-genai client."""
    from google import genai

    return genai.Client(api_key=get_api_key())


def create_interaction(**kwargs: Any) -> Any:
    """Non-streaming call to the Interactions API.

    The SDK declares its return type as "Interaction OR Stream" (because you *could* ask for
    streaming), which makes editors like VS Code warn on `.output_text` / `.id`. We never stream,
    so this wrapper returns `Any` to keep the editor quiet. Behaviour is unchanged.
    """
    return get_client().interactions.create(**kwargs)


def ask(prompt: str, system_instruction: str | None = None, model: str | None = None) -> str:
    """Single-shot text generation. Returns the model's text."""
    kwargs: dict[str, Any] = {"model": model or get_model_name(), "input": prompt}
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    return str(create_interaction(**kwargs).output_text or "")


def chat_turn(prompt: str, previous_id: str | None = None, system_instruction: str | None = None) -> tuple[str, str]:
    """One turn of a multi-turn chat. Returns (reply_text, interaction_id).

    Pass the returned id as `previous_id` next time; the server remembers the conversation.
    """
    kwargs: dict[str, Any] = {"model": get_model_name(), "input": prompt}
    if previous_id:
        kwargs["previous_interaction_id"] = previous_id
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    interaction = create_interaction(**kwargs)
    return str(interaction.output_text or ""), str(interaction.id)


def ask_json(
    prompt: str,
    schema: type[T],
    system_instruction: str | None = None,
    model: str | None = None,
) -> T:
    """Generation that must match a Pydantic schema (structured output)."""
    kwargs: dict[str, Any] = {
        "model": model or get_model_name(),
        "input": prompt,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema.model_json_schema(),
        },
    }
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    interaction = create_interaction(**kwargs)
    return schema.model_validate_json(_strip_fences(str(interaction.output_text or "")))


def _strip_fences(text: str) -> str:
    """Safety net: remove ```json fences if a model ever adds them."""
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    return match.group(1) if match else text


def embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT", dims: int | None = None):
    """Embed a list of strings. Returns a list of float vectors."""
    from google.genai import types

    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=dims)
    result = get_client().models.embed_content(
        model=get_embed_model_name(), contents=cast(Any, texts), config=config
    )
    return [list(e.values or []) for e in (result.embeddings or [])]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---- LangChain flavoured helpers (used by the LangGraph modules) ----------------


def get_chat_model(model: str | None = None):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=model or get_model_name(), api_key=SecretStr(get_api_key()))


def get_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=get_embed_model_name(), api_key=SecretStr(get_api_key()))

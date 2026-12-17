# 00 · Gemini Basics

> **Goal:** make your first Gemini calls the *modern* way, get typed JSON back, and understand embeddings.
> Everything later in the course is built on these three ideas.

## 1. Big picture

```mermaid
flowchart LR
    You["Your Python code"] -->|"client.interactions.create(model, input)"| API["Gemini API"]
    API -->|"Interaction object"| You
    You -->|"previous_interaction_id"| API
    API -.->|"remembers the chat for you"| Store[("Server-side<br/>conversation state")]
```

```
 your code ──► Gemini API ──► Interaction { id, output_text, ... }
      ▲                              │
      └──── previous_interaction_id ◄┘   (server remembers the conversation)
```

## 2. Concepts in plain English

| Term | Meaning |
|------|---------|
| **LLM** | A model that predicts the next piece of text. Gemini is one. |
| **Prompt / input** | The text you send. |
| **System instruction** | Standing rules ("answer like a teacher"). Stronger than a normal message. |
| **Interactions API** | Google's current API for talking to Gemini (and agents). One call = one *interaction*. |
| **`generateContent`** | The older API. Still works, but Google now calls it **legacy**. Prefer Interactions in new code. |
| **Structured output** | Forcing the model to reply as JSON that matches a schema, so your code can rely on it. |
| **Embedding** | A list of numbers representing the *meaning* of text. Similar meaning → close numbers. |
| **Cosine similarity** | A score from -1 to 1 for how closely two vectors point the same way. |
| **Task type** | A hint telling the embedding model *why* you embed (`RETRIEVAL_DOCUMENT`, `RETRIEVAL_QUERY`, `SEMANTIC_SIMILARITY`…). |

## 3. Setup

1. Create a key at <https://aistudio.google.com/apikey>.
2. `cp .env.example .env` and set `GEMINI_API_KEY=...`.
3. `pip install -r requirements.txt`

## 4. Code breakdown

### `common/gemini.py` — the helper every module reuses

```python
def ask(prompt, system_instruction=None, model=None) -> str:
    kwargs = {"model": model or get_model_name(), "input": prompt}
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    interaction = get_client().interactions.create(**kwargs)
    return interaction.output_text
```

* `get_client()` creates **one** `genai.Client` and caches it (`lru_cache`) so we don't rebuild it on every call.
* `input` is your prompt. `system_instruction` is optional standing rules.
* `interaction.output_text` is a convenience property that joins the model's text parts into one string.

```python
def ask_json(prompt, schema, ...):
    "response_format": {"type": "text", "mime_type": "application/json", "schema": schema.model_json_schema()}
    ...
    return schema.model_validate_json(_strip_fences(interaction.output_text))
```

* `schema` is a **Pydantic** class. `model_json_schema()` turns it into the JSON Schema Gemini understands.
* Gemini is told to return JSON only; `model_validate_json` parses it into a real Python object and raises a clear error if a field is wrong.
* `_strip_fences` is a safety net that removes accidental ```` ```json ```` fences.

```python
def embed(texts, task_type="RETRIEVAL_DOCUMENT", dims=None):
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=dims)
    result = get_client().models.embed_content(model=get_embed_model_name(), contents=texts, config=config)
    return [e.values for e in result.embeddings]
```

* `embed_content` takes a **list** of texts and returns one vector per text — batching is cheaper and faster than one call each.
* `dims` lets you shrink the vector (e.g. 768 instead of the default 3072). Smaller = less storage, slightly less precise.

### `hello_interactions.py`

1. **One-shot** – `ask("Explain RAG…")`.
2. **System instruction** – changes tone/format without changing your question.
3. **Multi-turn** – the first call returns `turn1.id`; passing it as `previous_interaction_id` makes Gemini continue *that* conversation, so you don't resend the history.

### `structured_output.py`

`Ticket` is a Pydantic model with `Field(description=...)`. Those descriptions are sent to the model, so **good descriptions = better results**. You get back `ticket.urgency` as an `int`, not text.

### `embeddings_demo.py`

Embeds three sentences and prints cosine similarity. "Reset my password" and "forgot my login credentials" score high (similar meaning, almost no shared words); "capital of France" scores low. This is the entire trick behind semantic search.

## 5. Run it

```bash
python 00_gemini_basics/hello_interactions.py
python 00_gemini_basics/structured_output.py
python 00_gemini_basics/embeddings_demo.py
```

## 6. Common mistakes

| Symptom | Fix |
|---------|-----|
| `GEMINI_API_KEY is not set` | Create `.env` in the **project root**, not inside a module folder. |
| `404 model not found` | Model names change. Set `GEMINI_MODEL` (try `gemini-3.6-flash`). |
| `429 RESOURCE_EXHAUSTED` | Free-tier rate limit. Wait, or see **06 Gateways** for retries/fallbacks. |
| Setting `temperature` / `top_p` | Google lists sampling parameters as deprecated for newer models; this course leaves defaults. Check the docs before adding them. |
| Mixing vectors from two embedding models | Vectors are only comparable if made by the **same** model and dimension. |
| Both `GEMINI_API_KEY` and `GOOGLE_API_KEY` set | Google libraries may prefer `GOOGLE_API_KEY`. Keep only one. |

## 7. Interview questions

**Q1. What is an embedding and why does semantic search need it?**
A numeric vector capturing meaning. Searching by vector distance finds texts with similar meaning even with no shared keywords, which keyword search can't do.

**Q2. Why use structured output instead of asking for JSON in the prompt?**
It is enforced by the API against a schema, so output is parseable and typed. Prompt-only JSON can include extra text or wrong fields and breaks parsers.

**Q3. What is a system instruction?**
Persistent high-priority guidance (role, tone, rules) applied to the whole interaction, separate from the user's message.

**Q4. Why embed documents and queries with different task types?**
The model optimises each side for retrieval: documents as `RETRIEVAL_DOCUMENT`, questions as `RETRIEVAL_QUERY`. It improves match quality.

**Q5. What does `previous_interaction_id` do?**
It continues a server-stored conversation so the client does not resend the whole history each turn.

**Q6. Cosine similarity vs Euclidean distance?**
Cosine compares direction (ignores length) and is standard for text embeddings; Euclidean compares absolute distance.

## 8. Further reading

* Gemini API docs: <https://ai.google.dev/gemini-api/docs>
* Interactions API overview and migration guide: search "Interactions API" in the docs above.

# 04 · Long-term Memory with mem0

> **Goal:** give an assistant a memory that survives restarts, is **separate per user**, and is searched by *meaning* — so it can say "since you're vegetarian…" weeks later.

## 1. Big picture

```mermaid
flowchart TB
    U["👤 User message"] --> S["🔍 1. Search memories<br/>filters = {user_id}"]
    S --> P["📝 2. Prompt = memories + message"]
    P --> L["🤖 3. Gemini replies"]
    L --> A["💾 4. memory.add(conversation)"]
    A --> X["🧠 mem0 LLM extracts<br/>durable facts only"]
    X --> V[("🗄️ Qdrant (local files)<br/>one vector per fact")]
    V -.->|"next time"| S
```

```
 message ─► search memory ─► prompt(+facts) ─► Gemini ─► reply
                 ▲                                        │
                 │                                        ▼
            [ Qdrant ] ◄── store facts ◄── LLM extracts "likes X / lives in Y"
```

## 2. Concepts in plain English

| Term | Meaning |
|------|---------|
| **Short-term memory** | The current conversation history. Disappears when the chat ends or the context window is full. |
| **Long-term memory** | Facts stored outside the model and recalled later. This module. |
| **Semantic memory** | Facts: "Alice is vegetarian". |
| **Episodic memory** | Events: "Last Tuesday Alice asked about interviews". |
| **Procedural memory** | How to do things / preferences about *behaviour*: "answer in bullet points". |
| **mem0** | Library that extracts facts from conversations, de-duplicates/updates them, and stores them in a vector DB. |
| **`user_id`** | The memory owner. mem0 keeps each user's facts isolated. |
| **Memory extraction** | An LLM reads the chat and decides *what is worth remembering* (not the raw transcript). |
| **Qdrant** | The vector database. `path=` runs it as plain local files — no server or Docker. |
| **Embedding dims** | Vector length. Your embedder's output size must **equal** Qdrant's configured size (we use 768 for both). |

> **Why not just paste the whole chat history into every prompt?** It's expensive, hits the context limit, and mixes irrelevant details. Memory stores *distilled* facts and retrieves only the relevant few.

## 3. Code breakdown

### `memory_agent.py`

**Before importing mem0:**

```python
os.environ.setdefault("MEM0_DIR", str(DATA_DIR / "mem0_home"))
from mem0 import Memory
```
mem0 reads `MEM0_DIR` (where it keeps its history DB and settings) **at import time**, so the variable has to be set first. Without it, data goes to a hidden folder in your home directory.

**The configuration:**

```python
"llm":      {"provider": "gemini", "config": {"model": ..., "api_key": ...}},
"embedder": {"provider": "gemini", "config": {"model": ..., "embedding_dims": 768}},
"vector_store": {"provider": "qdrant", "config": {
    "collection_name": "assistant_memories",
    "path": ".data/qdrant",
    "embedding_model_dims": 768, "on_disk": True}},
```
Three roles: the **LLM** extracts facts, the **embedder** turns facts into vectors, **Qdrant** stores them. The two `768`s *must match* or inserts fail.

**The chat loop (`chat`)**

```python
memories = self.recall(user_id, message)                      # 1. search
reply = ask(message, system_instruction=SYSTEM.format(...))   # 2. answer with memories in the system prompt
self.memory.add([{"role": "user", ...}, {"role": "assistant", ...}], user_id=user_id)  # 3. learn
```

**⚠️ mem0 2.x API change (the video used the old style):**

```python
# OLD (breaks on mem0 2.x)             # NEW
memory.search(q, user_id=u, limit=5)   memory.search(q, filters={"user_id": u}, top_k=5)
memory.get_all(user_id=u)              memory.get_all(filters={"user_id": u})
memory.add(msgs, user_id=u)            memory.add(msgs, user_id=u)      # unchanged
```
Search/list use a `filters` dict (which also supports other keys such as `agent_id`), and `limit` was renamed `top_k`. Results come back as `{"results": [{"id", "memory", ...}]}`.

### `cli.py`
Interactive chat. `/memories` prints everything stored for the user, so you can *watch* what the system chose to remember.

### `demo.py`
A scripted tour: teach facts → inspect → recall with a differently-worded question → **isolation** (Bob never sees Alice's facts) → update → delete. Memory CRUD = Create (`add`), Read (`search`/`get_all`), Update (`update`), Delete (`delete`).

## 4. Run it

```bash
python 04_memory_mem0/demo.py
python 04_memory_mem0/cli.py --user mahi
```
Try: tell it *"I'm preparing for backend interviews and I prefer Python"*, quit, restart with the same `--user`, then ask *"Plan my week."*

Data is saved in `04_memory_mem0/.data/` (git-ignored). Delete that folder to reset.

## 5. Production considerations

* **Privacy**: memories are personal data. Let users view and delete them; never store secrets/passwords.
* **Stale facts**: people change — mem0 updates/merges facts, but test it. Use timestamps.
* **Cost**: every `add` makes an LLM call (extraction) + embeddings. Batch or add only after meaningful turns.
* **Scope**: keep `user_id` mandatory in every query so users can never see each other's data.
* **Hosted option**: the managed mem0 platform exists (`MemoryClient`); this module uses the self-hosted library.

## 6. Common mistakes

| Symptom | Fix |
|---------|-----|
| `TypeError ... user_id` on `search`/`get_all` | Use `filters={"user_id": ...}` (mem0 2.x). |
| Vector size / dimension mismatch error | `embedding_dims` and `embedding_model_dims` must be equal; if you change it, delete `.data/qdrant`. |
| Memories land in `~/.mem0` | Set `MEM0_DIR` **before** `import mem0`. |
| "Storage already accessed by another instance" | Local Qdrant allows one process at a time. Close other runs or use a Qdrant server. |
| Nothing is remembered | Small talk has no durable facts; mem0 stores only what it extracts. |

## 7. Interview questions

**Q1. Why can't the context window replace long-term memory?**
It's finite, costly, and temporary. Memory persists across sessions and retrieves only what's relevant.

**Q2. Types of agent memory?**
Short-term (conversation), long-term semantic (facts), episodic (events), procedural (how-to/preferences).

**Q3. How does mem0 decide what to store?**
An LLM extracts salient facts from each exchange, compares them with existing memories, and adds, updates or skips them.

**Q4. How do you keep users' memories isolated?**
Scope every write/read by `user_id` (and optionally agent/session ids) using filters; enforce it server-side.

**Q5. What are risks of agent memory?**
Privacy/PII storage, outdated or wrong facts, prompt injection persisted as "memory", and cost. Mitigate with user controls, expiry, validation and guardrails (module 05).

**Q6. Why must embedding dimensions match the vector DB?**
The collection is created with a fixed vector size; inserting a different length fails.

## 8. Further reading
* mem0 docs: <https://docs.mem0.ai>
* Qdrant docs: <https://qdrant.tech/documentation/>

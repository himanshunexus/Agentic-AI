# 02 · Vectorless RAG (reasoning-based retrieval)

> **Goal:** answer questions from a long, structured document **without embeddings or a vector database**.
> Instead of "find similar text", the LLM *reads the table of contents and decides where to look* — like a person would.

## 1. Big picture

```mermaid
flowchart LR
    DOC["📄 Document<br/>(Markdown / PDF)"] --> TREE["🌳 Tree index<br/>sections + titles + previews"]
    Q["❓ Question"] --> SEARCH
    TREE --> SEARCH["🧠 LLM tree search<br/>'which sections?'"]
    SEARCH -->|"node_ids"| FETCH["📑 Fetch full text<br/>of those sections"]
    FETCH --> ANS["🤖 LLM answers<br/>+ cites sections"]
```

```
 Table of contents (tree)                 Question: "How many sick days?"
 [0001] Acme Employee Handbook                   │
   ├─ [0002] 1. Working Hours                    ▼
   ├─ [0005] 2. Leave Policy          LLM reads titles ──► picks [0007] 2.2 Sick Leave
   │    ├─ [0006] 2.1 Annual Leave                                    │
   │    ├─ [0007] 2.2 Sick Leave  ◄───────────────────────────────────┘
   │    └─ [0008] 2.3 Parental Leave   full text of 0007 ──► answer + citation
   ├─ [0009] 3. Expenses
   └─ [0012] 4. Security
```

### Vector RAG vs Vectorless RAG

| | Vector RAG (module 01) | Vectorless RAG (this module) |
|---|---|---|
| Retrieval signal | Similarity of embeddings | LLM **reasoning** over structure |
| Needs embeddings + vector DB | Yes | **No** |
| Chunking | Fixed-size pieces, may cut ideas in half | Natural sections (chapters, headings) |
| Explainability | "score 0.82" | "I chose *Sick Leave* because the question mentions sick days" |
| Best for | Many short, unstructured docs; huge corpora | Long structured docs: manuals, contracts, reports, filings |
| Cost / latency | Cheap, fast query | More LLM tokens per query |

## 2. Concepts in plain English

| Term | Meaning |
|------|---------|
| **Tree index** | A nested outline of the document: each node = one section with an id, title, level and text. |
| **Node** | One section. `node_id` is its address. |
| **Tree search** | Showing the LLM the outline and asking which node ids probably contain the answer. |
| **Similarity ≠ relevance** | Vector search finds text that *looks like* the question. The true answer may use different words, or sit in a different section. Reasoning can follow structure ("see Appendix G"). |
| **PageIndex** | The open-source/cloud project used in the video that builds such trees (including from PDFs, with LLM-written summaries). We build a small local version to learn the idea. |

## 3. Code breakdown

### `tree_index.py`

```python
@dataclass
class Node:
    node_id: str
    title: str
    level: int
    text: str = ""
    page: int | None = None
    children: list["Node"] = field(default_factory=list)
```
A `dataclass` is a class that just holds data. `children` makes it a **tree**.

```python
match = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
level = len(match.group(1))          # '##' -> level 2
while stack and stack[-1].level >= level:
    stack.pop()                       # climb back up to the right parent
(stack[-1].children if stack else roots).append(node)
stack.append(node)
```
We walk the file line by line. A `#` heading starts a new node. The **stack** remembers the current chain of parents: a `###` goes under the latest `##`; when a `##` appears we pop back up. Non-heading lines are buffered and become the node's `text`.

* `build_tree_from_pdf` — fallback: one node per **page** (title = first line). Real PageIndex detects true chapters.
* `compress(tree)` — what the LLM *sees*: ids, titles and a 150-char preview, **not** full text. This keeps the prompt small even for huge documents.
* `find_nodes(tree, ids)` — flatten the tree and pick the nodes the LLM chose.

### `vectorless_rag.py`

```python
class TreeSearchResult(BaseModel):
    thinking: str      # short reasoning (useful for debugging!)
    node_ids: list[str]
```
Structured output (module 00) guarantees we get a list of ids, not prose.

The pipeline is three clear steps:

```python
result = tree_search(query, tree)               # 1. LLM reasons over the outline
nodes  = find_nodes(tree, result.node_ids)      # 2. we fetch the real text
answer = generate_answer(query, nodes)          # 3. LLM answers ONLY from that text, with citations
```

`generate_answer` returns *"No relevant section was found"* if the LLM picked nothing — never guess.

Both LLM functions are passed in as parameters (`json_fn=ask_json`, `text_fn=ask`). That is **dependency injection**: it lets the tests run the whole pipeline with fake functions and no API.

## 4. Run it

```bash
python 02_vectorless_rag/vectorless_rag.py
python 02_vectorless_rag/vectorless_rag.py --question "What is the overtime policy?"
python 02_vectorless_rag/vectorless_rag.py --doc path/to/report.pdf --question "..."
```

Expected: it prints the tree, the LLM's reasoning, the chosen section (e.g. `2.2 Sick Leave`) and a cited answer.

## 5. Limits and when to use which

* Needs **structure**. A pile of unrelated notes has no useful table of contents → use vector RAG.
* The outline must fit in the LLM prompt. For thousands of pages, search the tree **level by level** (top chapters first, then their children).
* More LLM tokens per query than vector search.
* Real PDFs: use a proper structure extractor (PageIndex, or Docling/Unstructured) instead of "one node per page".
* Production tip: let the LLM write a **summary per node** once at indexing time instead of the 150-char preview.

## 6. Common mistakes

| Symptom | Fix |
|---------|-----|
| LLM picks no nodes | Titles too vague → add summaries; or the answer isn't in the document. |
| Hallucinated node ids | We ignore unknown ids in `find_nodes`; also ask for fewer nodes. |
| Prompt too long | Compress more, or search hierarchically. |
| Answer cites wrong section | Keep "answer ONLY from context" and require citations. |

## 7. Interview questions

**Q1. What is vectorless RAG and why use it?**
Retrieval without embeddings: an LLM navigates a document's structure to choose sections. It avoids chunking artifacts and gives traceable, explainable retrieval for long structured documents.

**Q2. Why can similarity search fail on professional documents?**
Relevance depends on reasoning and cross-references, not wording. The best answer may be phrased differently or live in a section that only a human would know to open.

**Q3. What are the downsides?**
More LLM calls/tokens, higher latency, needs a good structure, and prompt-size limits for huge trees.

**Q4. How would you scale it to a 1000-page book?**
Hierarchical search: show top-level chapters, pick some, then show only their children, and repeat.

**Q5. Vector RAG vs vectorless RAG — how do you choose?**
Many unstructured short docs and strict latency/cost → vector. Long structured documents needing precision and explainability → vectorless. Often combine them.

**Q6. How do you prevent the LLM from inventing sections?**
Structured output restricted to ids from the tree, validate ids, and fall back to "not found".

## 8. Further reading
* PageIndex (open source reasoning-based RAG): search "VectifyAI PageIndex" on GitHub.

# 01 · RAG with a LangGraph Agent

> **Goal:** build an assistant that answers from *your* documents, can also do math, and decides by itself which tool to use.

## 1. Big picture

### The two phases of RAG

```mermaid
flowchart TB
    subgraph OFFLINE["1 · Ingest (run once)"]
        D["📄 Documents"] --> S["✂️ Split into chunks"]
        S --> E["🔢 Embed each chunk<br/>(gemini-embedding-001)"]
        E --> V[("🗄️ Vector store<br/>index/store.json")]
    end
    subgraph ONLINE["2 · Answer (every question)"]
        Q["❓ Question"] --> QE["🔢 Embed question"]
        QE --> N["🔍 Nearest chunks"]
        V --> N
        N --> P["📝 Prompt = question + chunks"]
        P --> L["🤖 Gemini"]
        L --> A["✅ Grounded answer"]
    end
```

```
 INGEST   docs ─► split ─► embed ─► [ vector store ]
                                         │
 ANSWER   question ─► embed ─► nearest chunks ─► prompt ─► Gemini ─► answer
```

### The agent loop (LangGraph)

```mermaid
flowchart LR
    START((START)) --> LLM["llm_call<br/>Gemini decides"]
    LLM -->|"wants a tool"| TOOLS["tools<br/>search_docs · add · multiply · divide"]
    TOOLS -->|"tool result"| LLM
    LLM -->|"final answer"| END((END))
```

```
 START ─► [ llm_call ] ──tool call?──► [ tools ] ─┐
               ▲   │                              │
               │   └── no ──► END (answer)        │
               └──────────── results ◄────────────┘
```

## 2. Concepts in plain English

| Term | Meaning |
|------|---------|
| **RAG** | *Retrieval-Augmented Generation*: look up relevant text first, then let the LLM answer using it. Reduces hallucinations and lets the model use private/fresh data. |
| **Chunk** | A small piece of a document (here ~500 characters). Models search chunks, not whole files. |
| **Overlap** | Neighbouring chunks share a few characters (50) so a sentence cut at the boundary isn't lost. |
| **Vector store** | A database of embeddings that finds the closest ones to a query. |
| **Agent** | An LLM that can *choose* actions (tools) and look at the results before answering. |
| **Tool** | A normal Python function the LLM may ask us to run. Its **docstring is the manual** the LLM reads. |
| **LangGraph** | Library to build agents as a graph: *nodes* (functions), *edges* (what runs next), shared *state*. |
| **State** | Data passed between nodes. `MessagesState` = a list of chat messages that nodes append to. |
| **Reducer** | The rule for merging a node's output into state. For messages it **appends** (`add_messages`). |
| **ToolNode** | Built-in node that runs the tool calls found in the last AI message. |
| **`tools_condition`** | Built-in router: "last message has tool calls → go to `tools`, else → `END`". |

## 3. Code breakdown

### `vectorstore.py` — the knowledge base

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
for piece in splitter.split_text(text):
    chunks.append(Document(page_content=piece, metadata={"source": path.name}))
```
* *Recursive* means it tries to split at paragraphs first, then sentences, then words — keeping meaning together.
* `metadata` travels with the chunk, so you can cite `source` later.

```python
store = InMemoryVectorStore.from_documents(chunks, embeddings)
store.dump("index/store.json")          # save
InMemoryVectorStore.load(path, embeddings)   # load
```
* `from_documents` embeds every chunk (this is the step that costs API calls — so we save the result).
* `InMemoryVectorStore` lives in `langchain-core`, needs no extra install, and is perfect for learning and small data. For big data use Qdrant / Chroma / pgvector.

> **Why not FAISS from `langchain-community`?** That package is being sunset. The standalone integrations (`langchain-qdrant`, `langchain-chroma`) are the supported route for production.

### `ingest.py`
Loads chunks → builds the index → saves it. Run it again whenever `sample_docs/` changes.

### `agent.py` — the heart

**Tools**

```python
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b
```
`@tool` turns the function into something Gemini can call. The **docstring and type hints become the tool description** — vague docstrings produce wrong tool choices.

```python
def make_search_tool(vectorstore):
    @tool
    def search_docs(query: str) -> str:
        """Search the knowledge base about AI/ML concepts. Input: a short search query."""
        docs = vectorstore.similarity_search(query, k=3)
        return "\n\n---\n\n".join(d.page_content for d in docs) or "No results."
    return search_docs
```
A *closure*: the inner tool remembers `vectorstore`. `k=3` returns the 3 nearest chunks.

**The graph**

```python
model = llm.bind_tools(tools)          # tell Gemini which tools exist

def llm_call(state: MessagesState) -> dict:
    reply = model.invoke([SystemMessage(content=SYSTEM_PROMPT)] + state["messages"])
    return {"messages": [reply]}       # reducer APPENDS this to the history

builder = StateGraph(MessagesState)
builder.add_node("llm_call", llm_call)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "llm_call")
builder.add_conditional_edges("llm_call", tools_condition, {"tools": "tools", END: END})
builder.add_edge("tools", "llm_call")  # the loop
agent = builder.compile()
```

Step by step for *"What is 6 × 7?"*:
1. `llm_call` → Gemini replies with a **tool call** `multiply(6, 7)`.
2. `tools_condition` sees the tool call → routes to `tools`.
3. `ToolNode` runs `multiply`, appends a `ToolMessage("42")`.
4. Edge `tools → llm_call`: Gemini now sees the result and writes "42".
5. No tool call → `tools_condition` returns `END`.

`recursion_limit=12` stops runaway loops (an agent that keeps calling tools forever).

`run_question` returns the final text (`.text` joins the message's text blocks) plus a **trace** of tool calls — great for debugging and for the Streamlit sidebar.

> **Shortcut to know:** LangChain 1.x also offers `from langchain.agents import create_agent`, which builds this same loop in one line. We wrote the graph by hand so you can *see* it. Older `langgraph.prebuilt.create_react_agent` is the deprecated predecessor.

### `chat.py` / `app.py`
`chat.py` is a terminal loop. `app.py` is a Streamlit chat UI; `st.cache_resource` builds the agent once instead of on every rerun, and the sidebar shows the tool trace.

## 4. Run it

```bash
python 01_rag_langgraph/ingest.py                 # once
python 01_rag_langgraph/chat.py                   # terminal
streamlit run 01_rag_langgraph/app.py             # web UI
```

Try:
* `What is RAG?` → uses `search_docs`
* `What is 12 times 34, then add 100?` → uses `multiply` then `add`
* `Explain chunking and then multiply 8 by 9` → uses **both** kinds of tools
* `What's the weather in Delhi?` → no tool fits; a good agent says it can't help

## 5. Common mistakes

| Symptom | Cause / fix |
|---------|-------------|
| `index/store.json not found` | Run `ingest.py` first. |
| Agent never calls `search_docs` | Docstring too vague, or the system prompt doesn't say when to use it. |
| Answers ignore the documents | Chunks too small/large, or `k` too low. Print what `search_docs` returns. |
| Changed documents but old answers | You forgot to re-run `ingest.py`. |
| Infinite tool loop | Keep `recursion_limit`; make tool outputs clear. |
| Mixed embedding models | Query and index must use the **same** embedding model. |

## 6. Interview questions

**Q1. What problem does RAG solve?**
LLMs don't know private or recent data and can hallucinate. RAG retrieves relevant text and supplies it as context so answers are grounded and updatable without retraining.

**Q2. How do you choose chunk size?**
Trade-off: small chunks are precise but lose context, large chunks dilute meaning and cost tokens. Start ~500–1000 chars with ~10% overlap, then tune against an eval set (see module 07).

**Q3. What is the difference between a chain and an agent?**
A chain follows fixed steps. An agent lets the LLM decide which tool to call next, in a loop, until done.

**Q4. In LangGraph, what are nodes, edges and state?**
Nodes are functions, edges define execution order (conditional edges choose dynamically), and state is the shared data (like the message list) updated via reducers.

**Q5. Why does the tool docstring matter?**
It is the only description the LLM sees when choosing a tool and its arguments.

**Q6. How do you stop an agent from looping forever?**
Set a recursion/step limit, return clear tool results, and add timeouts.

**Q7. Dense vs keyword retrieval?**
Dense (embeddings) matches meaning; keyword (BM25) matches exact terms. Hybrid search combines both and is often best in production.

**Q8. How would you improve retrieval quality?**
Better chunking, hybrid search, **reranking** (module 03), metadata filters, query rewriting, and measuring with evals (module 07).

## 7. Further reading
* LangGraph docs: <https://docs.langchain.com/oss/python/langgraph/overview>
* LangChain docs: <https://docs.langchain.com/oss/python/langchain/overview>

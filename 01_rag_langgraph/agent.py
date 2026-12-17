"""A LangGraph agent that can search a knowledge base and do arithmetic.

                 +-------------+   tool calls   +-----------+
   START ------> |  llm_call   | -------------> |   tools   |
                 |  (Gemini)   | <------------- | (ToolNode)|
                 +-------------+  tool results  +-----------+
                        |
                        | no tool calls -> END (final answer)
"""
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the search_docs tool for questions about AI, ML, "
    "RAG, embeddings, transformers or agents. Use the math tools for any arithmetic. "
    "Answer only from tool results when you used a tool, and say so if nothing relevant was found."
)


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def divide(a: int, b: int) -> float:
    """Divide a by b."""
    if b == 0:
        return float("nan")
    return a / b


def make_search_tool(vectorstore):
    """Create a search tool bound to a vector store."""

    @tool
    def search_docs(query: str) -> str:
        """Search the knowledge base about AI/ML concepts. Input: a short search query."""
        docs = vectorstore.similarity_search(query, k=3)
        return "\n\n---\n\n".join(d.page_content for d in docs) or "No results."

    return search_docs


def build_agent(llm, vectorstore):
    """Wire the graph. `llm` is any LangChain chat model that supports tools."""
    tools = [add, multiply, divide, make_search_tool(vectorstore)]
    model = llm.bind_tools(tools)

    def llm_call(state: MessagesState) -> dict:
        reply = model.invoke([SystemMessage(content=SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("llm_call", llm_call)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "llm_call")
    builder.add_conditional_edges("llm_call", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "llm_call")
    return builder.compile()


def run_question(agent, question: str):
    """Run one question. Returns (final_text, trace) where trace lists tool calls."""
    result = agent.invoke({"messages": [("user", question)]}, config={"recursion_limit": 12})
    trace = []
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", None) or []:
            trace.append({"tool": call["name"], "args": call["args"]})
    return result["messages"][-1].text, trace

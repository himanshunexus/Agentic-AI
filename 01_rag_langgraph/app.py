"""Streamlit chat UI with a live tool-call trace.

Run:  streamlit run 01_rag_langgraph/app.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402
from agent import build_agent, run_question  # noqa: E402
from vectorstore import load_index  # noqa: E402

from common.gemini import get_chat_model, get_embeddings  # noqa: E402

st.set_page_config(page_title="LangGraph RAG", page_icon="🤖")
st.title("🤖 LangGraph RAG agent")


@st.cache_resource
def get_agent():
    return build_agent(get_chat_model(), load_index(get_embeddings()))


if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.traces = []

for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if question := st.chat_input("Ask about AI/ML, or do some math"):
    st.chat_message("user").write(question)
    answer, trace = run_question(get_agent(), question)
    st.chat_message("assistant").write(answer)
    st.session_state.history += [("user", question), ("assistant", answer)]
    st.session_state.traces.append((question, trace))

with st.sidebar:
    st.header("Tool trace")
    for q, trace in st.session_state.traces:
        st.markdown(f"**{q}**")
        for step in trace or [{"tool": "(no tools used)", "args": {}}]:
            st.code(f"{step['tool']}({step['args']})")

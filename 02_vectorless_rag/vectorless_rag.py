"""Vectorless RAG: the LLM reads the table of contents and picks sections.

Run:  python 02_vectorless_rag/vectorless_rag.py
      python 02_vectorless_rag/vectorless_rag.py --doc my.pdf --question "..."
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from pydantic import BaseModel, Field  # noqa: E402
from tree_index import (  # noqa: E402
    Node,
    build_tree_from_markdown,
    build_tree_from_pdf,
    compress,
    find_nodes,
    format_tree,
)

from common.gemini import ask, ask_json  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


class TreeSearchResult(BaseModel):
    thinking: str = Field(description="Short reasoning about which sections are relevant")
    node_ids: list[str] = Field(description="node_id values of the most relevant sections")


def tree_search(query: str, tree: list[Node], max_nodes: int = 3, json_fn=ask_json) -> TreeSearchResult:
    """Step 1: show the LLM the tree and let it choose sections."""
    prompt = (
        "You are given a question and a document's table of contents as JSON.\n"
        f"Pick at most {max_nodes} node_ids most likely to contain the answer.\n\n"
        f"Question: {query}\n\nTable of contents:\n{json.dumps(compress(tree), indent=1)}"
    )
    return json_fn(prompt, TreeSearchResult)


def generate_answer(query: str, nodes: list[Node], text_fn=ask) -> str:
    """Step 3: answer ONLY from the chosen sections and cite them."""
    if not nodes:
        return "No relevant section was found in the document."
    context = "\n\n---\n\n".join(
        f"[Section {n.node_id}: {n.title}" + (f", page {n.page}" if n.page else "") + f"]\n{n.text}"
        for n in nodes
    )
    prompt = (
        "Answer the question using ONLY the context. Cite the section id and title after each "
        "claim. If the context does not contain the answer, say so.\n\n"
        f"Question: {query}\n\nContext:\n{context}"
    )
    return text_fn(prompt)


def vectorless_rag(query: str, tree: list[Node], verbose: bool = True, json_fn=ask_json, text_fn=ask) -> str:
    result = tree_search(query, tree, json_fn=json_fn)           # 1. reason over the tree
    nodes = find_nodes(tree, result.node_ids)                    # 2. fetch those sections
    if verbose:
        print(f"Reasoning: {result.thinking}")
        print(f"Chosen sections: {[f'{n.node_id} {n.title}' for n in nodes]}")
    return generate_answer(query, nodes, text_fn=text_fn)        # 3. grounded answer


def load_tree(doc: pathlib.Path) -> list[Node]:
    if doc.suffix.lower() == ".pdf":
        return build_tree_from_pdf(str(doc))
    return build_tree_from_markdown(doc.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", type=pathlib.Path, default=HERE / "sample_docs" / "handbook.md")
    parser.add_argument("--question", default="How many sick days do I get and when do I need a doctor's note?")
    args = parser.parse_args()

    tree = load_tree(args.doc)
    print("Document tree:\n" + format_tree(tree) + "\n")
    print(f"Question: {args.question}\n")
    print("Answer:\n" + vectorless_rag(args.question, tree))


if __name__ == "__main__":
    main()

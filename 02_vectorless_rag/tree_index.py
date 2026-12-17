"""Build a 'table of contents' tree from a document - no embeddings, no chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Node:
    node_id: str
    title: str
    level: int
    text: str = ""
    page: int | None = None
    children: list["Node"] = field(default_factory=list)


def build_tree_from_markdown(markdown: str) -> list[Node]:
    """Turn '#', '##', '###' headings into a nested tree of sections."""
    roots: list[Node] = []
    stack: list[Node] = []
    counter = 0
    current: Node | None = None
    buffer: list[str] = []

    def flush() -> None:
        if current is not None:
            current.text = "\n".join(buffer).strip()

    for line in markdown.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if not match:
            buffer.append(line)
            continue
        flush()
        buffer = []
        counter += 1
        level = len(match.group(1))
        node = Node(node_id=f"{counter:04d}", title=match.group(2), level=level)
        while stack and stack[-1].level >= level:
            stack.pop()
        (stack[-1].children if stack else roots).append(node)
        stack.append(node)
        current = node
    flush()
    return roots


def build_tree_from_pdf(path: str) -> list[Node]:
    """Simple PDF fallback: one node per page (title = first line of the page)."""
    from pypdf import PdfReader

    nodes = []
    for i, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        first_line = text.splitlines()[0][:80] if text else f"Page {i}"
        nodes.append(Node(node_id=f"{i:04d}", title=first_line, level=1, text=text, page=i))
    return nodes


def compress(nodes: list[Node], summary_chars: int = 150) -> list[dict]:
    """Small version of the tree (titles + short preview) to send to the LLM."""
    out = []
    for n in nodes:
        entry: dict[str, Any] = {
            "node_id": n.node_id,
            "title": n.title,
            "preview": " ".join(n.text.split())[:summary_chars],
        }
        if n.children:
            entry["children"] = compress(n.children, summary_chars)
        out.append(entry)
    return out


def flatten(nodes: list[Node]) -> list[Node]:
    flat: list[Node] = []
    for n in nodes:
        flat.append(n)
        flat.extend(flatten(n.children))
    return flat


def find_nodes(nodes: list[Node], ids: list[str]) -> list[Node]:
    wanted = set(ids)
    return [n for n in flatten(nodes) if n.node_id in wanted]


def format_tree(nodes: list[Node], indent: int = 0) -> str:
    lines = []
    for n in nodes:
        lines.append("  " * indent + f"[{n.node_id}] {n.title}")
        if n.children:
            lines.append(format_tree(n.children, indent + 1))
    return "\n".join(lines)

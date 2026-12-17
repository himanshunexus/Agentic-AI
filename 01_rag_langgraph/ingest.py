"""Run ONCE (and again whenever sample_docs/ changes) to build the index.

Run:  python 01_rag_langgraph/ingest.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from common.gemini import get_embeddings  # noqa: E402
from vectorstore import INDEX_FILE, build_index, load_chunks, save_index  # noqa: E402


def main() -> None:
    chunks = load_chunks()
    print(f"Split documents into {len(chunks)} chunks")
    store = build_index(get_embeddings())
    save_index(store)
    print(f"Saved index to {INDEX_FILE}")


if __name__ == "__main__":
    main()

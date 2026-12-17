"""Build, save and load the vector index (the 'knowledge base')."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document  # noqa: E402
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DOCS_DIR = HERE / "sample_docs"
INDEX_FILE = HERE / "index" / "store.json"


def load_chunks(docs_dir: pathlib.Path = DOCS_DIR, chunk_size: int = 500, overlap: int = 50) -> list[Document]:
    """Read every .txt file and split it into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks: list[Document] = []
    for path in sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for piece in splitter.split_text(text):
            chunks.append(Document(page_content=piece, metadata={"source": path.name}))
    return chunks


def build_index(embeddings, docs_dir: pathlib.Path = DOCS_DIR) -> InMemoryVectorStore:
    store = InMemoryVectorStore.from_documents(load_chunks(docs_dir), embeddings)
    return store


def save_index(store: InMemoryVectorStore, path: pathlib.Path = INDEX_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    store.dump(str(path))


def load_index(embeddings, path: pathlib.Path = INDEX_FILE) -> InMemoryVectorStore:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python 01_rag_langgraph/ingest.py")
    return InMemoryVectorStore.load(str(path), embeddings)

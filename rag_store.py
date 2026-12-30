from pathlib import Path
from typing import Any

import chromadb
from ollama import embeddings

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "agentflow_docs"
EMBED_MODEL = "nomic-embed-text"
DOCS_DIR = Path("./docs")

SOURCE_ALIASES: dict[str, str] = {
    "notes": "notes.txt",
    "notes/": "notes.txt",
    "architecture": "architecture.md",
    "architecture/": "architecture.md",
}


def _normalize_source_filter(source: str | None) -> str | None:
    if not source:
        return None

    cleaned = str(source).strip().replace("\\", "/").strip("/")
    if not cleaned:
        return None

    filename = Path(cleaned).name
    mapped = (
        SOURCE_ALIASES.get(cleaned.lower())
        or SOURCE_ALIASES.get(filename.lower())
        or filename
    )

    if DOCS_DIR.exists() and (DOCS_DIR / mapped).is_file():
        return mapped
    return None


def _get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def _embed_query(query: str) -> list[float]:
    response = embeddings(model=EMBED_MODEL, prompt=query)
    if isinstance(response, dict):
        vec = response.get("embedding")
    else:
        vec = getattr(response, "embedding", None)
    if not vec:
        raise ValueError(f"Empty embedding returned for query: {query!r}")
    return list(vec)


def _format_citation(meta: dict[str, Any]) -> str:
    source = meta.get("source") or "unknown"
    chunk_idx = meta.get("chunk_index", 0)
    page = meta.get("page")
    if page is not None and str(page).strip() != "":
        return f"[{source} p.{page}#{chunk_idx}]"
    return f"[{source}#{chunk_idx}]"


def search_docs(
    query: str,
    n_results: int | str = 4,
    source: str | None = None,
) -> str:
    try:
        top_k = max(2, min(int(n_results), 8))
    except (TypeError, ValueError):
        top_k = 4

    safe_source = _normalize_source_filter(source)
    where_filter = {"source": safe_source} if safe_source else None

    try:
        collection = _get_collection()
        query_vec = _embed_query(query)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": top_k,
            "include": ["documents", "metadatas"],
        }
        if where_filter:
            query_kwargs["where"] = where_filter

        results = collection.query(**query_kwargs)
    except Exception as exc:
        return f"Retrieval Error: {exc}"

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]

    if not docs:
        return "No relevant documents found."

    formatted_chunks: list[str] = []
    for doc, meta in zip(docs, metas):
        if not doc:
            continue
        meta_dict = meta if isinstance(meta, dict) else {}
        citation = _format_citation(meta_dict)
        formatted_chunks.append(f"{citation} {doc.strip()}")

    if not formatted_chunks:
        return "No relevant documents found."

    return "\n".join(formatted_chunks)

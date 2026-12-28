import chromadb
from ollama import embeddings

COLLECTION_NAME = "agentflow_docs"
EMBED_MODEL = "nomic-embed-text"
DB_DIR = "./chroma_db"


def search_docs(query: str, n_results: int = 4, source: str | None = None) -> str:
    try:
        top_k = max(4, int(n_results))
    except (TypeError, ValueError):
        top_k = 4

    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    total_docs = collection.count()
    if total_docs == 0:
        return "No indexed documents found in chroma_db. Run ingest_docs.py first."

    where = {"source": source} if source else None
    q_vec = embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
    results = collection.query(
        query_embeddings=[q_vec],
        n_results=min(top_k, total_docs),
        where=where,
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]

    if not docs:
        return "No relevant documents found."

    formatted = []
    for doc, meta in zip(docs, metas):
        meta = meta or {}
        src = meta.get("source", "doc")
        idx = meta.get("chunk_index", "?")
        page = meta.get("page")
        citation = f"[{src} p.{page}#{idx}]" if page is not None else f"[{src}#{idx}]"
        formatted.append(f"{citation} {doc}")

    return "\n".join(formatted)

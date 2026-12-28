import chromadb
from ollama import embeddings

COLLECTION_NAME = "agentflow_docs"
EMBED_MODEL = "nomic-embed-text"
DB_DIR = "./chroma_db"


def chunk_text(text: str, max_chars: int = 220, overlap_lines: int = 1) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    chunks = []
    current = []
    current_len = 0

    for line in lines:
        add_len = len(line) + (1 if current else 0)
        if current and current_len + add_len > max_chars:
            chunks.append("\n".join(current))
            current = current[-overlap_lines:] if overlap_lines > 0 else []
            current_len = sum(len(x) + 1 for x in current)
        current.append(line)
        current_len += len(line) + 1

    if current:
        chunks.append("\n".join(current))
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        res = embeddings(model=EMBED_MODEL, prompt=text)
        vectors.append(res["embedding"])
    return vectors


def main():
    with open("notes.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    chunks = chunk_text(raw_text)
    vectors = embed_texts(chunks)

    client = chromadb.PersistentClient(path=DB_DIR)
    # Pazhaya cut chunks remove panna clean-ah recreate panrom
    client.delete_collection(name=COLLECTION_NAME)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids = [f"notes_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": "notes.txt", "chunk_index": i} for i in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks, embeddings=vectors, metadatas=metadatas)

    query = "Where are long-term user facts stored?"
    q_vec = embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
    results = collection.query(query_embeddings=[q_vec], n_results=2)

    print("Top matches:")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"- [{meta['source']}#{meta['chunk_index']}] {doc}")


if __name__ == "__main__":
    main()

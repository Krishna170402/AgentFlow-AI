import hashlib
import json
from pathlib import Path

import chromadb
from ollama import embeddings
from pypdf import PdfReader

DOCS_DIR = Path("./docs")
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "agentflow_docs"
EMBED_MODEL = "nomic-embed-text"
MANIFEST_PATH = Path("ingest_manifest.json")

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def extract_records(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    records = []

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for chunk_idx, piece in enumerate(chunk_text(page_text)):
                records.append(
                    {
                        "id": f"{path.name}::p{page_idx}#{chunk_idx}",
                        "text": piece,
                        "metadata": {
                            "source": path.name,
                            "page": page_idx,
                            "chunk_index": chunk_idx,
                        },
                    }
                )
    elif suffix in {".txt", ".md"}:
        content = path.read_text(encoding="utf-8", errors="ignore")
        for chunk_idx, piece in enumerate(chunk_text(content)):
            records.append(
                {
                    "id": f"{path.name}#{chunk_idx}",
                    "text": piece,
                    "metadata": {
                        "source": path.name,
                        "chunk_index": chunk_idx,
                    },
                }
            )
    return records


def main() -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    files = sorted(
        p for p in DOCS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    )
    if not files:
        print(f"No supported documents found in {DOCS_DIR}.")
        return

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    manifest = load_manifest()
    active_names = {p.name for p in files}

    # Remove stale entries for files deleted from docs/
    for stale_name in [k for k in manifest if k not in active_names]:
        collection.delete(where={"source": stale_name})
        del manifest[stale_name]

    total_indexed = 0
    for path in files:
        current_hash = file_sha256(path)
        if manifest.get(path.name) == current_hash:
            print(f"Skipped unchanged: {path.name}")
            continue

        collection.delete(where={"source": path.name})
        records = extract_records(path)
        if not records:
            manifest[path.name] = current_hash
            continue

        ids = [r["id"] for r in records]
        documents = [r["text"] for r in records]
        metadatas = [r["metadata"] for r in records]
        vectors = [embeddings(model=EMBED_MODEL, prompt=doc)["embedding"] for doc in documents]

        batch_size = 64
        for i in range(0, len(ids), batch_size):
            collection.upsert(
                ids=ids[i : i + batch_size],
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
                embeddings=vectors[i : i + batch_size],
            )

        manifest[path.name] = current_hash
        total_indexed += len(records)
        print(f"Indexed {len(records)} chunks from {path.name}")

    save_manifest(manifest)
    print(f"Done. Newly indexed {total_indexed} chunks into '{COLLECTION_NAME}' from {DOCS_DIR}.")


if __name__ == "__main__":
    main()

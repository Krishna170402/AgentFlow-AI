import re
from pathlib import Path
from typing import Any

import chromadb
from ollama import embeddings

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "agentflow_docs"
EMBED_MODEL = "nomic-embed-text"
DOCS_DIR = Path("./docs")
RRF_K = 60

SOURCE_ALIASES: dict[str, str] = {
    "notes": "notes.txt",
    "notes/": "notes.txt",
    "architecture": "architecture.md",
    "architecture/": "architecture.md",
}


def _resolve_requested_source(source: str | None) -> str | None:
    """Normalize a requested source string without silently dropping missing files."""
    if not source:
        return None

    cleaned = str(source).strip().replace("\\", "/").strip("/")
    if not cleaned:
        return None

    filename = Path(cleaned).name
    return (
        SOURCE_ALIASES.get(cleaned.lower())
        or SOURCE_ALIASES.get(filename.lower())
        or cleaned
    )


def _matches_source(meta_source: str, requested_source: str) -> bool:
    if not requested_source:
        return True
    meta_norm = (meta_source or "").replace("\\", "/").strip().lower()
    req_norm = requested_source.replace("\\", "/").strip().lower()
    req_name = Path(req_norm).name
    return (
        meta_norm == req_norm
        or meta_norm.endswith(f"/{req_norm}")
        or meta_norm == req_name
        or meta_norm.endswith(f"/{req_name}")
    )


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


def _tokenize(text: str) -> list[str]:
    """Tokenize while preserving exact filenames/identifiers and their sub-parts."""
    raw_tokens = re.findall(r"[a-z0-9_.\-]+", (text or "").lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        parts = [p for p in re.split(r"[_.\-]+", tok) if p]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def _rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    if not candidates:
        return []

    query_lower = (query or "").strip().lower()
    raw_q_tokens = [t for t in re.findall(r"[a-z0-9_.\-]+", query_lower) if len(t) >= 2]
    symbol_tokens = [t for t in raw_q_tokens if "_" in t or "." in t]
    q_token_set = set(raw_q_tokens)
    max_rrf = max(c["rrf_score"] for c in candidates) or 1.0

    for item in candidates:
        doc_lower = item["doc"].lower()
        doc_tokens = set(_tokenize(item["doc"]))

        norm_rrf = item["rrf_score"] / max_rrf
        overlap = len(q_token_set & doc_tokens) / max(len(q_token_set), 1)
        phrase_bonus = 0.20 if query_lower and query_lower in doc_lower else 0.0
        symbol_bonus = (
            0.25 if any(sym in doc_lower for sym in symbol_tokens) else 0.0
        )

        item["final_score"] = (
            0.60 * norm_rrf + 0.25 * overlap + phrase_bonus + symbol_bonus
        )

    candidates.sort(key=lambda x: x["final_score"], reverse=True)
    return candidates[:top_k]


def search_docs(
    query: str,
    n_results: int | str = 4,
    source: str | None = None,
) -> str:
    try:
        top_k = max(2, min(int(n_results), 8))
    except (TypeError, ValueError):
        top_k = 4

    requested_source = _resolve_requested_source(source)

    try:
        collection = _get_collection()
        all_data = collection.get(include=["documents", "metadatas"])
    except Exception as exc:
        return f"Retrieval Error: {exc}"

    all_ids = all_data.get("ids") or []
    all_docs = all_data.get("documents") or []
    all_metas = all_data.get("metadatas") or []

    # 1. Strict Source Filter Guard
    pool: list[dict[str, Any]] = []
    for cid, doc, meta in zip(all_ids, all_docs, all_metas):
        if not doc:
            continue
        meta_dict = meta if isinstance(meta, dict) else {}
        if requested_source and not _matches_source(
            str(meta_dict.get("source") or ""), requested_source
        ):
            continue
        pool.append({"id": cid, "doc": doc, "meta": meta_dict})

    if not pool:
        if requested_source:
            return f"No matching documents found for source: {source}"
        return "No relevant documents found."

    candidate_k = min(max(top_k * 3, 12), len(pool))
    pool_by_id = {item["id"]: item for item in pool}

    # 2. Vector Search (ChromaDB) scoped strictly to matched sources
    vec_ranks: dict[str, int] = {}
    try:
        query_vec = _embed_query(query)
        matched_sources = sorted(
            {
                str(item["meta"].get("source"))
                for item in pool
                if item["meta"].get("source")
            }
        )
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": candidate_k,
            "include": ["documents", "metadatas"],
        }
        if requested_source and matched_sources:
            if len(matched_sources) == 1:
                query_kwargs["where"] = {"source": matched_sources[0]}
            else:
                query_kwargs["where"] = {"source": {"$in": matched_sources}}

        vec_res = collection.query(**query_kwargs)
        vec_ids = (vec_res.get("ids") or [[]])[0]
        for rank, cid in enumerate(vec_ids, start=1):
            if cid in pool_by_id:
                vec_ranks[cid] = rank
    except Exception as exc:
        return f"Retrieval Error: {exc}"

    # 3. BM25 Keyword Search over the filtered pool
    bm25_ranks: dict[str, int] = {}
    if BM25Okapi is not None and pool:
        tokenized_corpus = [_tokenize(item["doc"]) for item in pool]
        q_tokens = _tokenize(query)
        if q_tokens and any(tokenized_corpus):
            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(q_tokens)
            scored_indices = sorted(
                range(len(pool)), key=lambda i: scores[i], reverse=True
            )
            rank = 1
            for idx in scored_indices[:candidate_k]:
                if scores[idx] > 0:
                    bm25_ranks[pool[idx]["id"]] = rank
                    rank += 1

    # 4. Reciprocal Rank Fusion (RRF)
    candidate_ids = set(vec_ranks.keys()) | set(bm25_ranks.keys())
    merged: list[dict[str, Any]] = []
    for cid in candidate_ids:
        rrf_score = 0.0
        if cid in vec_ranks:
            rrf_score += 1.0 / (RRF_K + vec_ranks[cid])
        if cid in bm25_ranks:
            rrf_score += 1.0 / (RRF_K + bm25_ranks[cid])

        base = pool_by_id[cid]
        merged.append(
            {
                "id": cid,
                "doc": base["doc"],
                "meta": base["meta"],
                "rrf_score": rrf_score,
            }
        )

    # 5. Lightweight Reranking -> Top-K
    top_chunks = _rerank_candidates(query, merged, top_k=top_k)

    formatted_chunks = [
        f"{_format_citation(item['meta'])} {item['doc'].strip()}"
        for item in top_chunks
    ]
    if not formatted_chunks:
        return "No relevant documents found."

    return "\n".join(formatted_chunks)

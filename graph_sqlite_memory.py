import json
import operator
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from ollama import chat

try:
    from langchain_core.runnables import RunnableConfig
except ImportError:
    RunnableConfig = dict  # type: ignore[misc,assignment]

BASE_DIR = Path(__file__).resolve().parent
LTM_PATH = BASE_DIR / "long_term_memory.json"
DEFAULT_LOG_PATH = BASE_DIR / "logs" / "agent_runs.jsonl"

BASE_SYSTEM_PROMPT = """You are AgentFlow-AI, a local assistant grounded strictly in retrieved documents.

Rules:
1. For document/RAG questions, call search_docs and copy the EXACT inline citation tag verbatim from the tool output (e.g., [architecture.md#0] or [Agentic AI Learning-384-488.pdf p.13#0]). Place it right after the claim it supports.
2. For non-RAG questions (such as basic arithmetic like 12 + 8), do NOT call search_docs and answer directly without citations.
3. Only refuse if the user asks for private/document facts that are missing from retrieved context.
"""

REWRITE_SYSTEM_PROMPT = (
    "Rewrite the follow-up question into a short standalone search query (under 12 words) "
    "using the conversation history. Preserve exact filenames and code symbols "
    "(e.g., graph_planner.py). Output ONLY the search query."
)

CITATION_TAG_RE = re.compile(
    r"\[(?P<source>[^\]#\n]+?)(?:\s+p\.(?P<page>[^\]#\n]+?))?#(?P<chunk>\d+)\]"
)
FILE_SYMBOL_RE = re.compile(r"\b[A-Za-z0-9_.-]+\.(?:py|md|txt)\b", re.IGNORECASE)
PDF_FILE_RE = re.compile(r"([A-Za-z0-9_.\- ]+\.pdf)\b", re.IGNORECASE)
SNAKE_SYMBOL_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")
FOLLOWUP_REF_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|same|above|previous|"
    r"file|module|script|doc|document|pdf)\b",
    re.IGNORECASE,
)
FOLLOWUP_STARTER_RE = re.compile(
    r"^\s*(and|also|what about|how about|more|why|which|what state|what fields|"
    r"how does|can you expand)\b",
    re.IGNORECASE,
)
RAG_KEYWORDS = (
    ".md",
    ".pdf",
    ".py",
    ".txt",
    "notes",
    "architecture",
    "explain",
    "according to",
    "document",
    "source",
    "state",
    "field",
    "fields",
    "workflow",
    "embedding",
    "embeddings",
)


class AgentState(TypedDict):
    messages: Annotated[list[dict[str, Any]], operator.add]
    question: str
    steps: int
    answer: str


def normalize_message(msg: Any) -> dict[str, Any]:
    if isinstance(msg, dict):
        return {
            "role": msg.get("role", "assistant"),
            "name": msg.get("name", ""),
            "content": msg.get("content", ""),
        }
    return {
        "role": getattr(msg, "type", getattr(msg, "role", "assistant")),
        "name": getattr(msg, "name", "") or "",
        "content": getattr(msg, "content", "") or "",
    }


def looks_like_raw_tool_json(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if stripped.startswith("{") and stripped.endswith("}"):
        return any(k in stripped for k in ('"tool_calls"', '"name"', '"arguments"'))
    return False


def load_long_term_memory() -> dict[str, Any]:
    if not LTM_PATH.exists():
        return {}
    try:
        return json.loads(LTM_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_long_term_memory(data: dict[str, Any]) -> None:
    LTM_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def extract_and_save_fact(text: str) -> dict[str, Any]:
    mem = load_long_term_memory()
    match = re.search(r"\bmy name is\s+([A-Za-z0-9_-]+)", text or "", re.IGNORECASE)
    if match:
        name = match.group(1).strip()
        mem["name"] = name
        key = name.lower()
        entries = mem.get(key, [])
        fact = f"User's name is {key}"
        if fact not in entries:
            entries.append(fact)
        mem[key] = entries
        save_long_term_memory(mem)
    return mem


def log_agent_run(record: dict[str, Any], log_path: Path | None = None) -> None:
    """Append one structured telemetry record to logs/agent_runs.jsonl."""
    target = log_path or Path(os.getenv("AGENTFLOW_LOG_PATH", str(DEFAULT_LOG_PATH)))
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"[WARN] Failed to write telemetry log: {exc}")


def ensure_tool_citations(
    answer: str,
    tool_outputs: list[str],
    preferred_source: str | None = None,
) -> str:
    text = (answer or "").strip()
    if not text or not tool_outputs:
        return text

    joined_tools = "\n".join(tool_outputs)
    tool_tags = [m.group(0) for m in CITATION_TAG_RE.finditer(joined_tools)]
    if not tool_tags:
        return text

    existing_tags = {m.group(0) for m in CITATION_TAG_RE.finditer(text)}
    if existing_tags & set(tool_tags):
        return text

    chosen = None
    if preferred_source:
        target = preferred_source.lower()
        chosen = next(
            (t for t in tool_tags if target in t.lower() and " p." in t),
            None,
        ) or next((t for t in tool_tags if target in t.lower()), None)

    if not chosen:
        chosen = next((t for t in tool_tags if " p." in t), tool_tags[0])

    return f"{text} {chosen}".strip()


def _is_math_only_query(question: str) -> bool:
    q = (question or "").strip().lower()
    if any(k in q for k in (".md", ".pdf", "notes", "architecture", "document")):
        return False
    return bool(re.fullmatch(r"(?:what\s+is\s+)?[0-9+\-*/().\s=]+\??", q))


def _sanitize_source(source: str | None) -> str | None:
    if not source:
        return None
    cleaned = source.strip().lstrip("./")
    if cleaned in ("notes/", "notes"):
        return "notes.md"
    if cleaned == "Agentic AI Learning-384-488.pdf":
        return "docs/Agentic AI Learning-384-488.pdf"
    return cleaned


def _extract_source_from_question(question: str) -> str | None:
    lower = (question or "").lower()
    if "architecture.md" in lower:
        return "architecture.md"
    if "agentic ai learning-384-488.pdf" in lower:
        return "docs/Agentic AI Learning-384-488.pdf"
    if "wifi" in lower or "notes" in lower:
        return "notes.md"
    return None


def _has_explicit_file_ref(question: str) -> bool:
    lower = (question or "").lower()
    return bool(FILE_SYMBOL_RE.search(lower) or PDF_FILE_RE.search(lower))


def _is_followup_question(question: str, prior_messages: list[dict[str, Any]]) -> bool:
    if not prior_messages:
        return False
    if _has_explicit_file_ref(question):
        return False
    return bool(
        FOLLOWUP_REF_RE.search(question or "")
        or FOLLOWUP_STARTER_RE.search(question or "")
    )


def _extract_prior_context(
    prior_messages: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Return (prior_source, anchor_symbol) from recent thread history."""
    prior_source: str | None = None
    anchor_symbol: str | None = None

    for msg in reversed(prior_messages):
        content = msg.get("content", "") or ""
        role = msg.get("role", "")

        if prior_source is None:
            cite_match = CITATION_TAG_RE.search(content)
            if cite_match:
                prior_source = _sanitize_source(cite_match.group("source"))
            elif role == "user":
                prior_source = _extract_source_from_question(content)

        if anchor_symbol is None and role in ("user", "assistant"):
            file_hits = FILE_SYMBOL_RE.findall(content)
            if file_hits:
                anchor_symbol = file_hits[0]
            else:
                snake_hits = [
                    s for s in SNAKE_SYMBOL_RE.findall(content.lower()) if s != "search_docs"
                ]
                if snake_hits:
                    anchor_symbol = snake_hits[0]

        if prior_source and anchor_symbol:
            break

    return prior_source, anchor_symbol


def _chat_safe(
    model_name: str,
    messages: list[dict[str, str]],
    options: dict[str, Any] | None = None,
) -> tuple[str | None, str | None]:
    try:
        resp = chat(
            model=model_name,
            messages=messages,
            options=options or {"temperature": 0},
        )
        content = (resp.get("message") or {}).get("content") if isinstance(resp, dict) else resp["message"]["content"]
        return (content or "").strip(), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _rewrite_followup_query(
    question: str,
    prior_messages: list[dict[str, Any]],
    anchor_symbol: str | None,
    model_name: str,
) -> str:
    """Rewrite a context-dependent follow-up into a standalone retrieval query."""
    history_lines = []
    for msg in prior_messages[-4:]:
        if msg["role"] in ("user", "assistant") and msg.get("content"):
            snippet = " ".join(msg["content"].split())[:280]
            history_lines.append(f"{msg['role'].upper()}: {snippet}")

    history_text = "\n".join(history_lines)
    rewritten, err = _chat_safe(
        model_name=model_name,
        messages=[
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"History:\n{history_text}\n\n"
                    f"Follow-up question: {question}\n"
                    "Standalone search query:"
                ),
            },
        ],
        options={"temperature": 0},
    )

    candidate = ""
    if not err and rewritten:
        candidate = rewritten.splitlines()[0].strip().strip("\"'")
        candidate = re.sub(
            r"^(?:standalone\s+)?(?:search\s+)?query\s*:\s*",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()

    if not candidate or len(candidate.split()) > 20:
        candidate = f"{anchor_symbol} {question}".strip() if anchor_symbol else question.strip()
    elif anchor_symbol and anchor_symbol.lower() not in candidate.lower():
        candidate = f"{anchor_symbol} {candidate}".strip()

    return candidate


def _infer_rag_call(
    question: str,
    prior_messages: list[dict[str, Any]],
    model_name: str,
) -> tuple[str, str | None, str | None]:
    """Return (search_query, preferred_source, rewritten_query_if_used)."""
    q = question.strip()
    lower = q.lower()
    explicit_source = _extract_source_from_question(q)

    if explicit_source:
        if "architecture.md" in lower:
            return q, explicit_source, None
        if "graph_planner.py" in lower:
            return "graph_planner.py", explicit_source, None
        return q, explicit_source, None

    if _is_followup_question(q, prior_messages):
        prior_source, anchor_symbol = _extract_prior_context(prior_messages)
        rewritten = _rewrite_followup_query(q, prior_messages, anchor_symbol, model_name)
        print(f"Rewritten Query: {q!r} -> {rewritten!r} (source={prior_source})")
        return rewritten, prior_source, rewritten

    if "graph_planner.py" in lower:
        return "graph_planner.py", "docs/Agentic AI Learning-384-488.pdf", None

    return q, None, None


def _search_docs_tool(query: str, source: str | None = None, n_results: int = 4) -> str:
    safe_source = _sanitize_source(source)
    print(
        f"Selected Tool: search_docs | Arguments: "
        f"{{'n_results': '{n_results}', 'source': '{safe_source}', 'query': '{query}'}}"
    )

    try:
        import rag_store

        if hasattr(rag_store, "query_docs"):
            output = rag_store.query_docs(query=query, source=safe_source, n_results=n_results)
        elif hasattr(rag_store, "search_docs"):
            output = rag_store.search_docs(query=query, source=safe_source, n_results=n_results)
        elif hasattr(rag_store, "search"):
            output = rag_store.search(query, source=safe_source, n_results=n_results)
        else:
            return (
                "Retrieval Error: No query_docs/search_docs/search function found in rag_store.py."
            )
    except Exception as exc:
        err_msg = f"Retrieval Error: {type(exc).__name__}: {exc}"
        print(f"Tool Result: {err_msg}")
        return err_msg

    output_str = output if isinstance(output, str) else str(output)
    print(f"Tool Result: {output_str}")
    return output_str


def build_app(conn, log_path: Path | None = None):
    model_name = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")

    def assistant_node(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        run_start = time.perf_counter()
        thread_id = "default"
        if isinstance(config, dict):
            thread_id = str((config.get("configurable") or {}).get("thread_id", "default"))

        all_messages = [normalize_message(m) for m in state.get("messages", [])]
        last_user_idx = max(
            (i for i, m in enumerate(all_messages) if m["role"] == "user"),
            default=-1,
        )
        prior_messages = all_messages[:last_user_idx] if last_user_idx > 0 else []
        current_turn_messages = all_messages[last_user_idx + 1 :] if last_user_idx >= 0 else []

        question = state.get("question") or (
            all_messages[last_user_idx]["content"] if last_user_idx >= 0 else ""
        )
        steps = state.get("steps", 0) + 1

        rewritten_query: str | None = None
        tool_used: str | None = None
        source_filter: str | None = None
        retrieval_ms = 0.0
        status = "ok"
        error_msg: str | None = None
        new_messages: list[dict[str, Any]] = []

        def _finish(final_answer: str) -> dict[str, Any]:
            total_ms = round((time.perf_counter() - run_start) * 1000.0, 2)
            citation_count = len(CITATION_TAG_RE.findall(final_answer))
            log_agent_run(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "thread_id": thread_id,
                    "question": question,
                    "rewritten_query": rewritten_query,
                    "tool_used": tool_used,
                    "source_filter": source_filter,
                    "retrieval_ms": round(retrieval_ms, 2),
                    "total_ms": total_ms,
                    "citation_count": citation_count,
                    "status": status,
                    "error": error_msg,
                },
                log_path=log_path,
            )
            new_messages.append({"role": "assistant", "name": "", "content": final_answer})
            return {"messages": new_messages, "steps": steps, "answer": final_answer}

        # 1. Deterministic non-RAG math routing
        if _is_math_only_query(question):
            ans, err = _chat_safe(
                model_name=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "Solve the arithmetic expression accurately and concisely.",
                    },
                    {"role": "user", "content": question},
                ],
                options={"temperature": 0},
            )
            if err or not ans:
                status = "error"
                error_msg = err or "Empty response from Ollama"
                return _finish(
                    "Sorry, I couldn't reach the local Ollama model right now. "
                    "Please make sure Ollama is running and try again."
                )
            return _finish(ans)

        # 2. Decide whether current turn needs retrieval (fresh or follow-up)
        has_tool_msg_this_turn = any(m["role"] == "tool" for m in current_turn_messages)
        is_followup = _is_followup_question(question, prior_messages)
        should_retrieve = (not has_tool_msg_this_turn) and (
            is_followup or any(tok in question.lower() for tok in RAG_KEYWORDS)
        )

        tool_outputs: list[str] = []
        preferred_source: str | None = None

        if should_retrieve:
            search_query, preferred_source, rewritten_query = _infer_rag_call(
                question, prior_messages, model_name
            )
            tool_used = "search_docs"
            source_filter = _sanitize_source(preferred_source)

            t0 = time.perf_counter()
            tool_res = _search_docs_tool(
                query=search_query,
                source=preferred_source,
                n_results=4,
            )
            retrieval_ms = (time.perf_counter() - t0) * 1000.0

            tool_outputs.append(tool_res)
            new_messages.append(
                {"role": "tool", "name": "search_docs", "content": tool_res}
            )

            if tool_res.startswith("Retrieval Error:"):
                status = "error"
                error_msg = tool_res
                return _finish(
                    "I ran into a document retrieval issue while querying local ChromaDB/embeddings. "
                    "Please verify Ollama and chroma_db are available and try again."
                )
        else:
            tool_outputs = [
                m["content"]
                for m in current_turn_messages
                if m["role"] == "tool" and m.get("content")
            ]

        # 3. Build LLM prompt keeping raw user chat history intact
        context_block = (
            f"\n\nRetrieved tool context:\n{chr(10).join(tool_outputs)}"
            if tool_outputs
            else ""
        )
        chat_history = [
            {"role": m["role"], "content": m["content"]}
            for m in all_messages
            if m["role"] in ("user", "assistant")
        ][-8:]

        raw_answer, err = _chat_safe(
            model_name=model_name,
            messages=[
                {"role": "system", "content": BASE_SYSTEM_PROMPT + context_block},
                *chat_history,
            ],
            options={"temperature": 0},
        )
        if err or not raw_answer:
            status = "error"
            error_msg = err or "Empty response from Ollama"
            return _finish(
                "Sorry, I couldn't reach the local Ollama model right now. "
                "Please make sure Ollama is running and try again."
            )

        final_answer = ensure_tool_citations(
            raw_answer,
            tool_outputs,
            preferred_source=preferred_source,
        )
        return _finish(final_answer)

    graph = StateGraph(AgentState)
    graph.add_node("assistant", assistant_node)
    graph.add_edge(START, "assistant")
    graph.add_edge("assistant", END)

    checkpointer = SqliteSaver(conn)
    return graph.compile(checkpointer=checkpointer)

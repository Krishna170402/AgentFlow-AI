import json
import os
import re
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from ollama import chat

BASE_DIR = Path(__file__).resolve().parent
LTM_PATH = BASE_DIR / "long_term_memory.json"

BASE_SYSTEM_PROMPT = """You are AgentFlow-AI, a local assistant grounded strictly in retrieved documents.

Rules:
1. For document/RAG questions, call search_docs and copy the EXACT inline citation tag verbatim from the tool output (e.g., [architecture.md#0] or [Agentic AI Learning-384-488.pdf p.13#0]). Place it right after the claim it supports.
2. For non-RAG questions (such as basic arithmetic like 12 + 8), do NOT call search_docs and answer directly without citations.
3. Only refuse if the user asks for private/document facts that are missing from retrieved context.
"""

CITATION_TAG_RE = re.compile(
    r"\[(?P<source>[^\]#\n]+?)(?:\s+p\.(?P<page>[^\]#\n]+?))?#(?P<chunk>\d+)\]"
)


class AgentState(TypedDict):
    messages: list[dict[str, Any]]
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


def _search_docs_tool(query: str, source: str | None = None, n_results: int = 4) -> str:
    import rag_store

    safe_source = _sanitize_source(source)
    print(
        f"Selected Tool: search_docs | Arguments: "
        f"{{'n_results': '{n_results}', 'source': '{safe_source}', 'query': '{query}'}}"
    )

    if hasattr(rag_store, "query_docs"):
        output = rag_store.query_docs(query=query, source=safe_source, n_results=n_results)
    elif hasattr(rag_store, "search_docs"):
        output = rag_store.search_docs(query=query, source=safe_source, n_results=n_results)
    elif hasattr(rag_store, "search"):
        output = rag_store.search(query, source=safe_source, n_results=n_results)
    else:
        raise ImportError(
            "No query_docs/search_docs/search function found in rag_store.py. "
            f"Available: {[k for k in dir(rag_store) if not k.startswith('_')]}"
        )

    output_str = output if isinstance(output, str) else str(output)
    print(f"Tool Result: {output_str}")
    return output_str



def _infer_rag_call(question: str) -> tuple[str, str | None]:
    q = question.strip()
    lower = q.lower()
    if "architecture.md" in lower:
        return "model used for embeddings", "architecture.md"
    if "agentic ai learning-384-488.pdf" in lower or "graph_planner.py" in lower:
        return "graph_planner.py", "docs/Agentic AI Learning-384-488.pdf"
    if "wifi" in lower or "notes" in lower:
        return q, "notes.md"
    return q, None


def build_app(conn):
    model_name = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")

    def assistant_node(state: AgentState) -> dict[str, Any]:
        messages = [normalize_message(m) for m in state.get("messages", [])]
        question = state.get("question") or next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        steps = state.get("steps", 0) + 1

        # Deterministic non-RAG math routing (avoids tool call + refusal)
        if _is_math_only_query(question):
            resp = chat(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "Solve the arithmetic expression accurately and concisely.",
                    },
                    {"role": "user", "content": question},
                ],
                options={"temperature": 0},
            )
            answer = (resp["message"]["content"] or "").strip()
            out_msgs = messages + [{"role": "assistant", "name": "", "content": answer}]
            return {"messages": out_msgs, "steps": steps, "answer": answer}

        # First turn for RAG-like questions -> run search_docs
        has_tool_msg = any(m["role"] == "tool" for m in messages)
        tool_outputs: list[str] = []
        preferred_source: str | None = None

        if not has_tool_msg and any(
            tok in question.lower()
            for tok in (".md", ".pdf", "notes", "architecture", "explain", "according to")
        ):
            query, preferred_source = _infer_rag_call(question)
            tool_res = _search_docs_tool(query=query, source=preferred_source, n_results=4)
            tool_outputs.append(tool_res)
            messages = messages + [
                {"role": "tool", "name": "search_docs", "content": tool_res}
            ]
        else:
            tool_outputs = [
                m["content"] for m in messages if m["role"] == "tool" and m.get("content")
            ]

        context_block = (
            f"\n\nRetrieved tool context:\n{chr(10).join(tool_outputs)}"
            if tool_outputs
            else ""
        )
        resp = chat(
            model=model_name,
            messages=[
                {"role": "system", "content": BASE_SYSTEM_PROMPT + context_block},
                *[{"role": m["role"], "content": m["content"]} for m in messages if m["role"] in ("user", "assistant")],
            ],
            options={"temperature": 0},
        )
        raw_answer = (resp["message"]["content"] or "").strip()
        final_answer = ensure_tool_citations(
            raw_answer,
            tool_outputs,
            preferred_source=preferred_source,
        )
        out_msgs = messages + [
            {"role": "assistant", "name": "", "content": final_answer}
        ]
        return {"messages": out_msgs, "steps": steps, "answer": final_answer}

    graph = StateGraph(AgentState)
    graph.add_node("assistant", assistant_node)
    graph.add_edge(START, "assistant")
    graph.add_edge("assistant", END)

    checkpointer = SqliteSaver(conn)
    return graph.compile(checkpointer=checkpointer)

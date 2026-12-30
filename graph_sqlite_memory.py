import json
import re
import sqlite3
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from ollama import chat
from typing_extensions import Annotated

from rag_store import search_docs

MODEL_NAME = "llama3.2:3b"
DB_PATH = "checkpoints.sqlite"
MEMORY_PATH = Path("long_term_memory.json")
DOCS_DIR = Path("./docs")
MAX_KEEP_MESSAGES = 8
MAX_STEPS = 3

BASE_SYSTEM_PROMPT = """You are AgentFlow-AI, a local assistant grounded strictly in retrieved documents.

Citation rules (MANDATORY for every RAG answer):
1. When you use facts from search_docs tool output, copy the EXACT inline citation tag verbatim from the tool output—for example [architecture.md#0] or [Agentic AI Learning-384-488.pdf p.13#0].
2. Place the citation immediately after the claim it supports. Never invent, reformat, merge, or omit brackets.
3. If a PDF chunk has no page number, keep its exact [source#chunk] tag.
4. For non-RAG queries (like basic math), do NOT call search_docs and do NOT add citations.
5. If the requested fact is not present in the retrieved documents, state clearly that it could not be found without guessing.

Example:
Tool output: [architecture.md#0] AgentFlow-AI uses Ollama locally with llama3.2:3b for chat and nomic-embed-text for embeddings.
Good answer: The model used for embeddings is nomic-embed-text [architecture.md#0].
"""


DOC_KEYWORDS = (
    "notes",
    "document",
    "docs",
    "pdf",
    "file",
    "checkpoint",
    "long-term",
    "trim",
    "rag",
    "where ",
    "model",
    "embedding",
    "embeddings",
    "architecture",
    "summarize",
    "summary",
    "graph_planner",
    "graph_reflection",
)

SOURCE_ALIASES = {
    "architecture": "architecture.md",
    "embedding": "architecture.md",
    "embeddings": "architecture.md",
    "notes": "notes.txt",
}

SEARCH_DOCS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search indexed local documents in ChromaDB for grounded answers and citations.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "n_results": {
                    "type": "integer",
                    "description": "Number of chunks to return (use 4 for multi-file queries)",
                },
                "source": {
                    "type": "string",
                    "description": "Optional exact filename in docs/, e.g. architecture.md",
                },
            },
            "required": ["query"],
        },
    },
}

TOOL_REGISTRY = {
    "search_docs": search_docs,
}


class AgentState(TypedDict):
    messages: Annotated[list[dict], add_messages]
    question: str
    steps: int
    answer: str


def load_long_term_memory() -> dict:
    if not MEMORY_PATH.exists():
        return {}
    try:
        return json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_long_term_memory(data: dict) -> None:
    MEMORY_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def extract_and_save_fact(text: str) -> None:
    lowered = text.lower().strip()
    if lowered.startswith("my name is "):
        name = text[11:].strip().rstrip(".")
        if name:
            mem = load_long_term_memory()
            mem["name"] = name
            save_long_term_memory(mem)


def build_system_prompt() -> str:
    mem = load_long_term_memory()
    if not mem:
        return BASE_SYSTEM_PROMPT
    facts = ", ".join(f"{k}: {v}" for k, v in mem.items())
    return f"{BASE_SYSTEM_PROMPT}\nKnown user facts: {facts}"


def detect_source_filter(question: str) -> str | None:
    q = (question or "").lower()
    if DOCS_DIR.exists():
        for path in DOCS_DIR.iterdir():
            if path.is_file() and path.name.lower() in q:
                return path.name
    for alias, filename in SOURCE_ALIASES.items():
        if alias in q and (DOCS_DIR / filename).exists():
            return filename
    return None


def _parse_tool_args(raw_args) -> dict:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {"query": raw_args}
        except json.JSONDecodeError:
            return {"query": raw_args}
    return {}


def normalize_tool_calls(raw_tool_calls, fallback_prefix: str = "call") -> list[dict]:
    normalized = []
    for idx, call in enumerate(raw_tool_calls or []):
        if isinstance(call, dict):
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = call.get("name") or fn.get("name") or ""
            args = _parse_tool_args(call.get("args") if "args" in call else fn.get("arguments"))
            call_id = call.get("id") or f"{fallback_prefix}_{idx}"
        else:
            fn = getattr(call, "function", None)
            name = getattr(call, "name", None) or getattr(fn, "name", "") or ""
            raw_args = getattr(call, "args", None)
            if raw_args is None and fn is not None:
                raw_args = getattr(fn, "arguments", {})
            args = _parse_tool_args(raw_args)
            call_id = getattr(call, "id", None) or f"{fallback_prefix}_{idx}"

        normalized.append(
            {
                "id": str(call_id),
                "type": "tool_call",
                "name": name,
                "args": args,
            }
        )
    return normalized


def normalize_message(msg) -> dict:
    if isinstance(msg, dict):
        out = dict(msg)
        if out.get("tool_calls"):
            out["tool_calls"] = normalize_tool_calls(out["tool_calls"])
        return out

    role = getattr(msg, "type", None) or getattr(msg, "role", "user")
    if role == "human":
        role = "user"
    elif role == "ai":
        role = "assistant"

    out = {"role": role, "content": getattr(msg, "content", "") or ""}
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        out["tool_calls"] = normalize_tool_calls(tool_calls)

    name = getattr(msg, "name", None)
    if name:
        out["name"] = name

    tool_call_id = getattr(msg, "tool_call_id", None)
    if tool_call_id:
        out["tool_call_id"] = tool_call_id
    return out


def trim_history(messages: list[dict], max_keep: int = MAX_KEEP_MESSAGES) -> list[dict]:
    normalized = [normalize_message(m) for m in messages]
    sliced = normalized[-max_keep:] if len(normalized) > max_keep else normalized
    cleaned = []
    for m in sliced:
        if m.get("role") == "tool" and not cleaned:
            continue
        cleaned.append(m)
    return cleaned


def to_ollama_messages(messages: list[dict]) -> list[dict]:
    converted = []
    for m in messages:
        msg = normalize_message(m)
        role = msg.get("role", "user")
        out = {"role": role, "content": msg.get("content", "") or ""}

        if role == "assistant" and msg.get("tool_calls"):
            out["tool_calls"] = [
                {
                    "function": {
                        "name": call["name"],
                        "arguments": call["args"],
                    }
                }
                for call in normalize_tool_calls(msg["tool_calls"])
            ]

        if role == "tool":
            if msg.get("name"):
                out["name"] = msg["name"]
            if msg.get("tool_call_id"):
                out["tool_call_id"] = msg["tool_call_id"]

        converted.append(out)
    return converted


def is_pure_arithmetic(question: str) -> bool:
    q = (question or "").strip().lower()
    q = re.sub(r"^(what is|calculate|compute)\s+", "", q).rstrip("?. ")
    return bool(re.fullmatch(r"[0-9\s+\-*/().]+", q))


def get_available_tools(question: str) -> list[dict]:
    if is_pure_arithmetic(question):
        return []
    q = (question or "").lower()
    if any(k in q for k in DOC_KEYWORDS):
        return [SEARCH_DOCS_SCHEMA]
    return []


def looks_like_raw_tool_json(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    return bool(
        re.search(
            r'\{\s*"name"\s*:\s*"(read_file|search_docs|add|subtract|multiply|divide)"',
            stripped,
        )
    )


def llm_node(state: AgentState) -> dict:
    steps = state.get("steps", 0)
    trimmed = trim_history(state["messages"])
    payload_messages = to_ollama_messages(
        [{"role": "system", "content": build_system_prompt()}, *trimmed]
    )
    tools = get_available_tools(state.get("question", ""))

    options = {"num_ctx": 2048, "temperature": 0.1}
    response = chat(
        model=MODEL_NAME,
        messages=payload_messages,
        tools=tools or None,
        options=options,
    )

    msg = response["message"]
    content = (msg.get("content") or "").strip()
    raw_tool_calls = msg.get("tool_calls") or []
    tool_calls = normalize_tool_calls(raw_tool_calls, fallback_prefix=f"step{steps}")

    if not tool_calls and looks_like_raw_tool_json(content):
        retry_messages = to_ollama_messages(
            [
                *trimmed,
                {
                    "role": "system",
                    "content": (
                        "Never output raw JSON tool calls in text. "
                        "If the indexed documents do not contain the answer, say clearly that it was not found."
                    ),
                },
            ]
        )
        retry_system = [{"role": "system", "content": build_system_prompt()}]
        retry_resp = chat(
            model=MODEL_NAME,
            messages=[*retry_system, *retry_messages],
            options=options,
        )
        content = (retry_resp["message"].get("content") or "").strip()
        if looks_like_raw_tool_json(content):
            content = "I could not find that information in the indexed documents."

    assistant_msg = {"role": "assistant", "content": content}
    if tool_calls:
        assistant_msg["tool_calls"] = tool_calls

    return {
        "messages": [assistant_msg],
        "steps": steps + 1,
        "answer": content,
    }


def tool_node(state: AgentState) -> dict:
    last_msg = normalize_message(state["messages"][-1])
    tool_calls = normalize_tool_calls(last_msg.get("tool_calls") or [])
    tool_messages = []

    for call in tool_calls:
        name = call["name"]
        args = call["args"]
        call_id = call["id"]

        print(f"Selected Tool: {name} | Arguments: {args}")
        func = TOOL_REGISTRY.get(name)
        if not func:
            result = f"Tool Error: Unknown tool '{name}'."
        else:
            try:
                if name == "search_docs":
                    query = str(args.get("query", state.get("question", "")))
                    n_results = args.get("n_results", 4)
                    source = args.get("source") or detect_source_filter(state.get("question", ""))
                    if source and not (DOCS_DIR / Path(source).name).is_file():
                        source = None
                    result = func(query=query, n_results=n_results, source=source)
                else:
                    result = str(func(**args))
            except Exception as exc:
                result = f"Tool Error: {exc}"

        print(f"Tool Result: {result}")
        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": result,
            }
        )

    return {"messages": tool_messages}


def route_agent(state: AgentState) -> str:
    last_msg = normalize_message(state["messages"][-1])
    tool_calls = last_msg.get("tool_calls") or []
    if tool_calls and state.get("steps", 0) < MAX_STEPS:
        return "tools"
    return END


def build_app(conn: sqlite3.Connection):
    checkpointer = SqliteSaver(conn)
    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")
    return graph.compile(checkpointer=checkpointer)


def main():
    thread_id = "day5-rag-session-v3"
    config = {"configurable": {"thread_id": thread_id}}

    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        app = build_app(conn)
        print(f"AgentFlow-AI ready (thread={thread_id}). Type 'exit' to quit.")
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break

            extract_and_save_fact(user_input)
            state_input = {
                "messages": [{"role": "user", "content": user_input}],
                "question": user_input,
                "steps": 0,
                "answer": "",
            }
            result = app.invoke(state_input, config=config)
            print(f"AI: {result.get('answer', '')}\n")


if __name__ == "__main__":
    main()

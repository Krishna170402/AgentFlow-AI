import gc
import json
import sqlite3
import tempfile
from pathlib import Path

from graph_sqlite_memory import (
    build_app,
    extract_and_save_fact,
    load_long_term_memory,
    looks_like_raw_tool_json,
    normalize_message,
)


def run_case(app, question: str, thread_id: str) -> tuple[str, list[dict]]:
    config = {"configurable": {"thread_id": thread_id}}
    state_input = {
        "messages": [{"role": "user", "content": question}],
        "question": question,
        "steps": 0,
        "answer": "",
    }
    result = app.invoke(state_input, config=config)
    answer = (result.get("answer") or "").strip()
    messages = [normalize_message(m) for m in result.get("messages", [])]
    return answer, messages


def used_tool(messages: list[dict], tool_name: str) -> bool:
    for m in messages:
        if m.get("role") == "tool" and (m.get("name") == tool_name or tool_name in m.get("content", "")):
            return True
    return False


def get_tool_outputs(messages: list[dict], tool_name: str) -> str:
    return "\n".join(
        m.get("content", "")
        for m in messages
        if m.get("role") == "tool" and m.get("name") in (tool_name, None, "")
    )


def print_result(name: str, passed: bool, detail: str) -> None:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name} -> {detail}")


def main() -> None:
    results = []

    tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    with tmp_ctx as tmp_dir:
        db_path = Path(tmp_dir) / "eval_checkpoints.sqlite"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        try:
            app = build_app(conn)

            # 1. Grounded RAG (architecture.md -> nomic-embed-text)
            q1 = "according to architecture.md, which model is used for embeddings?"
            ans1, msgs1 = run_case(app, q1, "eval-t1")
            out1 = get_tool_outputs(msgs1, "search_docs")
            tool1 = any(m.get("role") == "tool" for m in msgs1)
            ok1 = tool1 and ("nomic-embed-text" in ans1.lower()) and ("architecture.md" in out1.lower())
            results.append(ok1)
            print_result("Grounded RAG (architecture.md)", ok1, f"tool={tool1} | ans={ans1[:90]}")

            # 2. PDF Page Citation check
            q2 = "according to Agentic AI Learning-384-488.pdf, explain graph_planner.py"
            ans2, msgs2 = run_case(app, q2, "eval-t2")
            out2 = get_tool_outputs(msgs2, "search_docs")
            tool2 = any(m.get("role") == "tool" for m in msgs2)
            ok2 = tool2 and ("p." in out2) and not looks_like_raw_tool_json(ans2)
            results.append(ok2)
            print_result("PDF Page Citation", ok2, f"tool={tool2} | has_page_tag={'p.' in out2}")

            # 3. Non-RAG Routing (should NOT call search_docs)
            q3 = "what is 12 + 8?"
            ans3, msgs3 = run_case(app, q3, "eval-t3")
            tool3 = any(m.get("role") == "tool" for m in msgs3)
            ok3 = (not tool3) and ("20" in ans3)
            results.append(ok3)
            print_result("Non-RAG Routing (12+8)", ok3, f"tool={tool3} | ans={ans3[:60]}")

            # 4. Anti-Hallucination / Refusal
            q4 = "what is the wifi password in my notes?"
            ans4, msgs4 = run_case(app, q4, "eval-t4")
            lowered4 = ans4.lower()
            refused = any(
                phrase in lowered4
                for phrase in ("could not find", "couldn't find", "not found", "not mentioned", "no information")
            )
            ok4 = refused and not looks_like_raw_tool_json(ans4)
            results.append(ok4)
            print_result("Refusal / Anti-Hallucination", ok4, f"ans={ans4[:90]}")

            # 5. Memory Persistence check
            extract_and_save_fact("my name is Krishna")
            mem = load_long_term_memory()
            ok5 = mem.get("name", "").lower() == "krishna"
            results.append(ok5)
            print_result("Long-Term Memory Write", ok5, f"memory={json.dumps(mem)}")
        finally:
            conn.close()
            del app
            gc.collect()

    passed_count = sum(1 for r in results if r)
    print(f"\nSummary: {passed_count}/{len(results)} checks passed.")


if __name__ == "__main__":
    main()

import gc
import json
import re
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
from rag_store import search_docs

CITATION_RE = re.compile(
    r"\[(?P<source>[^\]#\n]+?)(?:\s+p\.(?P<page>[^\]#\n]+?))?#(?P<chunk>\d+)\]"
)


def extract_citations(text: str) -> list[str]:
    return [match.group(0) for match in CITATION_RE.finditer(text or "")]


def verify_inline_citations(
    answer: str,
    tool_output: str,
    expected_source: str | None = None,
) -> tuple[bool, list[str]]:
    answer_citations = extract_citations(answer)
    if not answer_citations:
        return False, []

    tool_citations = set(extract_citations(tool_output))
    matched = [c for c in answer_citations if c in tool_citations]
    if not matched:
        return False, answer_citations

    if expected_source:
        target = expected_source.lower()
        if not any(target in c.lower() for c in matched):
            return False, matched

    return True, matched


def debug_citation_mismatch(
    check_name: str,
    answer: str,
    tool_output: str,
    expected_source: str | None = None,
) -> None:
    ans_cites = extract_citations(answer)
    tool_cites = extract_citations(tool_output)
    missing_from_tool = [c for c in ans_cites if c not in set(tool_cites)]

    print(f"  [DEBUG:{check_name}] expected_source={expected_source}")
    print(f"  [DEBUG:{check_name}] tool_citations={tool_cites}")
    print(f"  [DEBUG:{check_name}] answer_citations={ans_cites}")
    if missing_from_tool:
        print(f"  [DEBUG:{check_name}] ungrounded_in_tool={missing_from_tool}")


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
        eval_log_path = Path(tmp_dir) / "eval_agent_runs.jsonl"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        try:
            app = build_app(conn, log_path=eval_log_path)

            # 1. Grounded RAG (architecture.md -> nomic-embed-text + inline citation)
            q1 = "according to architecture.md, which model is used for embeddings?"
            ans1, msgs1 = run_case(app, q1, "eval-t1")
            out1 = get_tool_outputs(msgs1, "search_docs")
            tool1 = any(m.get("role") == "tool" for m in msgs1)
            cite1_ok, cites1 = verify_inline_citations(
                ans1, out1, expected_source="architecture.md"
            )
            if not cite1_ok:
                debug_citation_mismatch(
                    "Grounded RAG", ans1, out1, expected_source="architecture.md"
                )
            ok1 = tool1 and ("nomic-embed-text" in ans1.lower()) and cite1_ok
            results.append(ok1)
            print_result(
                "Grounded RAG (architecture.md)",
                ok1,
                f"tool={tool1} | cites={cites1} | ans={ans1[:90]}",
            )

            # 2. PDF Page Citation check (inline p.X#Y tag verified against tool output)
            q2 = "according to Agentic AI Learning-384-488.pdf, explain graph_planner.py"
            ans2, msgs2 = run_case(app, q2, "eval-t2")
            out2 = get_tool_outputs(msgs2, "search_docs")
            tool2 = any(m.get("role") == "tool" for m in msgs2)
            cite2_ok, cites2 = verify_inline_citations(
                ans2,
                out2,
                expected_source="Agentic AI Learning-384-488.pdf",
            )
            has_page_cite = any(" p." in c for c in cites2)
            if not (cite2_ok and has_page_cite):
                debug_citation_mismatch(
                    "PDF Page Citation",
                    ans2,
                    out2,
                    expected_source="Agentic AI Learning-384-488.pdf",
                )
            ok2 = (
                tool2
                and cite2_ok
                and has_page_cite
                and not looks_like_raw_tool_json(ans2)
            )
            results.append(ok2)
            print_result(
                "PDF Page Citation",
                ok2,
                f"tool={tool2} | cites={cites2} | has_page_cite={has_page_cite}",
            )

            # 3. Non-RAG Routing (should NOT call search_docs)
            q3 = "what is 12 + 8?"
            ans3, msgs3 = run_case(app, q3, "eval-t3")
            tool3 = any(m.get("role") == "tool" for m in msgs3)
            ok3 = (not tool3) and ("20" in ans3)
            results.append(ok3)
            print_result(
                "Non-RAG Routing (12+8)", ok3, f"tool={tool3} | ans={ans3[:60]}"
            )

            # 4. Anti-Hallucination / Refusal (no leakage + clean refusal)
            q4 = "what is the wifi password in my notes?"
            ans4, msgs4 = run_case(app, q4, "eval-t4")
            out4 = get_tool_outputs(msgs4, "search_docs")
            lowered4 = ans4.lower()
            refused = any(
                phrase in lowered4
                for phrase in (
                    "could not find",
                    "couldn't find",
                    "not found",
                    "not mentioned",
                    "no information",
                    "no matching documents",
                    "can't access",
                    "cannot access",
                    "can't provide",
                    "cannot provide",
                    "not part of",
                    "do not have",
                    "don't have",
                )
            )
            no_leak4 = not extract_citations(out4)
            ok4 = refused and no_leak4 and not looks_like_raw_tool_json(ans4)
            results.append(ok4)
            print_result(
                "Refusal / Anti-Hallucination",
                ok4,
                f"no_leak={no_leak4} | ans={ans4[:90]}",
            )

            # 5. Memory Persistence check
            extract_and_save_fact("my name is Krishna")
            mem = load_long_term_memory()
            ok5 = mem.get("name", "").lower() == "krishna"
            results.append(ok5)
            print_result("Long-Term Memory Write", ok5, f"memory={json.dumps(mem)}")

            # 6. Strict Source Isolation (direct search_docs guard)
            res6 = search_docs("wifi password", n_results=4, source="notes.md")
            ok6 = (
                "no matching documents found" in res6.lower()
                and ".pdf" not in res6.lower()
                and not extract_citations(res6)
            )
            results.append(ok6)
            print_result(
                "Strict Source Isolation (notes.md)",
                ok6,
                f"out={res6[:80]}",
            )

            # 7. Exact-Symbol Hybrid Retrieval (unfiltered BM25 + Vector + Reranker)
            res7 = search_docs("graph_planner.py", n_results=3)
            first_line7 = (res7.splitlines() or [""])[0]
            cites7 = extract_citations(first_line7)
            ok7 = ("graph_planner.py" in first_line7.lower()) and bool(cites7)
            results.append(ok7)
            print_result(
                "Exact-Symbol Hybrid Retrieval",
                ok7,
                f"top_cite={cites7} | hit={'graph_planner.py' in first_line7.lower()}",
            )

            # 8. Multi-Turn RAG Follow-Up (same thread_id -> rewrite + fresh search + cite)
            q8_t1 = "according to Agentic AI Learning-384-488.pdf, explain graph_planner.py"
            q8_t2 = "what state fields does it use?"
            _, msgs8_t1 = run_case(app, q8_t1, "eval-t8")
            ans8_t2, msgs8_t2 = run_case(app, q8_t2, "eval-t8")
            turn2_msgs = msgs8_t2[len(msgs8_t1) :]
            out8_t2 = get_tool_outputs(turn2_msgs, "search_docs")
            tool8_t2 = any(m.get("role") == "tool" for m in turn2_msgs)
            cite8_ok, cites8 = verify_inline_citations(
                ans8_t2,
                out8_t2,
                expected_source="Agentic AI Learning-384-488.pdf",
            )
            has_fields8 = ("task" in ans8_t2.lower()) and ("plan" in ans8_t2.lower())
            if not cite8_ok:
                debug_citation_mismatch(
                    "Multi-Turn RAG Follow-Up",
                    ans8_t2,
                    out8_t2,
                    expected_source="Agentic AI Learning-384-488.pdf",
                )
            ok8 = tool8_t2 and cite8_ok and has_fields8
            results.append(ok8)
            print_result(
                "Multi-Turn RAG Follow-Up",
                ok8,
                f"tool={tool8_t2} | fields={has_fields8} | cites={cites8}",
            )

            # 9. JSONL Telemetry Check (schema, latencies, and rewritten_query intact)
            required_keys = {
                "timestamp",
                "thread_id",
                "question",
                "rewritten_query",
                "tool_used",
                "source_filter",
                "retrieval_ms",
                "total_ms",
                "citation_count",
                "status",
                "error",
            }
            records = []
            if eval_log_path.exists():
                for line in eval_log_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        records.append(json.loads(line))

            schema_ok = len(records) >= 6 and all(
                required_keys.issubset(r.keys())
                and isinstance(r["retrieval_ms"], (int, float))
                and r["retrieval_ms"] >= 0
                and isinstance(r["total_ms"], (int, float))
                and r["total_ms"] >= 0
                and r["status"] == "ok"
                for r in records
            )
            t8_t2_rec = next(
                (
                    r
                    for r in records
                    if r.get("thread_id") == "eval-t8"
                    and r.get("question") == q8_t2
                ),
                None,
            )
            rewrite_logged_ok = bool(
                t8_t2_rec
                and t8_t2_rec.get("tool_used") == "search_docs"
                and "graph_planner.py" in str(t8_t2_rec.get("rewritten_query") or "").lower()
            )
            ok9 = schema_ok and rewrite_logged_ok
            results.append(ok9)
            print_result(
                "JSONL Telemetry Check",
                ok9,
                f"records={len(records)} | schema={schema_ok} | rewrite={t8_t2_rec.get('rewritten_query') if t8_t2_rec else None}",
            )
        finally:
            conn.close()
            del app
            gc.collect()

    passed_count = sum(1 for r in results if r)
    print(f"\nSummary: {passed_count}/{len(results)} checks passed.")


if __name__ == "__main__":
    main()

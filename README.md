# AgentFlow-AI

Local Agentic AI & RAG assistant built with **LangGraph**, **Ollama** (`llama3.2:3b` + `nomic-embed-text`), **ChromaDB**, **SQLite** (`SqliteSaver`), and **Pydantic**.

## Architecture

```text
START -> llm (StateGraph + tool routing) -> tools (search_docs) -> llm -> END
               |                                         |
               +------ SqliteSaver (checkpoints) <-------+
               +------ long_term_memory.json

import json
from pathlib import Path

STORE_PATH = Path(__file__).resolve().parent / "long_term_memory.json"


def load_memories(user_id: str = "krishna") -> list[str]:
    if not STORE_PATH.exists():
        return []
    data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    return data.get(user_id, [])


def save_memory(fact: str, user_id: str = "krishna") -> None:
    fact = fact.strip()
    if not fact:
        return
    data = {}
    if STORE_PATH.exists():
        data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    user_facts = data.setdefault(user_id, [])
    if fact not in user_facts:
        user_facts.append(fact)
    STORE_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def extract_and_save_fact(question: str, user_id: str = "krishna") -> str | None:
    q = question.strip()
    lower = q.lower()
    if lower.startswith("my name is "):
        name = q[11:].strip().rstrip(".")
        fact = f"User's name is {name}"
        save_memory(fact, user_id)
        return fact
    return None

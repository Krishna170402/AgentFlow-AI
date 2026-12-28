from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    count: int


def counter_node(state: AgentState):
    count = state["count"] + 1

    print("Count:", count)

    return {"count": count}


def check_count(state: AgentState):
    if state["count"] >= 3:
        return END
    else:
        return "counter"


graph = StateGraph(AgentState)

graph.add_node("counter", counter_node)

graph.add_edge(START, "counter")

graph.add_conditional_edges(
    "counter",
    check_count
)

app = graph.compile()

result = app.invoke({"count": 0})

print("Final State:", result)
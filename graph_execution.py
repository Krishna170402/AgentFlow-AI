from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from ollama import chat
from pydantic import BaseModel
from tools import read_file, add


class AgentState(TypedDict):
    task: str
    plan: list[str]
    answer: str


class Plan(BaseModel):
    steps: list[str]


def planner_node(state: AgentState):

    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": f"""
                Task: {state["task"]}

                Return these two steps in order:
                read_file
                calculate_total
                """
            }
        ],
        format=Plan.model_json_schema()
    )

    result = Plan.model_validate_json(
        response.message.content
    )

    return {"plan": result.steps}


def executor_node(state: AgentState):

    if state["plan"] != ["read_file", "calculate_total"]:
        return {"answer": "Invalid plan"}

    content = ""
    total = 0

    for step in state["plan"]:

        print("Executing:", step)

        if step == "read_file":
            content = read_file("sales.txt")

        elif step == "calculate_total":

            for line in content.splitlines():

                if not line.strip():
                    continue

                label, value = line.split(":", 1)

                total = add(total, int(value.strip()))

    return {"answer": f"Total sales: {total}"}


graph = StateGraph(AgentState)

graph.add_node("planner", planner_node)
graph.add_node("executor", executor_node)

graph.add_edge(START, "planner")
graph.add_edge("planner", "executor")
graph.add_edge("executor", END)

app = graph.compile()

result = app.invoke({
    "task": "Read sales.txt and calculate total sales",
    "plan": [],
    "answer": ""
})

print("Plan:", result["plan"])
print("AI:", result["answer"])
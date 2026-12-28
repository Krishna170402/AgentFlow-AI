from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from ollama import chat
from pydantic import BaseModel


class AgentState(TypedDict):
    task: str
    plan: list[str]


class Plan(BaseModel):
    steps: list[str]


def planner_node(state: AgentState):

    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": f"""
                Break this task into small executable steps.
                Do not execute the task.

                Task: {state["task"]}
                """
            }
        ],
        format=Plan.model_json_schema()
    )

    result = Plan.model_validate_json(
        response.message.content
    )

    return {"plan": result.steps}


graph = StateGraph(AgentState)

graph.add_node("planner", planner_node)

graph.add_edge(START, "planner")
graph.add_edge("planner", END)

app = graph.compile()

result = app.invoke({
    "task": input("Enter Task: "),
    "plan": []
})

print("Generated Plan:")

for step in result["plan"]:
    print(step)
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from ollama import chat
from tools import add


class AgentState(TypedDict):
    question: str
    answer: str


def question_node(state: AgentState):
    print("Question:", state["question"])
    return {}


def greeting_node(state: AgentState):
    return {"answer": "Hello! How can I help you?"}


def calculator_node(state: AgentState):
    try:
        _, a, b = state["question"].split()

        result = add(int(a), int(b))

        return {"answer": str(result)}

    except ValueError:
        return {"answer": "Use format: add 10 20"}


def answer_node(state: AgentState):
    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": state["question"]
            }
        ]
    )

    return {"answer": response.message.content}


def route_question(state: AgentState):
    question = state["question"].strip().lower()

    if question == "hello":
        return "greeting"

    elif question.startswith("add "):
        return "calculator"

    else:
        return "answer"


graph = StateGraph(AgentState)

graph.add_node("question", question_node)
graph.add_node("greeting", greeting_node)
graph.add_node("calculator", calculator_node)
graph.add_node("answer", answer_node)

graph.add_edge(START, "question")

graph.add_conditional_edges(
    "question",
    route_question
)

graph.add_edge("greeting", END)
graph.add_edge("calculator", END)
graph.add_edge("answer", END)

app = graph.compile()

result = app.invoke({
    "question": input("You: "),
    "answer": ""
})

print("AI:", result["answer"])
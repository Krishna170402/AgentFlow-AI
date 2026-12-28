from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from ollama import chat
from pydantic import BaseModel


class AgentState(TypedDict):
    question: str
    answer: str
    review: str
    approved: bool
    attempts: int


class Review(BaseModel):
    approved: bool
    feedback: str


def answer_node(state: AgentState):

    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": f"""
                Question: {state["question"]}

                Previous answer: {state["answer"]}
                Feedback: {state["review"]}

                Answer the question.
                Improve the previous answer if needed.
                """
            }
        ]
    )

    return {
        "answer": response.message.content,
        "attempts": state["attempts"] + 1
    }


def reflection_node(state: AgentState):

    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": f"""
                Question: {state["question"]}
                Answer: {state["answer"]}

                Review the answer.
                Approve it if correct and sufficient.
                Otherwise provide improvement feedback.
                """
            }
        ],
        format=Review.model_json_schema()
    )

    result = Review.model_validate_json(
        response.message.content
    )

    return {
        "approved": result.approved,
        "review": result.feedback
    }


def route_review(state: AgentState):

    if state["approved"] or state["attempts"] >= 3:
        return END

    return "answer"


graph = StateGraph(AgentState)

graph.add_node("answer", answer_node)
graph.add_node("reflection", reflection_node)

graph.add_edge(START, "answer")
graph.add_edge("answer", "reflection")

graph.add_conditional_edges(
    "reflection",
    route_review
)

app = graph.compile()

result = app.invoke({
    "question": input("You: "),
    "answer": "",
    "review": "",
    "approved": False,
    "attempts": 0
})

print("AI Answer:", result["answer"])
print("Review:", result["review"])
print("Approved:", result["approved"])
print("Attempts:", result["attempts"])
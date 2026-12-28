
from ollama import chat

MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """
You are AgentFlow AI, a helpful AI assistant.
Explain concepts in simple words.
Give practical examples.
Keep answers concise.
If you are unsure, say so.
"""


def ask_ai(question):

    response = chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": question
            }
        ],
        options={
            "temperature": 0.3
        }
    )

    return response.message.content


def main():

    print("Welcome to AgentFlow AI")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ")

        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

        if not question.strip():
            continue

        try:
            answer = ask_ai(question)
            print(f"\nAI: {answer}\n")

        except Exception as error:
            print(f"Error: {error}")


if __name__ == "__main__":
    main()

from ollama import chat
from pydantic import BaseModel, ValidationError

class SalesReport(BaseModel):
    total_sales: int
    highest_month: str

response = chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": """
            January sales: 1000
            February sales: 2000
            March sales: 3000

            Return total sales and highest month.
            """
        }
    ],
    format=SalesReport.model_json_schema()
)

try:
    report = SalesReport.model_validate_json(
        response.message.content
    )

    print(report.total_sales)
    print(report.highest_month)

except ValidationError:
    print("Invalid AI response")
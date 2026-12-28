from pydantic import BaseModel, ValidationError

class SalesReport(BaseModel):
    total_sales: int
    highest_month: str

data = {
    "total_sales": "six thousand",
    "highest_month": "March"
}

try:
    report = SalesReport(**data)
    print(report)

except ValidationError:
    print("Invalid sales data received")

print("Program continues...")
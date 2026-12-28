import json
data={
    "month" : "January",
    "sales" : 1000
}
json_data=json.dumps(data)
print(json_data)
print(type(json_data))
python_data = json.loads(json_data)

print(python_data)
print(type(python_data))
print(python_data["sales"])
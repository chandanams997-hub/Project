
import json
import urllib.request
import urllib.error

API_URL = "http://127.0.0.1:8000/predict"

with open("sample_requests.json", "r") as file:
    tickets = json.load(file)

for number, ticket in enumerate(tickets, start=1):
    data = json.dumps(ticket).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request) as response:
            result = json.loads(response.read().decode())

            print(f"\nTest {number}")
            print("Ticket:", ticket["text"])
            print("Category:", result["predicted_category"])
            print("Confidence:", result["confidence"])

    except urllib.error.HTTPError as error:
        print("HTTP Error:", error.code, error.read().decode())

    except Exception as error:
        print("Error:", str(error))

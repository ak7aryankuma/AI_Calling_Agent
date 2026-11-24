"""Live test for POST /rag/answer against running LM Studio server."""
import json
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

print("=== 1. Check GET /rag/llm-status ===")
resp = client.get("/rag/llm-status")
print(f"Status Code: {resp.status_code}")
print(json.dumps(resp.json(), indent=2))

print("\n=== 2. Check POST /rag/answer (Property Question) ===")
payload = {
    "question": "What 2-bedroom furnished apartment is available for rent in Dubai Marina, and how much is it?",
    "top_k": 3,
    "doc_type": "property"
}
resp = client.post("/rag/answer", json=payload)
print(f"Status Code: {resp.status_code}")
data = resp.json()
print(f"Question: {data.get('question')}")
print(f"Model: {data.get('model')}")
print(f"Retrieval Count: {data.get('retrieval_count')}")
print(f"Answer:\n{data.get('answer')}")
print("\nSources:")
for s in data.get("sources", []):
    print(f"  - {s.get('source')} | ID: {s.get('property_id')} | Score: {s.get('score'):.3f}")

print("\n=== 3. Check POST /rag/answer (Policy Question) ===")
payload2 = {
    "question": "How much advance notice is required to cancel a viewing appointment, and is there any fee?",
    "top_k": 2,
    "doc_type": "viewing_policy"
}
resp2 = client.post("/rag/answer", json=payload2)
print(f"Status Code: {resp2.status_code}")
data2 = resp2.json()
print(f"Question: {data2.get('question')}")
print(f"Answer:\n{data2.get('answer')}")

"""Live integration test for RAG API endpoints."""
from fastapi.testclient import TestClient
from app.main import app
import json

client = TestClient(app)

print("=== 1. Testing GET /rag/status ===")
status_resp = client.get("/rag/status")
print(f"Status Code: {status_resp.status_code}")
print(f"Response: {json.dumps(status_resp.json(), indent=2)}")

print("\n=== 2. Testing POST /rag/search (Property Query) ===")
query_payload = {
    "query": "furnished 2 bedroom apartment in Dubai Marina",
    "top_k": 2,
    "doc_type": "property"
}
resp = client.post("/rag/search", json=query_payload)
print(f"Status Code: {resp.status_code}")
data = resp.json()
print(f"Query: {data['query']}")
print(f"Total results: {data['total_results']}")
for i, item in enumerate(data["results"], 1):
    score = item["score"]
    pid = item["metadata"].get("property_id")
    loc = item["metadata"].get("location")
    snippet = item["text"][:90].replace("\n", " ")
    print(f"  [{i}] score={score:.3f} | id={pid} | loc={loc}")
    print(f"       snippet: {snippet}...")

print("\n=== 3. Testing POST /rag/search (Company Doc Query) ===")
query_payload2 = {
    "query": "what documents do I need to prepare to rent an apartment?",
    "top_k": 2,
    "doc_type": "documentation_requirements"
}
resp2 = client.post("/rag/search", json=query_payload2)
print(f"Status Code: {resp2.status_code}")
data2 = resp2.json()
print(f"Query: {data2['query']}")
print(f"Total results: {data2['total_results']}")
for i, item in enumerate(data2["results"], 1):
    score = item["score"]
    src = item["metadata"].get("source")
    snippet = item["text"][:90].replace("\n", " ")
    print(f"  [{i}] score={score:.3f} | src={src}")
    print(f"       snippet: {snippet}...")

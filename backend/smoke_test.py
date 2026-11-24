from app.rag.retriever import retrieve

print("=== Smoke test: semantic retrieval with real model ===")
print()

queries = [
    ("furnished 2 bedroom apartment for rent in Dubai Marina", "property"),
    ("what documents do I need to buy a property", None),
    ("villa with private pool for sale", "property"),
    ("how does the rental process work", None),
]

for query, doc_type in queries:
    print(f"Query: {query!r}  (filter: {doc_type})")
    results = retrieve(query, top_k=2, doc_type_filter=doc_type)
    for i, r in enumerate(results, 1):
        pid = r["metadata"].get("property_id", "n/a")
        src = r["metadata"].get("source", "n/a")
        score = r["score"]
        snippet = r["text"][:100].replace("\n", " ")
        print(f"  [{i}] score={score:.3f}  pid={pid}  src={src}")
        print(f"       {snippet}...")
    print()

print("Smoke test complete.")

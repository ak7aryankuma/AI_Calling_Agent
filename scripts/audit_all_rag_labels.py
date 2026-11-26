import json
import os

with open("backend/tests/evaluation/datasets/fresh_heldout_14_5.json", "r", encoding="utf-8") as f:
    cases = json.load(f)

rag_cases = [c for c in cases if c["category"] == "rag_grounded"]
print(f"Auditing all {len(rag_cases)} RAG cases against source docs...\n")

issues = []

for c in rag_cases:
    cid = c["id"]
    inp = c["input"]
    gold = c.get("gold_doc", "")
    facts = c.get("expected_facts", [])
    
    # Check if gold exists
    p = gold
    if not os.path.exists(p):
        p = os.path.join("backend", gold)
        
    if not os.path.exists(p):
        issues.append((cid, gold, "FILE_NOT_FOUND", facts))
        continue
        
    with open(p, "r", encoding="utf-8") as f:
        text = f.read().lower()
        
    missing_facts = [f for f in facts if f.lower() not in text]
    if missing_facts:
        issues.append((cid, gold, f"MISSING_FACTS: {missing_facts}", facts, inp))

print(f"Found {len(issues)} issues out of {len(rag_cases)} cases:")
for iss in issues:
    print(f"  Case: {iss[0]}")
    print(f"    Input: {iss[4]}")
    print(f"    Gold: {iss[1]}")
    print(f"    Issue: {iss[2]}")
    print()

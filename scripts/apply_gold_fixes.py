import json

with open("backend/tests/evaluation/datasets/fresh_heldout_14_5.json", "r", encoding="utf-8") as f:
    cases = json.load(f)

for c in cases:
    cid = c.get("id")
    if cid in ("p14_5_rag_06", "p14_5_rag_26"):
        c["gold_doc"] = "docs/documentation_requirements.md"
    elif cid in ("p14_5_rag_14", "p14_5_rag_34"):
        c["expected_facts"] = ["1,000 AED"]
    elif cid in ("p14_5_rag_15", "p14_5_rag_35"):
        c["expected_facts"] = ["2,000 AED"]
    elif cid in ("p14_5_rag_07", "p14_5_rag_27"):
        c["expected_facts"] = ["9:00 AM", "7:00 PM"]
    elif cid in ("p14_5_rag_19", "p14_5_rag_39"):
        c["expected_facts"] = ["same day", "1 day"]
        c["is_ambiguous"] = True

with open("backend/tests/evaluation/datasets/fresh_heldout_14_5.json", "w", encoding="utf-8") as f:
    json.dump(cases, f, indent=2)

print("Applied strict gold label fixes to fresh_heldout_14_5.json")

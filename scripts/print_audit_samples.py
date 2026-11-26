import json

with open("docs/eval_results/sampled_audit_raw.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for s in data["grounded_samples"]:
    print(f"CASE {s['case_id']} (idx {s['sample_index']}):")
    print(f"  Q: {s['input']}")
    print(f"  Expected facts: {s['expected_facts']}")
    print(f"  Gold doc: {s['gold_doc']}")
    print(f"  Retrieved docs: {s['retrieved_sources'][:3]}")
    print(f"  Actual response: {s['actual_response']}")
    print("-" * 60)

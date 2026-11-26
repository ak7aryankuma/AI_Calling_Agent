import json

with open("docs/eval_results/sampled_audit_raw.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for idx, s in enumerate(data["grounded_samples"]):
    print(f"[{idx+1}/30] ID: {s['case_id']}")
    print(f"  Input: {s['input']}")
    print(f"  Expected: {s['expected_facts']}")
    print(f"  Gold doc: {s['gold_doc']}")
    print(f"  Retrieved: {s['retrieved_sources'][:3]}")
    resp = s['actual_response'].replace('\n', ' ')
    print(f"  Response: {resp[:200]}")
    print()

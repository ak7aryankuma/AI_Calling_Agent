import json

with open("docs/eval_results/sampled_audit_raw.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for i in range(11, 20):
    s = data["grounded_samples"][i]
    print(f"[{i+1}] {s['case_id']}: Q={s['input']}")
    print(f"  Expected: {s['expected_facts']}")
    print(f"  Gold doc: {s['gold_doc']}")
    print(f"  Resp: {s['actual_response']}")
    print("-" * 50)

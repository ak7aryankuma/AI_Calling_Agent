import json

with open("docs/eval_results/eval_results.json", "r", encoding="utf-8") as f:
    d = json.load(f)

print("Keys in 14.3 eval_results.json:", list(d.keys()))
if "metrics" in d:
    print("Metrics keys:", list(d["metrics"].keys()))
if "failing_cases" in d:
    print("Failing cases count:", len(d["failing_cases"]))
    if d["failing_cases"]:
        print("Sample failing case:", d["failing_cases"][0])

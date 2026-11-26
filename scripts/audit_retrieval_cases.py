import json
import os
import glob

with open("docs/eval_results/sampled_audit_raw.json", "r", encoding="utf-8") as f:
    data = json.load(f)

retrieval_samples = data["retrieval_samples"]
print(f"Auditing {len(retrieval_samples)} retrieval samples...")

for idx, r in enumerate(retrieval_samples):
    cid = r["case_id"]
    gold = r["gold_doc"]
    q = r["input"]
    facts = r["expected_facts"]
    ret_sources = r["retrieved_sources"]
    
    # Check if gold document exists on disk
    gold_exists = os.path.exists(gold)
    content_snippet = ""
    if gold_exists:
        try:
            with open(gold, "r", encoding="utf-8") as f:
                c_text = f.read()
                # Find if facts are in c_text
                facts_in_doc = [fct for fct in facts if fct.lower() in c_text.lower()]
                content_snippet = f"Facts in gold doc: {facts_in_doc}/{len(facts)}"
        except Exception as e:
            content_snippet = f"Error reading: {e}"
    else:
        # Maybe in backend/data/ or docs/
        alt_path = os.path.join("backend", gold)
        if os.path.exists(alt_path):
            gold_exists = True
            with open(alt_path, "r", encoding="utf-8") as f:
                c_text = f.read()
                facts_in_doc = [fct for fct in facts if fct.lower() in c_text.lower()]
                content_snippet = f"Facts in backend/{gold}: {facts_in_doc}/{len(facts)}"
        else:
            content_snippet = f"File NOT FOUND: {gold}"

    print(f"[{idx+1}/15] {cid}:")
    print(f"  Q: {q}")
    print(f"  Gold: {gold} (exists={gold_exists}) -> {content_snippet}")
    print(f"  Retrieved top-3: {ret_sources[:3]}")
    print("-" * 50)

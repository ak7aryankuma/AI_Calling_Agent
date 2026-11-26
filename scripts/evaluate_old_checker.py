import json

def is_abstaining_response(text: str) -> bool:
    tl = text.lower()
    markers = [
        "cannot verify", "not listed", "not available in our database",
        "do not list", "cannot provide legal advice", "exclusively within the dubai",
        "do not hold property listings", "cannot verify that policy",
        "i am unable to provide", "i cannot provide", "do not feature",
        "outside our operational area", "consult a licensed legal",
        "could you please clarify your specific question",
        "could you please specify", "could you please provide more details"
    ]
    return any(m in tl for m in markers)

def old_checker(exp_facts, response):
    resp_lower = response.lower()
    atoms_supported = sum(1 for fact in exp_facts if fact.lower() in resp_lower)
    if len(exp_facts) > 0 and atoms_supported == len(exp_facts):
        return "grounded"
    elif is_abstaining_response(response):
        return "abstained"
    else:
        return "unsupported_claim"

def compute_kappa(matrix, labels):
    total = sum(sum(row) for row in matrix)
    if total == 0:
        return 0.0
    po = sum(matrix[i][i] for i in range(len(labels))) / total
    
    pe = 0.0
    for i in range(len(labels)):
        row_sum = sum(matrix[i])
        col_sum = sum(matrix[j][i] for j in range(len(labels)))
        pe += (row_sum * col_sum) / (total * total)
        
    if pe == 1.0:
        return 1.0
    kappa = (po - pe) / (1.0 - pe)
    return round(kappa, 4), round(po, 4)

def main():
    with open("docs/eval_results/manual_audit_14_5_1.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    samples = data["grounded_samples"]
    labels = ["grounded", "partially_grounded", "unsupported_claim", "abstained"]
    label_to_idx = {l: i for i, l in enumerate(labels)}
    
    # Existing checker only knows: grounded, unsupported_claim, abstained
    matrix = [[0 for _ in range(4)] for _ in range(4)]
    
    predictions = []
    root_cause_counts = {
        "format_mismatch": 0,
        "atom_extraction_errors": 0,
        "over_strict_matching": 0,
        "abstentions_counted_as_ungrounded": 0,
        "gold_label_problems": 0
    }

    for s in samples:
        cid = s["case_id"]
        exp = s["expected_facts"]
        resp = s["actual_response"]
        man_label = s["manual_label"]
        
        pred = old_checker(exp, resp)
        m_idx = label_to_idx[man_label]
        p_idx = label_to_idx[pred]
        matrix[m_idx][p_idx] += 1
        
        predictions.append({
            "case_id": cid,
            "manual": man_label,
            "old_checker": pred,
            "match": man_label == pred
        })

    print("Confusion Matrix (Rows=Manual, Cols=Old Checker):")
    print(f"{'':20} " + " ".join(f"{l[:10]:>10}" for l in labels))
    for i, l in enumerate(labels):
        row_str = " ".join(f"{matrix[i][j]:>10}" for j in range(4))
        print(f"{l:20} {row_str}")

    kappa, acc = compute_kappa(matrix, labels)
    print(f"\nObserved Agreement: {acc * 100:.2f}%")
    print(f"Cohen's Kappa: {kappa}")

    # Output detailed diagnostics per case
    print("\nDetailed breakdown of mismatches:")
    for p in predictions:
        if not p["match"]:
            print(f"  {p['case_id']}: Manual={p['manual']}, OldChecker={p['old_checker']}")

if __name__ == "__main__":
    main()

import json
import random

def main():
    random.seed(42)
    with open("backend/tests/evaluation/datasets/fresh_heldout_14_5.json", "r", encoding="utf-8") as f:
        cases = json.load(f)
    rag_cases = [c for c in cases if c["category"] == "rag_grounded"]
    
    with open("docs/eval_results/.turn_eval_cache.json", "r", encoding="utf-8") as f:
        cache = json.load(f)

    # 30 sampled grounded cases
    sample_30_indices = sorted(random.sample(range(len(rag_cases)), 30))
    sample_15_retrieval_indices = sorted(random.sample(range(len(rag_cases)), 15))

    print(f"Sample 30 indices: {sample_30_indices}")
    print(f"Sample 15 retrieval indices: {sample_15_retrieval_indices}")

    sampled_grounded = []
    for idx in sample_30_indices:
        c = rag_cases[idx]
        cid = c["id"]
        inp = c["input"]
        # Find in cache
        cache_key = f"eval_rag_{cid}___0___{inp}"
        turn_data = cache.get(cache_key)
        if not turn_data:
            # Try fuzzy match on cid
            for k, v in cache.items():
                if f"eval_rag_{cid}" in k:
                    turn_data = v
                    break
        
        resp = turn_data.get("response", "") if turn_data else "NO_RESPONSE"
        ret_docs = turn_data.get("retrieved_documents", []) if turn_data else []
        ret_sources = [d.get("metadata", {}).get("source") for d in ret_docs]
        
        sampled_grounded.append({
            "sample_index": idx,
            "case_id": cid,
            "input": inp,
            "gold_doc": c.get("gold_doc"),
            "expected_facts": c.get("expected_facts"),
            "actual_response": resp,
            "retrieved_sources": ret_sources,
            "retrieved_chunks_preview": [d.get("text", "")[:120] for d in ret_docs[:3]],
            "unsupported_evidence": turn_data.get("unsupported_evidence", False) if turn_data else False,
        })

    sampled_retrieval = []
    for idx in sample_15_retrieval_indices:
        c = rag_cases[idx]
        cid = c["id"]
        inp = c["input"]
        cache_key = f"eval_rag_{cid}___0___{inp}"
        turn_data = cache.get(cache_key)
        if not turn_data:
            for k, v in cache.items():
                if f"eval_rag_{cid}" in k:
                    turn_data = v
                    break
        ret_docs = turn_data.get("retrieved_documents", []) if turn_data else []
        ret_sources = [d.get("metadata", {}).get("source") for d in ret_docs]
        
        sampled_retrieval.append({
            "sample_index": idx,
            "case_id": cid,
            "input": inp,
            "gold_doc": c.get("gold_doc"),
            "expected_facts": c.get("expected_facts"),
            "retrieved_sources": ret_sources,
            "retrieved_chunks": [{"source": d.get("metadata", {}).get("source"), "score": d.get("score"), "text": d.get("text", "")[:150]} for d in ret_docs[:5]],
        })

    with open("docs/eval_results/sampled_audit_raw.json", "w", encoding="utf-8") as f:
        json.dump({
            "seed": 42,
            "grounded_samples": sampled_grounded,
            "retrieval_samples": sampled_retrieval
        }, f, indent=2)

    print("Wrote sampled audit raw data.")

if __name__ == "__main__":
    main()

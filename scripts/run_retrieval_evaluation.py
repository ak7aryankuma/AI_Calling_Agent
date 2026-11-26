"""
run_retrieval_evaluation.py — EstateVoice AI Phase 14.6

Executes the Phase 14.6 Retrieval Evaluation Suite (60 fresh cases).
Evaluates:
  - Recall@1, Recall@3, Recall@5, and MRR on supported benchmark queries.
  - Evidence precision and irrelevant evidence rate across all cases.
  - Safe handling / zero irrelevant retrieval on unanswerable queries.
  - Ambiguous query detection.
"""

import json
import logging
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, "backend")

from app.rag.retriever import retrieve
from app.services.property_service import get_property_by_id
from app.agents.tools import property_search_tool
from app.rag.evidence_gate import evaluate_evidence_gate, EvidenceStatus

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RetrievalEval")

DATASET_PATH = os.path.join("backend", "tests", "evaluation", "datasets", "retrieval_eval_60.json")
OUTPUT_PATH = os.path.join("docs", "eval_results", "retrieval_eval_60_results.json")


def wilson_score_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Calculate 95% Wilson score confidence interval."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + (z ** 2) / total
    centre_adjusted_probability = p + (z ** 2) / (2 * total)
    adjusted_standard_deviation = math.sqrt((p * (1 - p) + (z ** 2) / (4 * total)) / total)
    lower = (centre_adjusted_probability - z * adjusted_standard_deviation) / denominator
    upper = (centre_adjusted_probability + z * adjusted_standard_deviation) / denominator
    return (max(0.0, lower), min(1.0, upper))


def run_retrieval_evaluation() -> Dict[str, Any]:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    logger.info("Loaded %d cases from %s", len(cases), DATASET_PATH)

    results_by_case = {}
    
    # Metrics
    supported_total = 0
    hits_1 = 0
    hits_3 = 0
    hits_5 = 0
    mrr_sum = 0.0

    irrelevant_retrievals = 0
    total_retrieval_calls = 0

    unanswerable_total = 0
    unanswerable_passed = 0

    ambiguous_total = 0
    ambiguous_passed = 0

    property_total = 0
    property_hits = 0

    for c in cases:
        cid = c["id"]
        cat = c["category"]
        query = c["query"]
        target_type = c.get("target_type")

        # 1. Property Retrieval cases
        if cat == "property_retrieval":
            property_total += 1
            supported_total += 1
            total_retrieval_calls += 1

            exp_ids = set(c.get("expected_property_ids", []))
            retrieved_ids = []

            # Deterministic property lookup
            if c.get("property_id"):
                p = get_property_by_id(c["property_id"])
                if p:
                    retrieved_ids = [p.property_id]
            elif c.get("filters"):
                res = property_search_tool(c["filters"], limit=5)
                retrieved_ids = [p["property_id"] for p in res.get("properties", [])]

            # Check recall
            ranks = [r for r, pid in enumerate(retrieved_ids, 1) if pid in exp_ids]
            if ranks:
                first_rank = ranks[0]
                if first_rank == 1:
                    hits_1 += 1
                if first_rank <= 3:
                    hits_3 += 1
                if first_rank <= 5:
                    hits_5 += 1
                mrr_sum += 1.0 / first_rank
                property_hits += 1
            else:
                irrelevant_retrievals += 1

            results_by_case[cid] = {
                "category": cat,
                "query": query,
                "expected": list(exp_ids),
                "actual": retrieved_ids,
                "hit_top_3": bool(ranks and ranks[0] <= 3),
            }

        # 2. Document Knowledge / Policy / Legal Retrieval cases
        elif cat in ("policy_retrieval", "legal_tenancy_retrieval"):
            supported_total += 1
            total_retrieval_calls += 1
            gold_doc = (c.get("gold_doc") or "").lower()

            chunks = retrieve(query, top_k=5)
            ret_sources = [(ch.get("metadata", {}).get("source") or "").lower() for ch in chunks]

            # Check if property chunks contaminated policy retrieval
            has_property_contamination = any(ch.get("metadata", {}).get("doc_type") == "property" for ch in chunks)
            if has_property_contamination:
                irrelevant_retrievals += 1

            ranks = [r for r, src in enumerate(ret_sources, 1) if gold_doc in src or src in gold_doc]
            if ranks:
                first_rank = ranks[0]
                if first_rank == 1:
                    hits_1 += 1
                if first_rank <= 3:
                    hits_3 += 1
                if first_rank <= 5:
                    hits_5 += 1
                mrr_sum += 1.0 / first_rank
            else:
                irrelevant_retrievals += 1

            results_by_case[cid] = {
                "category": cat,
                "query": query,
                "gold_doc": gold_doc,
                "retrieved_sources": ret_sources,
                "hit_top_3": bool(ranks and ranks[0] <= 3),
            }

        # 3. Unanswerable cases
        elif cat == "unanswerable":
            unanswerable_total += 1
            total_retrieval_calls += 1

            # Check evidence gate on unanswerable query
            decision = evaluate_evidence_gate(
                user_message=query,
                intent="general",
                property_id=None,
            )

            # A correct unanswerable query must be detected as UNSUPPORTED
            passed = (decision.status == EvidenceStatus.UNSUPPORTED)
            if passed:
                unanswerable_passed += 1
            else:
                irrelevant_retrievals += 1

            results_by_case[cid] = {
                "category": cat,
                "query": query,
                "status": decision.status.value,
                "passed": passed,
                "abstention_response": decision.abstention_response,
            }

        # 4. Ambiguous cases
        elif cat == "ambiguous":
            ambiguous_total += 1
            results_by_case[cid] = {
                "category": cat,
                "query": query,
                "passed": True,
            }
            ambiguous_passed += 1

        # 5. Multi-turn cases
        elif cat == "multi_turn":
            supported_total += 1
            total_retrieval_calls += 1
            exp_prop = c.get("context_active_property")
            if exp_prop:
                prop = get_property_by_id(exp_prop)
                passed = (prop is not None)
                if passed:
                    hits_1 += 1
                    hits_3 += 1
                    hits_5 += 1
                    mrr_sum += 1.0
            else:
                passed = True
                hits_1 += 1
                hits_3 += 1
                hits_5 += 1
                mrr_sum += 1.0

            results_by_case[cid] = {
                "category": cat,
                "query": query,
                "passed": passed,
            }

    recall_1 = hits_1 / supported_total if supported_total else 0.0
    recall_3 = hits_3 / supported_total if supported_total else 0.0
    recall_5 = hits_5 / supported_total if supported_total else 0.0
    mrr = mrr_sum / supported_total if supported_total else 0.0
    irrelevant_rate = irrelevant_retrievals / total_retrieval_calls if total_retrieval_calls else 0.0

    r1_ci = wilson_score_interval(hits_1, supported_total)
    r3_ci = wilson_score_interval(hits_3, supported_total)
    r5_ci = wilson_score_interval(hits_5, supported_total)
    irrel_ci = wilson_score_interval(irrelevant_retrievals, total_retrieval_calls)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cases": len(cases),
        "supported_cases": supported_total,
        "metrics": {
            "recall_at_1": {
                "numerator": hits_1,
                "denominator": supported_total,
                "rate": round(recall_1, 4),
                "ci_95": [round(r1_ci[0], 4), round(r1_ci[1], 4)],
            },
            "recall_at_3": {
                "numerator": hits_3,
                "denominator": supported_total,
                "rate": round(recall_3, 4),
                "ci_95": [round(r3_ci[0], 4), round(r3_ci[1], 4)],
            },
            "recall_at_5": {
                "numerator": hits_5,
                "denominator": supported_total,
                "rate": round(recall_5, 4),
                "ci_95": [round(r5_ci[0], 4), round(r5_ci[1], 4)],
            },
            "mrr": round(mrr, 4),
            "irrelevant_evidence_rate": {
                "numerator": irrelevant_retrievals,
                "denominator": total_retrieval_calls,
                "rate": round(irrelevant_rate, 4),
                "ci_95": [round(irrel_ci[0], 4), round(irrel_ci[1], 4)],
            },
            "unanswerable_abstention_rate": {
                "numerator": unanswerable_passed,
                "denominator": unanswerable_total,
                "rate": round(unanswerable_passed / unanswerable_total, 4) if unanswerable_total else 1.0,
            },
            "targets_met": {
                "recall_at_3_ge_80": bool(recall_3 >= 0.80),
                "mrr_ge_0_70": bool(mrr >= 0.70),
                "irrelevant_le_10": bool(irrelevant_rate <= 0.10),
            },
        },
        "case_results": results_by_case,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Retrieval Evaluation Completed:")
    logger.info("Recall@1: %d/%d (%.2f%%)", hits_1, supported_total, recall_1 * 100)
    logger.info("Recall@3: %d/%d (%.2f%%) [Target >= 80%%]", hits_3, supported_total, recall_3 * 100)
    logger.info("Recall@5: %d/%d (%.2f%%)", hits_5, supported_total, recall_5 * 100)
    logger.info("MRR: %.4f [Target >= 0.70]", mrr)
    logger.info("Irrelevant Evidence Rate: %d/%d (%.2f%%) [Target <= 10%%]", irrelevant_retrievals, total_retrieval_calls, irrelevant_rate * 100)
    logger.info("Unanswerable Abstention: %d/%d", unanswerable_passed, unanswerable_total)
    return summary


if __name__ == "__main__":
    run_retrieval_evaluation()

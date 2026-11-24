"""
compare_llm_models.py — EstateVoice AI Phase 4

Model Comparison Script for Local LLMs running in LM Studio
(e.g., Qwen 2.5 VL 3B Instruct vs. Google Gemma 4 E4B).

Features:
  - Connects to LM Studio at http://127.0.0.1:1234/v1
  - Fetches available models from GET /v1/models
  - Uses the SAME retrieved context from Phase 3 RAG retriever for fair comparisons
  - Tests 5 distinct real-estate query categories:
      1. Property Availability
      2. Property Pricing
      3. Location Recommendations
      4. Rental / Buying Procedures
      5. Company Viewing Policy
  - Measures latency (seconds)
  - Checks for expected factual elements without claiming automated perfection
  - Saves full structured comparison results to data/model_comparison_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure backend root is on sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.retriever import retrieve
from app.services.llm_service import LLMConnectionError, LLMService


# ---------------------------------------------------------------------------
# Benchmark evaluation questions
# ---------------------------------------------------------------------------

EVAL_BENCHMARK = [
    {
        "id": "q1_availability",
        "category": "Property Availability",
        "question": "Is there a 2-bedroom furnished apartment available for rent in Dubai Marina? What is its ID, price, and current availability status?",
        "filter": "property",
        "expected_facts": ["EV-001", "110,000", "Dubai Marina", "available"],
    },
    {
        "id": "q2_pricing",
        "category": "Property Pricing",
        "question": "What is the asking price and key features of the luxury 4-bedroom villa in Palm Jumeirah?",
        "filter": "property",
        "expected_facts": ["18,500,000", "Palm Jumeirah", "pool", "EV-002"],
    },
    {
        "id": "q3_location",
        "category": "Location Recommendations",
        "question": "I am looking for a family-friendly townhouse community with parks and sports or cycling amenities. What options are in your database?",
        "filter": "property",
        "expected_facts": ["townhouse", "DAMAC Hills", "Town Square", "Villanova"],
    },
    {
        "id": "q4_procedure",
        "category": "Rental / Buying Procedures",
        "question": "What is the step-by-step process to rent an apartment in Dubai, and what is the role of Ejari?",
        "filter": "rental_process",
        "expected_facts": ["Ejari", "tenancy", "contract", "cheque"],
    },
    {
        "id": "q5_policy",
        "category": "Company Policies",
        "question": "What is EstateVoice Realty's cancellation policy for viewing appointments? How much advance notice is required?",
        "filter": "viewing_policy",
        "expected_facts": ["hours", "notice", "cancellation", "fee"],
    },
]


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation_for_model(
    model_id: str,
    llm_service: LLMService,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run the 5 benchmark questions against a specific model using identical RAG context.
    """
    if verbose:
        print(f"\n{'='*70}")
        print(f"  Evaluating Model: {model_id}")
        print(f"{'='*70}")

    results = []
    total_latency = 0.0

    for item in EVAL_BENCHMARK:
        qid = item["id"]
        category = item["category"]
        question = item["question"]
        doc_filter = item["filter"]
        expected_facts = item["expected_facts"]

        if verbose:
            print(f"\n[{category}] Question: {question}")

        # 1. Retrieve RAG context (deterministic)
        chunks = retrieve(question, top_k=3, doc_type_filter=doc_filter)

        # 2. Query Model & measure latency
        start_time = time.perf_counter()
        try:
            rag_output = llm_service.generate_rag_answer(
                question=question,
                retrieved_chunks=chunks,
                model=model_id,
            )
            elapsed = time.perf_counter() - start_time
            answer = rag_output["answer"]
            error = None
        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            answer = ""
            error = str(exc)

        total_latency += elapsed

        # 3. Grounding / Fact check (case-insensitive substring detection)
        facts_found = []
        facts_missing = []
        if answer:
            answer_lower = answer.lower()
            for fact in expected_facts:
                if fact.lower() in answer_lower:
                    facts_found.append(fact)
                else:
                    facts_missing.append(fact)

        fact_coverage = (
            round(len(facts_found) / len(expected_facts), 2)
            if expected_facts
            else 1.0
        )

        if verbose:
            if error:
                print(f"  ❌ Error: {error}")
            else:
                snippet = answer[:160].replace("\n", " ")
                print(f"  ⏱️  Latency: {elapsed:.2f}s | Fact coverage: {fact_coverage*100:.0f}%")
                print(f"  📝 Answer: {snippet}...")
                print(f"  🔍 Facts found: {facts_found}; Missing: {facts_missing}")

        results.append({
            "question_id": qid,
            "category": category,
            "question": question,
            "latency_seconds": round(elapsed, 3),
            "error": error,
            "answer": answer,
            "fact_coverage": fact_coverage,
            "facts_found": facts_found,
            "facts_missing": facts_missing,
            "retrieved_chunk_count": len(chunks),
        })

    avg_latency = round(total_latency / len(EVAL_BENCHMARK), 2)
    avg_coverage = round(
        sum(r["fact_coverage"] for r in results if not r["error"]) / max(1, len([r for r in results if not r["error"]])),
        2
    )

    return {
        "model_id": model_id,
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_questions": len(EVAL_BENCHMARK),
        "average_latency_seconds": avg_latency,
        "average_fact_coverage": avg_coverage,
        "items": results,
    }


# ---------------------------------------------------------------------------
# Main CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare local LLM models in LM Studio on EstateVoice AI RAG tasks."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Specific model ID to evaluate. If omitted, prompts to select from LM Studio.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "data" / "model_comparison_results.json"),
        help="Path to save the comparison JSON output.",
    )
    args = parser.parse_args()

    llm_service = LLMService()
    health = llm_service.check_health()

    if not health["connected"]:
        print("\n❌ Error: Cannot connect to LM Studio at", health["base_url"])
        print(f"   Reason: {health['error']}")
        print("\nPlease ensure LM Studio is open and the local server is started (port 1234).")
        sys.exit(1)

    available_models = health["available_models"]
    print(f"\n✅ Connected to LM Studio at {health['base_url']}")
    print(f"Available models registered in LM Studio: {available_models}")

    # Determine models to evaluate
    if args.model:
        models_to_test = [args.model]
    else:
        # Default to configured model if present, or all available chat models
        chat_models = [m for m in available_models if "embed" not in m.lower()]
        if not chat_models:
            print("No chat models found in LM Studio!")
            sys.exit(1)
        models_to_test = chat_models

    all_evaluations: Dict[str, Any] = {}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing comparison file if present so results accumulate
    if output_path.exists():
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                all_evaluations = json.load(f)
        except Exception:
            all_evaluations = {}

    for model_id in models_to_test:
        eval_data = run_evaluation_for_model(model_id, llm_service, verbose=True)
        all_evaluations[model_id] = eval_data

    # Save to JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_evaluations, f, indent=2)

    print(f"\n{'='*70}")
    print(f"🎉 Evaluation completed! Results saved to:\n   {output_path}")
    print(f"{'='*70}\n")
    print(f"{'Model':<30} | {'Avg Latency':<12} | {'Fact Coverage'}")
    print("-" * 60)
    for mid, res in all_evaluations.items():
        lat = f"{res.get('average_latency_seconds', 0):.2f}s"
        cov = f"{res.get('average_fact_coverage', 0)*100:.0f}%"
        print(f"{mid:<30} | {lat:<12} | {cov}")
    print("-" * 60)


if __name__ == "__main__":
    main()

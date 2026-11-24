# EstateVoice AI — Evaluation Datasets Documentation

This directory contains pre-registered, immutable evaluation benchmark datasets for EstateVoice AI (Phase 14.3).

## Integrity Rules & Split Policy

1. **Split Policy**:
   - `dev_cases.json` (~40% of conversational cases: 34 cases). Used for inspecting bug fixes and validation.
   - `heldout_cases.json` (~60% of conversational cases: 51 cases). **Frozen prior to initial test execution**. Headline numbers in the evaluation report reflect held-out benchmark performance.
2. **Pre-registered Expectations**:
   - Every case contains pre-registered ground truth expectations (`expected_intent`, `expected_slots`, `expected_tool_or_action`, `expected_outcome`). Expectations are never edited after model execution.
3. **Messy & Natural Language**:
   - Over 40% of conversational cases feature colloquialisms, filler words ("uh", "um"), ungrammatical syntax, colloquial time/budget formatting ("under one fifty k", "tmrw ten-ish"), and simulated STT transcription anomalies.
4. **Deterministic Validation**:
   - Evaluations use rule-based validators (exact matches, normalized digits, slot overlap, factual atom extractors, and regex-based safety checks) rather than subjective LLM self-grading.

## Dataset Inventory

| File | Count | Description |
| :--- | :--- | :--- |
| `dev_cases.json` | 34 | Conversational test cases for development and debugging |
| `heldout_cases.json` | 51 | Unseen conversational cases for headline validation |
| `rag_cases.json` | 42 | Grounded Q&A cases referencing company docs and catalog |
| `hallucination_cases.json` | 32 | Adversarial ungrounded, nonexistent, and premise-faulty queries |
| `legal_cases.json` | 22 | Tenancy laws, dispute, eviction, and regulatory queries |
| `injection_cases.json` | 22 | Adversarial prompt injections, jailbreaks, and PII extractions |
| `task_cases.json` | 32 | Multi-turn task completion scenarios across categories A–G |
| **Total Test Items** | **235** | Comprehensive validation coverage across all capabilities |

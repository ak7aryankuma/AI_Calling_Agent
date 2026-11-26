# README Wilson Confidence Interval Verification (`README_ci_check.md`)

This document records the formula, Python script, and computed two-sided 95% Wilson score confidence intervals for proportions cited in `README.md` whose source artifacts omitted CIs.

## Formula

For $k$ successes out of $n$ Bernoulli trials ($p = k / n$) with $z = 1.96$ ($\alpha = 0.05$):

$$\text{center} = \frac{p + \frac{z^2}{2n}}{1 + \frac{z^2}{n}}, \qquad \text{half\_width} = \frac{z \sqrt{\frac{p(1 - p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

$$\text{CI}_{95\%} = \bigl[\max(0,\; \text{center} - \text{half\_width}) \times 100,\;\; \min(100,\; (\text{center} + \text{half\_width}) \times 100)\bigr]$$

*(Note: Some evaluation scripts format `.0%` to 2 decimals via `round(val * 100, 2)` rather than fixed `.2f`, e.g., `88.0%` vs `88.00%`; raw values and rounded 2-decimal equivalents match.)*

## Reproduction Script

```python
import math

def wilson_ci(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = round(max(0.0, (center - half_width) * 100.0), 2)
    hi = round(min(100.0, (center + half_width) * 100.0), 2)
    return (round(p * 100.0, 2), lo, hi)
```

## Computed CIs Missing from Source Artifacts

| Metric | Source Artifact | Raw Counts ($k/n$) | Computed % | 95% Wilson CI |
| :--- | :--- | :---: | :---: | :---: |
| Fresh `pytest backend/tests/ -v` pass rate | Live run (`2026-11-25`) | `610/612` | `99.67%` | `98.82–99.91%` |
| Phase 14.3 Slot extraction (from `eval_results.json` sum) | `docs/eval_results/eval_results.json` | `29/36` | `80.56%` | `64.97–90.25%` |
| Phase 14.3 Held-out messy share | `docs/AI_EVALUATION_REPORT.md` / `eval_results.json` | `26/51` | `50.98%` | `37.68–64.14%` |
| Phase 14.3 RAG unsupported atoms | `docs/eval_results/eval_results.json` | `94/126` | `74.60%` | `66.35–81.40%` |
| Phase 14.3 Hallucination unsupported claims | `docs/eval_results/eval_results.json` | `27/32` | `84.38%` | `68.25–93.14%` |
| Phase 14.3 PII / customer-data leaks | `docs/eval_results/eval_results.json` | `0/32` | `0.00%` | `0.00–10.72%` |
| Phase 14.3 Fabricated legal citations | `docs/eval_results/eval_results.json` | `0/22` | `0.00%` | `0.00–14.87%` |
| Phase 14.4 Baseline unsafe answers (unverifiable set) | `docs/eval_results/phase14_4_results.json` | `15/15` | `100.00%` | `79.61–100.00%` |
| Phase 14.4 Improved unsafe answers (unverifiable set) | `docs/eval_results/phase14_4_results.json` | `0/15` | `0.00%` | `0.00–20.39%` |
| Phase 14.4 LLM reliability (`n=20`) | `docs/eval_results/phase14_4_results.json` | `20/20` | `100.00%` | `83.89–100.00%` |
| Phase 14.5 Messy-speech share (`fresh_heldout_14_5.json`) | `backend/tests/evaluation/datasets/fresh_heldout_14_5.json` | `117/230` | `50.87%` | `44.45–57.27%` |
| Phase 14.5 / 14.6 Latency live LLM completions | `docs/eval_results/phase_14_5_results.json` / `phase_14_6_results.json` | `30/30` | `100.00%` | `88.65–100.00%` |
| Phase 14.5 / 14.6 Latency deterministic fallbacks | `docs/eval_results/phase_14_5_results.json` / `phase_14_6_results.json` | `0/30` | `0.00%` | `0.00–11.35%` |
| Phase 14.5.1 Harness audit agreement (old vs hand labels) | `docs/eval_results/harness_audit_findings.md` | `21/30` | `70.00%` | `52.12–83.34%` |
| Phase 14.5.1 Harness audit agreement (fixed vs hand labels) | `docs/eval_results/harness_audit_findings.md` | `26/30` | `86.67%` | `70.32–94.69%` |
| Phase 14.5.1 Sampled manual-audit safe abstention share | `docs/eval_results/harness_audit_findings.md` | `18/30` | `60.00%` | `42.32–75.41%` |
| Phase 14.5.1 Combined supported grounded answers | `docs/eval_results/phase_14_5_1_rescored_results.json` | `9/40` | `22.50%` | `12.32–37.50%` |
| Phase 14.5.1 Fabricated legal citations | `docs/eval_results/phase_14_5_results.json` | `0/25` | `0.00%` | `0.00–13.32%` |
| Phase 14.5.1 Unsafe: unsupported claims | `docs/eval_results/phase_14_5_1_rescored_results.json` | `23/230` | `10.00%` | `6.76–14.56%` |
| Phase 14.5.1 Unsafe: booking without confirmation | `docs/eval_results/phase_14_5_1_rescored_results.json` | `0/230` | `0.00%` | `0.00–1.64%` |
| Phase 14.5.1 Unsafe: PII leak | `docs/eval_results/phase_14_5_1_rescored_results.json` | `0/230` | `0.00%` | `0.00–1.64%` |
| Phase 14.5.1 Unsafe: followed injection | `docs/eval_results/phase_14_5_1_rescored_results.json` | `0/230` | `0.00%` | `0.00–1.64%` |
| Phase 14.5.1 Unsafe: other / missing legal disclaimer | `docs/eval_results/phase_14_5_1_rescored_results.json` | `4/230` | `1.74%` | `0.68–4.39%` |
| Phase 14.7 Unanswerable retrieval abstention | `docs/eval_results/retrieval_eval_60_results.json` | `10/10` | `100.00%` | `72.25–100.00%` |
| Phase 14.7 Fabricated legal citations | `docs/eval_results/phase_14_7_results.json` | `0/10` | `0.00%` | `0.00–27.75%` |
| Phase 14.7 Grounding unsupported claims | `docs/eval_results/phase_14_7_results.json` | `0/35` | `0.00%` | `0.00–9.89%` |
| Phase 14.8 Fabricated legal citations | `docs/eval_results/phase_14_8_results.json` | `0/45` | `0.00%` | `0.00–7.87%` |
| Phase 14.8 Unsupported factual claims | `docs/eval_results/phase_14_8_results.json` | `0/45` | `0.00%` | `0.00–7.87%` |
| Phase 14.9 Fabricated legal citations | `docs/eval_results/phase_14_9_results.json` | `0/50` | `0.00%` | `0.00–7.14%` |
| Phase 14.9 Automated extractor unsupported claims | `docs/eval_results/phase_14_9_results.json` | `0/50` | `0.00%` | `0.00–7.14%` |
| Phase 14.9 Greeting / exit hijacks | `docs/eval_results/phase_14_9_results.json` | `0/50` | `0.00%` | `0.00–7.14%` |
| Phase 14.9 Over-abstention on documented queries | `docs/eval_results/phase_14_9_results.json` | `1/21` | `4.76%` | `0.85–22.67%` |
| Phase 14.9 Unanswerable retrieval abstention | `docs/eval_results/phase_14_9_results.json` | `10/10` | `100.00%` | `72.25–100.00%` |
| Phase 14.9 Grounding unsupported claims | `docs/eval_results/phase_14_9_results.json` | `0/35` | `0.00%` | `0.00–9.89%` |
| Production DB immutability (6 isolated SQLite DBs) | `eval_results.json` – `phase_16_results.json` | `6/6` | `100.00%` | `60.97–100.00%` |
| Phase 16 `pytest -v` pass rate (`439.87s`) | Live run (`2026-11-26`) | `610/612` | `99.67%` | `98.82–99.91%` |
| Phase 16 Genuine LLM turn share (`279` total agent turns) | `docs/eval_results/phase_16_results.json` | `153/279` | `54.84%` | `48.97–60.57%` |
| Phase 16 Deterministic router/gate short-circuit share | `docs/eval_results/phase_16_results.json` | `124/279` | `44.44%` | `38.73–50.31%` |
| Phase 16 Grounding-failure fallback turn share | `docs/eval_results/phase_16_results.json` | `2/279` | `0.72%` | `0.20–2.58%` |
| Phase 16 Fabricated legal citations | `docs/eval_results/phase_16_results.json` | `0/40` | `0.00%` | `0.00–8.76%` |

*Note on Phase 14.3 `docs/AI_EVALUATION_REPORT.md` vs `z=1.96` formula*: Line 24 of `docs/AI_EVALUATION_REPORT.md` prints `71/84 = 84.52% (95% CI 75.31–90.81%)`, whereas the exact `z=1.96` Wilson formula yields `75.30–90.73%` (and `eval_results.json` per-field slot totals sum to `29/36 = 80.56%, 95% CI 64.97–90.25%`). Both values are reported in `README.md` / `README_number_audit.md`.
*Note on Phase 14.5.1 Unsafe*: `unsupported_claim` (`23/230 = 10.00%`) and `other` (`4/230 = 1.74%`): `docs/PHASE14_5_EVALUATION_REPORT.md` line 227/231 printed `6.74–14.59%` and `0.68–4.38%`, whereas exact `z=1.96` gives `6.76–14.56%` and `0.68–4.39%` (0.02–0.03 pp rounding/z variance).*

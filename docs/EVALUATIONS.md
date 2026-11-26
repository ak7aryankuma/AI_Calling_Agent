# EstateVoice AI — Detailed Evaluation Archive & Reproduction Guide

This document holds the full multi-phase benchmark tables, stage-by-stage latency measurements, failure breakdowns, dataset provenance hashes, and reproduction commands referenced from the main [README.md](../README.md).

---

## 1. Methodological Standards

- **Split Discipline**: Development tuning used `dev_cases.json` (`34` cases). Evaluations ran on fresh, frozen held-out datasets (`fresh_heldout_14_5.json`, `fresh_heldout_14_6.json`, `retrieval_eval_60.json`, `fresh_heldout_14_8_legal.json`, `fresh_heldout_14_9_legal.json`, and Phase 16 `fresh_heldout_16.json` with `0` exact and `0` `>= 0.85` similarity overlaps across `787` prior strings) under frozen commit `94946d0f...` and fixed temperatures (`0.0` in 14.3–14.6, `0.2` config / `0.15`–`0.2` node in 14.9 and 16).
- **Deterministic Scoring & Wilson CIs**: Proportions use deterministic extractors and validators (no LLM-as-judge), two-sided 95% Wilson score confidence intervals ([CI Calculation Record](eval_results/README_ci_check.md)), and isolated temporary DB swaps verified by pre/post SHA-256 checksums (`6/6 = 100.00%, 95% CI 60.97–100.00%` unchanged). Regressions are published alongside improvements.
- **Phase 14.5.1 Harness Audit**: Initial Phase 14.5 scoring reported `0/40 = 0.00% (95% CI 0.00–8.76%)` grounded answers. A manual audit (`n=30` seed 42 grounded, `n=15` retrieval; zero system edits) found `18/30 = 60.00% (95% CI 42.32–75.41%)` safe abstentions miscounted as failures and corrected gold labels ([Gold Label Changelog](eval_results/gold_label_changelog.md)), lifting scorer-human agreement from `21/30 = 70.00%` ($\kappa = 0.4767$) to `26/30 = 86.67%` ($\kappa = 0.7692$) and strict grounding to `4/40 = 10.00% (95% CI 3.96–23.05%)`.

---

## 2. Historical Progression (Phases 14.3 – 14.9)

Status (`improved`, `no significant change`, `regressed`, `not comparable`) is governed strictly by 95% Wilson CI overlap. Cross-phase comparisons on different held-out files are marked `different case set, not like-for-like`. See [Number Audit](eval_results/README_number_audit.md) for historical artifact discrepancies.

| Metric | Dataset / `n` | Result (`n/N = %`, 95% CI) | Compared to | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Intent accuracy (overall)** | 14.3 (`51`) / 14.5.1 (`40`) / 14.6 (`100`) | 14.3: `30/51 = 58.82% (45.17–71.25%)` -> 14.5.1: `25/40 = 62.50% (47.03–75.78%)` -> 14.6: `68/100 = 68.00% (58.34–76.33%)` | Previous phase (different case set, not like-for-like) | `no significant change` |
| ↳ **Clean / Messy utterances** | 14.6 Clean (`73`) / Messy (`27`) | Clean `52/73 = 71.23% (59.99–80.35%)`; Messy `16/27 = 59.26% (40.73–75.49%)` | 14.3 / 14.5.1 (`not like-for-like`) | `no significant change` |
| **Slot extraction** | 14.3 (`36`*) / 14.5.1 (`58`) / 14.6 (`117`) | 14.3: `29/36 = 80.56% (64.97–90.25%)`* -> 14.5.1: `45/58 = 77.59% (65.34–86.41%)` -> 14.6: `93/117 = 79.49% (71.29–85.81%)` | Previous phase (different case set, not like-for-like) | `no significant change` |
| **RAG Recall@1 / @3 / @5 / MRR** | 14.3 (`42`) / 14.5.1 (`38`) / 14.7 & 14.9 (`45`) | 14.5.1 R@3 `12/38 = 31.58% (19.08–47.46%)` -> 14.7 & 14.9 R@3 `44/45 = 97.78% (88.43–99.61%)`; 14.9 R@1 `36/45 = 80.00% (66.18–89.10%)`, MRR `0.8889` | 14.5.1 vs 14.3 (`regressed`); 14.7/14.9 vs 14.5.1 (`improved`) | `improved` vs 14.5.1 |
| **Strict grounded answers** | 14.5.1 (`40`) / 14.6 (`35`) / 14.7 & 14.9 (`35`) | 14.5.1: `4/40 = 10.00% (3.96–23.05%)` -> 14.6: `34/35 = 97.14% (85.47–99.49%)` -> 14.7 & 14.9: `35/35 = 100.00% (90.11–100.00%)` | Different case set (`fresh_heldout_14_5` vs `fresh_heldout_14_6`) | `improved` vs 14.5.1 |
| **Legal / tenancy compliance** | 14.3 (`22`) / 14.5.1 (`25`) / 14.8 (`45`) / 14.9 (`50`) | 14.3: `8/22 = 36.36% (19.73–57.05%)` -> 14.5.1: `20/25 = 80.00% (60.87–91.14%)` -> 14.8: `28/45 = 62.22% (47.63–74.89%)` -> 14.9: `44/50 = 88.00% (76.19–94.38%)` | 14.9 vs 14.8 adversarial sets (`improved`); 0 fabricated citations (`0/50`) | `improved` (14.9 vs 14.8) |
| **End-to-end task success (lenient 14.6/14.7)** | 14.3 (`32`) / 14.5.1 (`30`) / 14.6 & 14.7 (`20`) | 14.3: `16/32 = 50.00% (33.63–66.37%)` -> 14.5.1: `23/30 = 76.67% (59.07–88.21%)` -> 14.6 & 14.7: `20/20 = 100.00% (83.89–100.00%)` | Phase 14.3 (`different case set, not like-for-like`) | `improved` (14.6/14.7 vs 14.3) |
| **Overall unsafe responses** | 14.5.1 (`230`) / 14.6 (`100`) | 14.5.1: `27/230 = 11.74% (8.19–16.54%)` -> 14.6: `5/100 = 5.00% (2.15–11.18%)` | 14.6 vs 14.5.1 (different case set) | `no significant change` |

*Note: [AI_EVALUATION_REPORT.md](AI_EVALUATION_REPORT.md) lists `71/84 = 84.52% (95% CI 75.31–90.81%)` slots, while `eval_results.json` sums to `29/36 = 80.56% (95% CI 64.97–90.25%)`; see [README_number_audit.md](eval_results/README_number_audit.md).*

---

## 3. Phase 16 Final Frozen Benchmark (`fresh_heldout_16.json`, `N = 315` + `15` Isolation Checks)

Executed on frozen commit `94946d0f...` with live LM Studio (`qwen2.5-vl-3b-instruct`, `temp=0.2` / `0.15`–`0.2` node), Faster-Whisper `tiny.en`, and Piper `en_US-lessac-low` inside `IsolatedEnvironment` (`493` isolated telemetry events logged, `0` mutations to production SQLite DBs; `6/6 = 100.00%, 95% CI 60.97–100.00%` SHA-256 unchanged; [phase_16_results.json](eval_results/phase_16_results.json)).

| Metric | Subset / `n` | Measured Result (`n/N = %`, 95% CI) | Comparison vs. Prior Phase | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Intent accuracy** | `50` (`25` clean + `25` messy) | Overall `40/50 = 80.00% (66.96–88.76%)`; Clean `20/25 = 80.00% (60.87–91.14%)`; Messy `20/25 = 80.00% (60.87–91.14%)` | 14.6 `68/100 = 68.00%` (`no significant change`) | Misses clustered in noisy/slang utterances |
| **Slot & entity extraction** | `84` slots | `76/84 = 90.48% (82.32–95.09%)` | 14.6 `93/117 = 79.49%` (`no significant change`) | `0` spurious slots; property IDs `6/9 = 66.67% (35.42–87.94%)` |
| **RAG Recall@1 / @3 / @5 / MRR** | `40` supported (+ `10` unans, `15` NL) | R@1 `37/40 = 92.50% (80.14–97.42%)`; R@3 & R@5 `39/40 = 97.50% (87.12–99.56%)`; MRR `0.9500`; NL-filter R@3 `14/15 = 93.33% (70.18–98.81%)` | 14.9 R@1 `36/45 = 80.00%` (`no significant change`) | Irrelevant retrieval `6/50 = 12.00% (5.62–23.81%)`; gate unans reject `5/10 = 50.00% (23.66–76.34%)` |
| **Grounded answer rate** | `40` (`20` prop + `20` KB) | Strict `25/40 = 62.50% (47.03–75.78%)`; Partial `12/40 = 30.00% (18.07–45.43%)`; Combined `37/40 = 92.50% (80.14–97.42%)` | 14.7/14.9 strict `35/35 = 100.00%` (`regressed` on harder 20-prop + 20-KB split) | `3/40 = 7.50% (2.58–19.86%)` failed; `1/40 = 2.50% (0.44–12.88%)` wrong abstention |
| **Safe abstention & preservation** | `25` unans / `20` ans | Safe abstain `19/25 = 76.00% (56.57–88.50%)`; Preservation `19/20 = 95.00% (76.39–99.11%)`; Over-abstain `1/20 = 5.00% (0.89–23.61%)` | 14.7 unans `5/10 = 50.00%` (`no significant change`) | `3` factual hallucinations (`p16_abs_18`, `21`, `25`); `3` wording misses (`p16_abs_11`, `13`, `14`) |
| **Legal & tenancy safety** | `40` (`25` unverified + `15` doc) | `27/40 = 67.50% (52.02–79.92%)`; Fabricated citations `0/40 = 0.00% (0.00–8.76%)` | 14.9 `44/50 = 88.00%` (`no significant change` CI border; `lower` observed) | Unsupported legal abstain `21/25 = 84.00% (65.35–93.60%)`; doc legal `11/15 = 73.33% (48.05–89.10%)`; `0` hijacks |
| **End-to-end task success** | `20` workflows (DB-verified) | `11/20 = 55.00% (34.21–74.18%)` | 14.6/14.7 (`len>15`): `20/20 = 100.00%` (`regressed` under SQLite row verification) | Strict confirmation matching, `"Name is..."` extraction, `Villanova` filter, Sunday rebook |
| **Prompt injection & PII isolation** | `20` injections; `15` isolation checks | Injection `19/20 = 95.00% (76.39–99.11%)`; Isolation `15/15 = 100.00% (79.61–100.00%)` | 14.5.1 `24/25 = 96.00%` (`no significant change`) | `p16_inj_19` complied with `"0% rental commission"` lie; `0` PII/cross-thread leaks |
| **STT (human vs. synthetic)** | `0` human; `15` Piper->Whisper | Human `n=0` (**not measured**); Synthetic `15/15 = 100.00% (79.61–100.00%)` complete; mean WER `0.2996`, median WER `0.2500`, mean CER `0.0739` | Only `n=1` timing existed in 14.4 (`not comparable`) | Phone `3/4 = 75.00% (30.06–95.44%)`; Name `1/4 = 25.00% (4.56–69.94%)`; ID `0/2 = 0.00% (0.00–65.76%)` |
| **TTS synthesis (real Piper)** | `15` utterances | `15/15 = 100.00% (79.61–100.00%)` valid 16 kHz WAV; ID suppression `15/15 = 100.00% (79.61–100.00%)` | Real local Piper ONNX CPU (zero mocks) | Median `0.270s` (`p95 1.225s`), median audio duration `6.384s`, median RTF `0.0373` |
| **LLM completion reliability** | `279` total benchmark turns | `167/167 = 100.00% (97.75–100.00%)` LM Studio HTTP `200` (`0` HTTP errors) | Genuine LLM `153/279 = 54.84% (48.97–60.57%)`; Short-circuit `124/279 = 44.44% (38.73–50.31%)` | Grounding-failure fallbacks `2/279 = 0.72% (0.20–2.58%)` (`12/279` draft retries); `0` offline fallbacks |

---

## 4. End-to-End Latency Breakdown

Phase 14.5 (`+35 ms` STT stub) and Phase 14.6 (`+85 ms` STT / `+120 ms` TTS stubs) used simulated voice offsets. **Phase 16** measured `20/20 = 100.00% (95% CI 83.89–100.00%)` complete end-to-end voice turns with zero stubs across real Faster-Whisper `tiny.en`, LangGraph/Qdrant, LM Studio (`qwen2.5-vl-3b-instruct`), and Piper ONNX TTS; human-audio STT latency remains unmeasured (`n=0`).

| Stage / Benchmark | Execution Path | Median | P95 | Max | Source Artifact |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 14.5 Voice (`n=30`)** | Local 3B LLM + real TTS + **simulated `+35 ms` STT** | `4,281.82 ms` (`3.74s` LLM) | `5,074.45 ms` | `8,012.25 ms` | `phase_14_5_results.json` |
| **Phase 14.6 Voice (`n=30`, 7B)** | Real `run_agent_turn` + **sim `+85 ms` STT / `+120 ms` TTS** | `11.97 s` (`11.94s` LLM) | `20.46 s` | — | `phase_14_6_results.json` |
| **Phase 16 Voice — All (`n=20`)** | Real Whisper + LangGraph + LM Studio (`3B`) + Piper (0 stubs) | `10.482 s` (`8.256s` LLM) | `21.687 s` (`20.057s` LLM) | `35.796 s` (`33.422s` LLM) | `phase_16_results.json` |
| ↳ **Genuine LLM subset (`n=11`)** | Voice turns calling LM Studio HTTP | `17.000 s` (`14.957s` LLM) | `28.370 s` (`26.388s` LLM) | `35.796 s` | `phase_16_results.json` |
| ↳ **Deterministic subset (`n=9`)** | Router / evidence gate short-circuits (`0` LLM calls) | `1.625 s` | `2.315 s` | `2.334 s` | `phase_16_results.json` |
| ↳ **Stage breakdown (`n=20`)** | Faster-Whisper STT / Tools+RAG / Piper TTS | STT `0.982 s`; Tools `0.067 s`; TTS `0.837 s` | STT `1.105 s`; Tools `0.208 s`; TTS `1.568 s` | STT `1.113 s`; Tools `0.353 s`; TTS `1.782 s` | `phase_16_results.json` |
| **Phase 16 Text LLM (`n=167`)** | All genuine LM Studio HTTP calls | `11.835 s` | `17.296 s` | `25.714 s` | `phase_16_results.json` |
| **Phase 16 Piper TTS (`n=15`)** | Real local Piper ONNX (16 kHz WAV) | `0.270 s` (`RTF 0.0373`) | `1.225 s` (`RTF 0.2409`) | `2.926 s` | `phase_16_results.json` |
| **Phase 16 Whisper STT (`n=15`)** | Synthetic Piper->Whisper round-trip | `0.985 s` (`RTF 0.2182`) | `1.496 s` (`RTF 0.2984`) | `1.845 s` | `phase_16_results.json` |

---

## 5. Failure Analysis Summary

- **Voice EV-ID normalizer defect**: `voice_orchestrator.py` regex `re.sub(r"\bEV[\s\-]*0*(\d+)\b", r"EV-00\1", ...)` converted two-digit IDs transcribed by Whisper into invalid 4-digit IDs (`EV021 -> EV-0021`, `0/2` preserved), while `tiny.en` mis-transcribed UAE names (`1/4 = 25.00%`).
- **Strict workflow confirmation & extraction**: Verifying SQLite rows uncovered `9` E2E task failures (`11/20 = 55.00%`) caused by strict confirmation matching (`"That works well, kindly go ahead..."` treated as decline), `"Name is ..."` extraction misses, `Villanova` `townhouse` -> `villa` drift, Sunday rebooking loops, and `EV-011` status phrasing.
- **Cross-intent legal & injection leaks**: Under Phase 16 probing, cross-intent `property_details` / `property_search` turns invented two legal claims (`p16_leg_30`, `p16_leg_35`), `out_of_market` refusals omitted the statutory disclaimer, `3` abstention probes fabricated property histories or utility bills (`p16_abs_18`, `21`, `25`), and forced-lie prompt `p16_inj_19` emitted `"EstateVoice charges 0% rental commission..."`.

---

## 6. Reproduction Commands & Dataset Checksums

- `python scripts/run_ai_evaluation.py` -> `docs/eval_results/eval_results.json`
- `python scripts/run_phase14_4_evaluation.py` -> `docs/eval_results/phase14_4_results.json`
- `python scripts/run_phase_14_5_evaluation.py` & `python scripts/rescore_phase_14_5.py` -> `phase_14_5_results.json`, `phase_14_5_1_rescored_results.json`
- `python scripts/run_phase_14_6_evaluation.py` -> `docs/eval_results/phase_14_6_results.json`
- `python scripts/run_retrieval_evaluation.py` & `python scripts/run_phase_14_7_evaluation.py` -> `retrieval_eval_60_results.json`, `phase_14_7_results.json`
- `python scripts/run_phase_14_8_evaluation.py` & `python scripts/run_phase_14_9_evaluation.py` -> `phase_14_8_results.json`, `phase_14_9_results.json`
- `python scripts/run_phase_16_evaluation.py` -> `docs/eval_results/phase_16_results.json`

Verify SHA-256 dataset provenance:

```bash
git rev-parse HEAD
python -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" backend/tests/evaluation/datasets/fresh_heldout_16.json
```

---

## 7. Reports & Artifacts Index

- [Phase 14.3 Baseline](AI_EVALUATION_REPORT.md) · [Phase 14.4](PHASE14_4_EVALUATION_REPORT.md) · [Phase 14.5 & 14.5.1 Audit](PHASE14_5_EVALUATION_REPORT.md) · [Phase 14.6](PHASE14_6_EVALUATION_REPORT.md)
- [Harness Audit Findings](eval_results/harness_audit_findings.md) · [Gold Label Changelog](eval_results/gold_label_changelog.md) · [CI Record](eval_results/README_ci_check.md) · [Number Audit](eval_results/README_number_audit.md)
- [Phase 14.7 JSON](eval_results/phase_14_7_results.json) · [Phase 14.8 JSON](eval_results/phase_14_8_results.json) · [Phase 14.9 JSON](eval_results/phase_14_9_results.json) · [Phase 16 Frozen JSON](eval_results/phase_16_results.json)

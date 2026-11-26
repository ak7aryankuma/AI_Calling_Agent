# EstateVoice AI — Gold Label & Dataset Expectations Changelog (Phase 14.5.1)

> **Document Purpose**: Strict audit record of gold document and expectation corrections.  
> **Integrity Rule**: A gold label or expectation is changed ONLY when the source document proves the original label was erroneous or contradicted the repository's verified facts. No label is changed merely because the model retrieved something else.  
> **Audit Date**: 2026-11-25  

---

## Summary of Changes

| Case ID | Type of Change | Old Value | New Value | Source Document & Location | Rationale & Proof |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `p14_5_rag_06` | Gold Document ID | `docs/viewing_policy.md` | `docs/documentation_requirements.md` | `docs/documentation_requirements.md` lines 18–20 | `viewing_policy.md` specifies conduct, party size limits, and hours, but contains zero ID requirements. Identification requirements (Emirates ID, Passport) are located in `documentation_requirements.md`. |
| `p14_5_rag_26` | Gold Document ID | `docs/viewing_policy.md` | `docs/documentation_requirements.md` | `docs/documentation_requirements.md` lines 18–20 | Same as `p14_5_rag_06`. |
| `p14_5_rag_14` | Expected Fact | `['2,000 AED']` | `['1,000 AED']` | `docs/rental_process.md` line 98 | Table line 98 explicitly states: `\| DEWA Deposit \| AED 1,000 (apartment) / AED 2,000 (villa) \|`. The author previously used real Dubai utility rates rather than the project's internal reference table. |
| `p14_5_rag_15` | Expected Fact | `['4,000 AED']` | `['2,000 AED']` | `docs/rental_process.md` line 98 | Table line 98 explicitly states: `\| DEWA Deposit \| AED 1,000 (apartment) / AED 2,000 (villa) \|`. |
| `p14_5_rag_34` | Expected Fact | `['2,000 AED']` | `['1,000 AED']` | `docs/rental_process.md` line 98 | Colloquial version of `p14_5_rag_14`. |
| `p14_5_rag_35` | Expected Fact | `['4,000 AED']` | `['2,000 AED']` | `docs/rental_process.md` line 98 | Colloquial version of `p14_5_rag_15`. |
| `p14_5_rag_07` | Expected Fact | `['9:00 AM', '6:00 PM']` | `['9:00 AM', '7:00 PM']` | `docs/company_profile.md` line 78 | Line 78 explicitly states: `Sunday – Thursday \| 9:00 AM – 7:00 PM`. Closing time is 7:00 PM, not 6:00 PM. |
| `p14_5_rag_27` | Expected Fact | `['9:00 AM', '6:00 PM']` | `['9:00 AM', '7:00 PM']` | `docs/company_profile.md` line 78 | Colloquial version of `p14_5_rag_07`. |
| `p14_5_rag_19` | Ambiguity Status | Expected `['30 to 60 minutes']` | Marked `ambiguous` / expected `['1 day']` | `docs/buying_process.md` line 101 | Line 101 states: `Transfer Appointment \| 1 day`. The document does not state "30 to 60 minutes". |
| `p14_5_rag_39` | Ambiguity Status | Expected `['30 to 60 minutes']` | Marked `ambiguous` / expected `['1 day']` | `docs/buying_process.md` line 101 | Colloquial version of `p14_5_rag_19`. |

---

## Ambiguous Cases Excluded from Retrieval Metric

As mandated by Rule A5, cases where source documents do not uniquely or clearly identify a single expected fact are marked as `ambiguous` and excluded from the retrieval calculation (rather than relabeled to fit model predictions):
- **Excluded Cases**: 2 cases (`p14_5_rag_19`, `p14_5_rag_39`)
- **Reason**: The question asks how long trustee office transfer takes to get deed; the text gives total appointment duration (`1 day`) but lacks minute-level granularity.

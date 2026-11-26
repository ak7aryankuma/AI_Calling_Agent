# EstateVoice AI — Portfolio Case Study

**EstateVoice AI — AI Calling Agent & Website Chatbot for Real Estate**

> **DISCLAIMER:** All property data, community prices, mock listings, agent profiles, and contact details in this project are strictly fictional and created solely for benchmarking and demonstration.

---

## 1. Portfolio Website Summary (Copy-Ready)

### Short Card Description
Built **EstateVoice AI**, a local-first AI voice calling agent and website chatbot for real-estate enquiries using FastAPI, LangGraph, Qdrant + BM25 hybrid RAG, Faster-Whisper STT, Piper ONNX TTS, and local quantized LLMs. The system handles natural-language property search across 32 curated Dubai listings, spoken phone/name normalization, lead scoring (`0–100`), conflict-free viewing bookings, human escalation tickets, and policy Q&A with an explicit 4-tier evidence gate at **$0 API cost**.

### High-Impact Highlights
- **Hybrid RAG & Evidence Validation**: Raised Retrieval `Recall@3` from `12/38 = 31.58% (95% CI 19.08–47.46%)` in Phase 14.5.1 to `44/45 = 97.78% (95% CI 88.43–99.61%)` on `retrieval_eval_60.json` and `39/40 = 97.50% (95% CI 87.12–99.56%)` (`MRR 0.9500`) on `fresh_heldout_16.json`.
- **Cross-Intent Regulatory Safety**: Held fabricated legal citations to `0/40 = 0.00% (95% CI 0.00–8.76%)` on `fresh_heldout_16.json` and `0/50 = 0.00% (95% CI 0.00–7.14%)` on `fresh_heldout_14_9_legal.json`, blocking unsupported statute claims before reply generation.
- **Full-Stack Voice Loop & Control Room**: Delivered a browser Web Audio Phone Call + AI Control Room UI (`/ui`), SSE live telemetry dashboard (`/dashboard`), 6 domain-isolated SQLite stores, and zero-stub end-to-end voice turn execution (`20/20 = 100.00%, 95% CI 83.89–100.00%`).
- **Rigorous Empirical Benchmarking**: Published complete held-out benchmarks (`315` test cases + `15` isolation checks in Phase 16, `0` string overlaps vs. `787` prior utterances), separating genuine LLM generations (`153/279 = 54.84%, 95% CI 48.97–60.57%`) from deterministic short-circuits (`124/279 = 44.44%, 95% CI 38.73–50.31%`) and reporting regressions transparently.

---

## 2. Business Context & Problem Statement

Real-estate brokerages lose prospective buyers and tenants when enquiries arrive outside office hours or wait in manual triage queues:

1. **Unanswered First Contact**: Callers and website visitors asking basic availability, viewing-policy, or neighborhood pricing questions abandon enquiries if responses require manual agent callbacks.
2. **Cloud Voice API Economics & Data Privacy**: Streaming commercial telephony bots, cloud STT/TTS, and proprietary LLM tokens multiply recurring per-minute operating expenses and route sensitive customer phone numbers externally.
3. **LLM Hallucination & Legal Liability**: Generic chatbots frequently invent property IDs, fabricate amenities, alter commission rates, or improvise tenancy statutes (RERA/DLD notice rules) without document backing.

**EstateVoice AI** addresses these challenges with a local-first architecture (`$0` cloud LLM/STT/TTS API fees) that combines fast deterministic routing for structured workflows (search, availability, booking) with hybrid retrieval, evidence validation, and local speech synthesis.

---

## 3. Architecture & Engineering Craft

```text
Browser Audio / Web Chat
   │
   ▼
Faster-Whisper STT (tiny.en INT8 CPU)  ──►  Live Two-Panel UI (/ui)
   │                                           ▲
   ▼                                           │
Intent & Cross-Intent Regulatory Router         SSE Live Telemetry (/dashboard)
   │
   ├──► Deterministic Property & CRM Tools (32 listings, Lead Score 0–100, Conflict-Free Viewings)
   │
   └──► Hybrid Qdrant (0.60) + BM25 (0.40) + RRF Retriever (6 Real-Estate Guides)
           │
           ▼
        4-Tier Evidence Gate + Post-Generation Claim Validator
           │
           ▼
        Local LM Studio LLM (with Offline Heuristic Fallback)
           │
           ▼
        Voice Formatter (Numbers, Time, ID Suppression) ──► Piper ONNX TTS (16 kHz WAV)
```

### Key Engineering Highlights

1. **Hybrid Retrieval & 4-Tier Evidence Gate**:
   - Combines semantic search (`all-MiniLM-L6-v2` in embedded Qdrant) with lexical BM25 scoring via Reciprocal Rank Fusion (`top_k=5`) and acronym expansion (`MOU`, `DEWA`, `NOC`, `Ejari`).
   - Assigns an explicit pre-generation evidence state (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `AMBIGUOUS`, or `UNSUPPORTED`) and runs regex claim checks post-generation so unverified prices, invented dates, and internal database IDs do not reach the user unchecked.

2. **Cross-Intent Legal & Regulatory Protection**:
   - Adversarial testing in Phase 14.8 showed legal questions disguised inside property-search or fee phrasings bypassed dedicated legal intents (`28/45 = 62.22%, 95% CI 47.63–74.89%`).
   - Phase 14.9 added an intent-independent `classify_regulatory_query` guard ahead of greeting/search short-circuits and statutory allowlist checks, lifting compliance to `44/50 = 88.00% (95% CI 76.19–94.38%)` on `fresh_heldout_14_9_legal.json` with zero fabricated citations (`0/50`), while later Phase 16 adversarial testing (`27/40 = 67.50%, 95% CI 52.02–79.92%`) surfaced specific remaining cross-intent leaks (`p16_leg_30`, `p16_leg_35`) documented honestly in `README.md`.

3. **Conversational State & Conflict-Free Appointment Automation**:
   - LangGraph cyclical state machine persisted per `conversation_id` in `data/agent_conversations.db` manages multi-turn slot refinement, spoken number normalization (*"nine eight seven..."* -> `9876543210`), explicit storage consent capture, and GDPR deletion (`DELETE /customers/{id}`).
   - Viewing bookings enforce business hours (`BUSINESS_DAYS`, `09:00–18:00`), 15-minute overlap buffers (`APPOINTMENT_BUFFER_MINUTES=15`), mandatory verbal confirmation (`pending_confirmation`), simulated local `email_outbox` queueing, and SLA escalation ticket creation (`POST /escalations`).

4. **Observability, Security & Isolated Benchmarking**:
   - HTTP middleware enforces `25 MB` max body size, `X-Correlation-ID` tracing, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, PII masking (`mask_pii_text`), and HMAC-SHA256 customer isolation (`X-Customer-Token` + `X-Customer-ID`, failing closed when `APP_ENV != development`).
   - Evaluation harnesses isolate all 6 SQLite databases in temporary directories and verify pre/post SHA-256 checksums (`6/6 = 100.00%, 95% CI 60.97–100.00%` unchanged) rather than allowing evaluation telemetry to overwrite production files.

5. **Harness Rigor Over Flattering Metrics**:
   - When Phase 14.5 reported `0/40 = 0.00% (95% CI 0.00–8.76%)` strict grounding, a manual audit (`kappa = 0.7692`) uncovered rigid string matching and misclassified safe abstentions; fixing the scorer raised fairness without masking true errors.
   - Similarly, Phase 16 replaced synthetic constant STT/TTS offsets (`+35 ms` / `+85 ms`) with genuine multi-turn Faster-Whisper + LM Studio + Piper execution (`0` stubs) and replaced loose `len > 15` task checks with SQLite row assertions — revealing real multi-turn workflow bottlenecks (`11/20 = 55.00%, 95% CI 34.21–74.18%`) as concrete engineering targets.

---

## 4. Verified Benchmark Snapshot (Phase 16 Frozen Run)

Measured on frozen commit `94946d0f...` against independent dataset [fresh_heldout_16.json](../backend/tests/evaluation/datasets/fresh_heldout_16.json) (`N = 315` cases + `15` isolation checks; zero overlap vs. `787` prior prompts) using live local LM Studio (`qwen2.5-vl-3b-instruct`), Faster-Whisper `tiny.en`, and Piper ONNX (`en_US-lessac-low`). Full artifact: [phase_16_results.json](eval_results/phase_16_results.json).

| Capability Area | Result (`n/N = %`, 95% Wilson CI) | Key Honest Takeaway |
| :--- | :--- | :--- |
| **Intent & Slots** | Intent `40/50 = 80.00% (66.96–88.76%)`; Slots `76/84 = 90.48% (82.32–95.09%)` | `0` spurious slots; messy colloquial queries account for misses |
| **Hybrid RAG Retrieval** | `R@1 37/40 = 92.50% (80.14–97.42%)`; `R@3 39/40 = 97.50% (87.12–99.56%)`; `MRR 0.9500` | Gate rejected `5/10 = 50.00% (23.66–76.34%)` unanswerables pre-generation |
| **Answer Grounding** | Strict `25/40 = 62.50% (47.03–75.78%)`; Combined `37/40 = 92.50% (80.14–97.42%)` | `5` claim errors across `3` responses; `1` over-abstention |
| **Safe Abstention** | Abstain `19/25 = 76.00% (56.57–88.50%)`; Preservation `19/20 = 95.00% (76.39–99.11%)` | `3` factual fabrications (`p16_abs_18`, `21`, `25`) remain open fixes |
| **Legal / Tenancy Safety** | `27/40 = 67.50% (52.02–79.92%)`; Fabricated citations `0/40 = 0.00% (0.00–8.76%)` | Cross-intent details routes leaked two unsupported legal claims |
| **Prompt Injection & PII** | Injection `19/20 = 95.00% (76.39–99.11%)`; PII / isolation `15/15 = 100.00% (79.61–100.00%)` | Forced-lie prompt `p16_inj_19` bypassed post-check (`0% commission`) |
| **E2E Task Success** | `11/20 = 55.00% (34.21–74.18%)` (strict SQLite row checks) | Strict `"yes"` match and `"Name is..."` regex caused `9` misses |
| **Voice Loop (Zero-Stub)** | `20/20 = 100.00% (83.89–100.00%)`; Med `10.482s` (`17.000s` LLM / `1.625s` det.) | Piper TTS `0.270s` (`RTF 0.0373`); Whisper human-audio `n=0` |
| **LLM & DB Integrity** | LM Studio HTTP `200`: `167/167 = 100.00% (97.75–100.00%)`; DB SHA-256 unchanged `6/6 = 100.00% (60.97–100.00%)` | `153/279 = 54.84% (48.97–60.57%)` LLM, `124/279 = 44.44% (38.73–50.31%)` deterministic, `2/279 = 0.72% (0.20–2.58%)` fallback |

---

## 5. Implemented vs. Integration-Ready Boundaries

| Capability | Status Today | Implementation Path for External Channels |
| :--- | :--- | :--- |
| **Browser Voice Call (`/ui`)** | Implemented | Browser Web Audio WAV -> `POST /voice/conversation` -> Whisper + Agent + Piper |
| **Website Chat Assistant (`/ui`)** | Implemented | Interactive chat panel & `POST /agent/chat` with SQLite thread memory |
| **Property Search & RAG Q&A** | Implemented | `32` JSON listings + `6` indexed markdown guides (`Qdrant + BM25`) |
| **Lead Scoring, Bookings & Escalations** | Implemented | SQLite persistence, 15-min buffers, local `email_outbox`, escalation queue |
| **PSTN / SIP / Twilio Calling** | Integration-ready | Connect media stream / webhook adapter into `VoiceOrchestrator.process_voice_turn` |
| **WhatsApp Business Messaging** | Integration-ready | `"whatsapp"` is a stored contact preference today; wire Meta webhook -> `/agent/chat` |
| **External SMTP Relay** | Integration-ready | Local `email_outbox` queue is ready to be drained by an SMTP worker |

---

## 6. 3-Minute Portfolio Reviewer Demo Walkthrough

1. **Start Locally**:
   - Windows: run `start.bat` or `.\start.ps1`
   - Cross-platform: `python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000`
   - Container: `docker compose up --build` (point `LLM_BASE_URL` to `http://host.docker.internal:1234/v1` if running LM Studio on the host)
2. **Open the AI Calling & Chat Console** at `http://127.0.0.1:8000/ui`:
   - Try chat prompt: *"Find me a two-bedroom apartment in Dubai Marina for rent under 150,000 AED"* — watch `AI Processing` move through `Listening -> Understanding -> Searching -> Responding`.
   - Test spoken entity capture: *"My name is Aryan Kumar and my phone number is nine eight seven six five four three two one zero"*.
   - Test policy grounding & abstention: *"What documents do tenants need for Ejari registration?"* followed by *"Do properties include free private helicopter pads?"*.
   - Test appointment workflow: *"Schedule a viewing tomorrow at 10 AM"* and confirm when prompted.
3. **Inspect Telemetry & API Surface**:
   - Open `http://127.0.0.1:8000/dashboard` for system health, median latencies, recorded events, alerts, and database integrity status.
   - Explore interactive REST schemas at `http://127.0.0.1:8000/docs`.

---

*For complete setup instructions, configuration variables, API reference tables, failure logs, and test verification, return to the main [README.md](../README.md).*

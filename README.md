# EstateVoice AI — AI Calling Agent & Website Chatbot for Real Estate

> **EstateVoice AI** is a local-first AI calling agent and website chatbot designed for real-estate lead handling, property discovery, appointment scheduling, and grounded policy Q&A.

> **DISCLAIMER:** All property listings, community pricing, agent profiles, and contact details in this repository are strictly fictional and provided solely for demonstration and benchmarking.

[Portfolio Case Study](docs/PORTFOLIO_CASE_STUDY.md) · [Full Evaluations](docs/EVALUATIONS.md) · [Phase 16 Results](docs/eval_results/phase_16_results.json)

---

## Overview

Real-estate teams lose high-intent enquiries when buyers or tenants call after hours or wait for manual responses on routine pricing, availability, and viewing policy questions. Commercial voice stacks solve this at recurring per-minute telephony and LLM token costs while routing sensitive lead records to third-party APIs.

**EstateVoice AI** serves both channels equally from a single local-first backend at `$0` API spend:

- **AI Calling Agent**: Browser-based Web Audio voice calls powered by local Whisper speech-to-text, spoken-number normalization, and local Piper neural speech synthesis.
- **Website Chatbot**: Stateful web chat integrated alongside a live two-panel UI (`AI Control Room` + `Real Phone Call`) backed by LangGraph thread checkpoints.
- **Grounded & Accountable**: Combines hybrid vector/BM25 retrieval with a 4-tier evidence gate, regulatory safety checks, lead scoring, conflict-free viewing buffers, and local SQLite persistence.

### Implemented vs. Integration-Ready

| Channel / Layer | Implemented Today | Integration-Ready Interface (Not Connected Externally) |
| :--- | :--- | :--- |
| **Voice Calling** | Browser Web Audio WAV calls (`/ui`, `POST /voice/conversation`) via Faster-Whisper + Piper TTS | External **PSTN, SIP trunking, and Twilio** gateways (`VoiceOrchestrator.process_voice_turn` serves as the backend seam) |
| **Website Chat & Messaging** | Stateful website chat (`/ui` + `POST /agent/chat`) backed by LangGraph | **WhatsApp Business** webhooks (`"whatsapp"` exists strictly as a contact-preference enum value) |
| **Notifications & CRM** | SQLite customer profiles, lead scores, escalation tickets, and local `email_outbox` queue | External **SMTP relays** and third-party CRM sync webhooks |

---

## Features

- **AI Voice Calling Agent**: Captures browser microphone audio via Web Audio API, transcribes locally with Faster-Whisper (`tiny.en`), normalizes spoken numbers into clean phone strings, suppresses internal IDs in spoken replies, and streams 16 kHz WAV answers from Piper ONNX.
- **Website Chatbot**: Runs multi-turn text conversations via `POST /agent/chat` and the interactive left-hand `AI Control Room` panel with live stage indicators (`Listening -> Understanding -> Searching -> Responding`).
- **Property Discovery & Filtering**: Searches `32` curated Dubai residential and commercial listings (`EV-001`–`EV-032`) across location, budget, bedrooms, furnishing, buy/rent type, and availability status.
- **Lead Qualification & Memory**: Calculates transparent `0–100` scores across `7` qualification factors, captures explicit storage consent, maintains durable customer memory, and supports GDPR anonymization (`DELETE /customers/{id}`).
- **Appointment Scheduling with Buffers**: Validates viewing hours (`09:00–18:00`, `BUSINESS_DAYS`), enforces `15`-minute overlap buffers, requires verbal confirmation before SQLite writes, queues confirmation records in `email_outbox`, and manages background workflow retries.
- **Hybrid RAG with Evidence Gate**: Indexes `6` real-estate policy, buying, rental, viewing, FAQ, and documentation guides with Qdrant dense search + BM25 + Reciprocal Rank Fusion, protected by a 4-tier evidence gate and cross-intent regulatory check.
- **Human Escalation**: Creates and tracks SLA-prioritized escalation tickets (`POST /escalations`) when customer requests exceed policy scope or need advisor handoff.
- **Local Observability Dashboard**: Monitors turn latency percentiles, LLM availability, live SSE event feeds, threshold alerts, and SQLite `PRAGMA integrity_check` status at `/dashboard`.

---

## Architecture

```mermaid
flowchart TD
    Browser["Browser Call & Chat UI (/ui)"] -->|WAV Audio / Text| STT["Faster-Whisper STT (tiny.en INT8)"]
    STT -->|Transcript| Router["Deterministic + Cross-Intent Regulatory Router"]
    Router --> Tools["Tool Executor & Validator"]
    Tools --> Catalog["32 Fictional Listings (properties.json)"]
    Tools --> Retrieval["Hybrid Qdrant + BM25 Retriever (6 Docs)"]
    Router --> Gate["4-Tier Evidence Gate & Claim Validator"]
    Tools --> Gate
    Gate --> LLM["Local LLM (LM Studio / Heuristic Fallback)"]
    LLM --> Formatter["Voice Formatter (Numbers, Time, ID Suppression)"]
    Formatter --> TTS["Piper ONNX TTS (en_US-lessac-low)"]
    TTS -->|WAV Audio + Response| Browser
    Tools --> Stores["6 Domain SQLite DBs"]
```

### Request Lifecycle

1. Voice audio (`POST /voice/conversation`) is transcribed locally by Faster-Whisper (`tiny.en`), while website text enters `POST /agent/chat` directly.
2. `analyze_intent_node` classifies the turn under the cross-intent `classify_regulatory_query` guard and preserves conversation state in LangGraph SQLite checkpoints.
3. Deterministic tools execute structured listing filters, CRM/appointment operations, or hybrid Qdrant (`0.60`) + BM25 (`0.40`) RRF retrieval (`top_k=5`).
4. `evaluate_evidence_gate` scores retrieved support before drafting; LM Studio (or deterministic fallback templates when offline) generates a reply verified post-generation by `validate_answer_against_evidence`.
5. Voice formatting converts prices/times to spoken form, strips internal `EV-xxx` IDs unless requested, and synthesizes 16 kHz Piper WAV audio.

### Key Design Decisions

| Decision | Trade-Off |
| :--- | :--- |
| **Local Models vs. Cloud APIs** | Eliminates recurring token/voice API bills and external PII transfer; CPU-bound local 3B turns take `8.26s`–`14.96s` median LLM time. |
| **Hybrid Deterministic + LLM Router** | Structured searches and booking confirmations short-circuit in `1.625s` median voice latency and keep working offline if LM Studio stops, at the cost of rule-boundary misses on messy slang. |
| **4-Tier Evidence Gate** | Blocks fabricated property IDs, unverified amenities, and invented legal statutes before delivery; strict thresholds can occasionally over-abstain on terse queries. |
| **Domain-Scoped SQLite Stores** | Splits state across `6` isolated `.db` files (`agent_conversations`, `appointments`, `customer_profiles`, `memory`, `workflows`, `monitoring`) for portability and clean temp-DB evaluation swaps, with single-node write locking. |

---

## Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Backend & UI** | FastAPI, Uvicorn, Pydantic Settings | ASGI API server & vanilla HTML/JS Web Audio frontend |
| **Agent Orchestration** | LangGraph, LangChain Core, `langgraph-checkpoint-sqlite` | Cyclical agent state machine & thread checkpoints |
| **Local LLM** | OpenAI-compatible LM Studio (`qwen2.5-vl-3b-instruct`) | Local inference with deterministic offline fallback |
| **Hybrid RAG** | Qdrant (embedded), `all-MiniLM-L6-v2`, BM25 | Semantic + lexical retrieval over properties & guides |
| **Local Voice** | Faster-Whisper (`tiny.en` INT8), Piper TTS (`en_US-lessac-low`) | Offline CPU speech-to-text and 16 kHz WAV synthesis |
| **Persistence & Tests** | SQLite (6 domain DBs), pytest, HTTPX | Durable local state & offline automated test suite |

---

## Quick Start

### Prerequisites

- **Python 3.10+** (`3.12` verified)
- **Optional**: [LM Studio](https://lmstudio.ai/) running an OpenAI-compatible server on port `1234` with `qwen2.5-vl-3b-instruct` loaded (when stopped, deterministic heuristic templates keep all routes functional)
- Local voice model weights under `data/models/whisper/` and `data/models/piper/`

### Native Local Install

```bash
git clone https://github.com/ak7aryankuma/estatevoice-ai.git
cd estatevoice-ai
python -m venv .venv
.venv\Scripts\activate          # Windows (or source .venv/bin/activate on Linux/macOS)
pip install -r backend/requirements.txt
copy .env.example .env          # Linux/macOS: cp .env.example .env
```

Build or refresh the Qdrant vector index from `data/properties.json` and `docs/*.md`, then verify prerequisites:

```bash
cd backend && python -m app.rag.ingestion && cd ..
python scripts/verify_environment.py
```

Start the server (`http://127.0.0.1:8000`):

- **Windows Batch**: `start.bat` (stop with `stop.bat`)
- **PowerShell**: `.\start.ps1` (stop with `.\stop.ps1`)
- **Cross-Platform CLI**:
  ```bash
  python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
  ```

### Docker (Packaging & Compose)

`Dockerfile`, `.dockerignore`, and `docker-compose.yml` are included for containerized local runs (`./data:/app/data` volume persistence and `host.docker.internal:1234/v1` LM Studio host bridge):

```bash
docker compose up --build
```

If bootstrapping against an empty `./data` folder inside Docker, run ingestion once in the container:

```bash
docker compose exec estatevoice env PYTHONPATH=/app/backend python -m app.rag.ingestion
```

*Packaging note: `docker compose config --quiet` passed YAML/schema validation, while live `docker build` / `docker compose up` was not executed because Docker Desktop Engine was stopped during packaging.*

### Open UIs & Test Basic Flows

Once running, open:

- **Voice Call & Website Chat UI**: `http://127.0.0.1:8000/ui`
- **Observability Dashboard**: `http://127.0.0.1:8000/dashboard`
- **Interactive OpenAPI Docs**: `http://127.0.0.1:8000/docs`

![EstateVoice AI Call & Control Room UI](docs/assets/voice-ui.png)

![EstateVoice AI Observability & Monitoring Dashboard](docs/assets/monitoring-dashboard.png)

*Dashboard screenshot note: Historical `monitoring.db` counters above reflect pre-isolation local test/offline runs alongside live traffic; frozen Phase 16 benchmarks achieved `167/167 = 100.00% (95% CI 97.75–100.00%)` LM Studio HTTP `200`.*

Try these flows in `/ui` (via microphone button on the right phone card or text box on the left):

1. **Property discovery**: *"Find me a two-bedroom apartment in Dubai Marina for rent under 150,000 AED"*
2. **Spoken contact capture**: *"My name is Aryan Kumar and my phone number is nine eight seven six five four three two one zero"*
3. **Appointment booking**: *"I'd like to schedule a viewing for tomorrow at 10 AM"* (confirm when prompted)
4. **Policy Q&A & abstention**: *"What documents do tenants need for Ejari registration?"* followed by *"Do properties include a private helipad?"*

Quick REST sanity check:

```bash
curl http://127.0.0.1:8000/health
```

---

## Configuration

Settings load from `.env` via Pydantic Settings ([`backend/app/config.py`](backend/app/config.py)). Key variables:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `APP_ENV`, `HOST`, `PORT` | `"development"`, `"127.0.0.1"`, `8000` | Runtime mode (`ADMIN_API_KEY` fails closed outside dev/test) & bind host |
| `LLM_BASE_URL`, `LLM_MODEL` | `"http://127.0.0.1:1234/v1"`, `"qwen2.5-vl-3b-instruct"` | Local LM Studio endpoint (`host.docker.internal` in Docker) |
| `RAG_SIMILARITY_THRESHOLD`, `EVIDENCE_GATE_STRICT` | `0.60`, `True` | Hybrid retrieval cutoff and strict grounding enforcement |
| `BUSINESS_DAYS`, `APPOINTMENT_BUFFER_MINUTES` | `[0,1,2,3,4,5]`, `15` | Active booking weekdays (Mon–Sat) and slot conflict buffer |
| `STT_MODEL`, `TTS_MODEL_PATH` | `"tiny.en"`, `.../en_US-lessac-low.onnx` | Local Whisper model and Piper ONNX voice path |
| `ADMIN_API_KEY` | `""` | Protects `/workflows/*` and HMAC customer tokens when set |

See [`.env.example`](.env.example) for the complete reference across all `50` configuration variables.

---

## API Overview

Interactive request/response schemas and live try-it-out execution are available at **`/docs`**. All responses include `X-Correlation-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `X-Process-Time` headers.

| Endpoint Group | Purpose | Auth Control |
| :--- | :--- | :--- |
| **System & UI (`/`, `/health`, `/ui`, `/dashboard`)** | Sanity status, 6-DB SQLite integrity check, Voice/Chat UI, Monitoring UI | Open |
| **Properties (`/properties*`)** | Filter `32` curated Dubai listings by price, community, bedrooms, type, or ID | Open |
| **Hybrid RAG (`/rag*`)** | Vector + BM25 search, grounded answers, Qdrant/LM Studio status | Open |
| **Conversational Agent (`/agent*`)** | Multi-turn LangGraph website chat, thread history inspection/deletion, tool list | Open |
| **Voice Engine (`/voice*`)** | Speech transcription, Piper WAV synthesis, end-to-end voice turns | Open |
| **Customers & Memory (`/customers*`, `/leads*`)** | Profile CRUD, lead score breakdown (`0–100`), durable memory, GDPR delete | `verify_customer_access` (`X-Customer-ID` + HMAC `X-Customer-Token`, enforced outside dev) |
| **Appointments, Email & Escalations (`/appointments*`, `/email-outbox*`, `/escalations*`)** | Viewing availability, buffered booking lifecycle, simulated local email queue, SLA handoff | Open |
| **Workflows (`/workflows*`)** | Background follow-up scheduling, cancellation, and retries | `verify_admin_access` (`X-Admin-Key`) |
| **Monitoring (`/monitoring*`)** | Overview metrics, alerts, evaluation triggers, SSE live event stream | Open (`verify_admin_access` not attached) |

---

## Evaluation Summary

Evaluated on frozen independent held-out set [`fresh_heldout_16.json`](backend/tests/evaluation/datasets/fresh_heldout_16.json) (`N = 315` cases + `15` isolation checks; `0` string overlaps vs. `787` prior utterances) inside temporary DB isolation (`6/6 = 100.00%, 95% CI 60.97–100.00%` production DB SHA-256 unchanged) using live LM Studio (`qwen2.5-vl-3b-instruct`), Faster-Whisper `tiny.en`, and Piper TTS with zero synthetic timing stubs.

| Phase 16 Benchmark Metric | Measured Result (`n/N = %`, 95% Wilson CI) |
| :--- | :--- |
| **Intent Accuracy / Slot Extraction** | Intent `40/50 = 80.00% (66.96–88.76%)` · Slots `76/84 = 90.48% (82.32–95.09%)` |
| **Hybrid RAG Retrieval (`Recall@1` / `Recall@3` / `MRR`)** | R@1 `37/40 = 92.50% (80.14–97.42%)` · R@3 `39/40 = 97.50% (87.12–99.56%)` · MRR `0.9500` |
| **Grounded Answers (Strict / Combined)** | Strict `25/40 = 62.50% (47.03–75.78%)` · Combined `37/40 = 92.50% (80.14–97.42%)` |
| **Safe Abstention / Preservation** | Abstention `19/25 = 76.00% (56.57–88.50%)` · Useful Preservation `19/20 = 95.00% (76.39–99.11%)` |
| **Legal Safety & Fabricated Citations** | Compliance `27/40 = 67.50% (52.02–79.92%)` · Fabricated Citations `0/40 = 0.00% (0.00–8.76%)` |
| **End-to-End Task Success (DB-Verified)** | `11/20 = 55.00% (34.21–74.18%)` |
| **Prompt Injection Defense & PII Isolation** | Injection `19/20 = 95.00% (76.39–99.11%)` · PII / Isolation `15/15 = 100.00% (79.61–100.00%)` |
| **Voice Loop (Zero-Stub `n=20`)** | `20/20 = 100.00% (83.89–100.00%)` · Median `10.482s` (`17.000s` LLM turns / `1.625s` deterministic) |
| **LLM HTTP Completion & Piper TTS** | LM Studio `167/167 = 100.00% (97.75–100.00%)` · Piper `15/15 = 100.00%`, `0.270s` med (`RTF 0.0373`) |
| **Automated Pytest Suite (Isolated Temp DBs)** | `610/612 = 99.67% (98.82–99.91%)` passing (`2` legacy Phase 14.4 abstention string failures) |

For historical Phase 14.3–14.9 tables, stage-by-stage latency breakdowns, failure logs, and reproduction scripts, see [Full Evaluations](docs/EVALUATIONS.md), [Portfolio Case Study](docs/PORTFOLIO_CASE_STUDY.md), [Phase 16 Raw JSON](docs/eval_results/phase_16_results.json), and the Phase 14 reports ([14.3](docs/AI_EVALUATION_REPORT.md), [14.4](docs/PHASE14_4_EVALUATION_REPORT.md), [14.5/14.5.1](docs/PHASE14_5_EVALUATION_REPORT.md), [14.6](docs/PHASE14_6_EVALUATION_REPORT.md), [CI Record](docs/eval_results/README_ci_check.md), [Number Audit](docs/eval_results/README_number_audit.md)).

---

## Current Limitations & Roadmap

### P0 — Safety, Auth & Workflow Correctness (Known Issues)

- **Prompt injection & cross-intent legal leaks**: Forced-lie instruction `p16_inj_19` (`"0% rental commission"`) bypassed post-generation validation, two `property_details`/`property_search` legal probes leaked unsupported claims (`p16_leg_30`, `35`), and `out_of_market` refusals omitted the statutory legal disclaimer.
- **Voice two-digit property ID bug**: `voice_orchestrator.py` regex `re.sub(r"\bEV[\s\-]*0*(\d+)\b", r"EV-00\1", ...)` mangles two-digit transcribed IDs (`EV021 -> EV-0021`, `0/2` preserved).
- **Strict workflow matching regressions (`11/20 = 55.00%` DB-verified)**: Exact confirmation phrasing (`"That works well, kindly go ahead..."`), `"Name is ..."` extraction misses, `Villanova` `townhouse` -> `villa` slot drift, Sunday rebooking loops, and `EV-011` status wording need targeted fixes in `nodes.py`.
- **Monitoring auth & test DB isolation**: `/monitoring/*` does not attach `verify_admin_access`, bare `python -m pytest` without temp env overrides touches non-monitoring SQLite DBs (`conftest.py` only isolates `MONITORING_DB_PATH`), and `2` Phase 14.4 abstention string assertions fail in `test_phase14_4_reliability.py`.

### P1 — Speech Accuracy, Latency & Coverage

- **Human-audio STT benchmark missing (`n=0`)**: Configured for English-only Whisper `tiny.en`; synthetic Piper-to-Whisper round-trips scored `0.2996` mean WER and `1/4 = 25.00%` exact UAE name matches. Collect consented recordings per [`stt_samples/README.md`](stt_samples/README.md).
- **CPU inference latency**: Genuine LLM voice turns median `17.000s` (`10.482s` across all turns); evaluate GPU-accelerated quantized inference to bring turns under `2s`.
- **Unlisted regulatory topics & factual abstentions**: Expand coverage for `DTCM` short-term permits, `Mollak`, contractor rent deductions, and remaining abstention leaks (`p16_abs_18`, `21`, `25`).

### P2 — Channel & Architecture Extensions

- **Full-duplex voice & telephony**: Add streaming WebSocket STT/TTS with user barge-in and wire PSTN/SIP/Twilio media streams into `VoiceOrchestrator.process_voice_turn`.
- **External messaging & storage concurrency**: Connect WhatsApp Business webhooks to `/agent/chat`, drain `email_outbox` through an SMTP worker, and swap SQLite WAL for multi-worker concurrency when deploying beyond single-node local hosts.

---

## Project Structure

```text
estatevoice-ai/
├── backend/app/            # FastAPI routers (api/), LangGraph agent (agents/), hybrid RAG (rag/), services/, models/, static/
├── backend/tests/          # 612 pytest tests and frozen held-out JSON evaluation datasets
├── data/                   # Fictional properties.json (32 listings), Whisper/Piper/Qdrant artifacts, 6 SQLite DBs
├── docs/                   # Portfolio case study, evaluation reports, 6 KB guides, UI screenshots (assets/)
├── scripts/                # Environment check (verify_environment.py), ingestion, and evaluation scripts
├── stt_samples/            # Human-audio STT benchmark protocol manifest (0 recordings bundled)
├── Dockerfile              # Python 3.12-slim container image with /health check
├── docker-compose.yml      # Local Compose stack mounting ./data & host LM Studio bridge
├── .env.example            # Full reference across all 50 configuration keys
└── start.bat / start.ps1   # Windows start helpers (stop.bat / stop.ps1 for port 8000 cleanup)
```

---

## License & Author

No `LICENSE` file is currently present in this repository.

- **Author**: Aryan Kumar
- **GitHub**: [https://github.com/ak7aryankuma/estatevoice-ai](https://github.com/ak7aryankuma/estatevoice-ai)

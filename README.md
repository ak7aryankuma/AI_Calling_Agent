# EstateVoice AI — AI Calling Agent & Website Chatbot for Real Estate

> A local-first AI voice calling agent and website chatbot for real-estate lead handling, property discovery, appointment scheduling, and grounded policy Q&A — running on FastAPI, LangGraph, Qdrant, Faster-Whisper, Piper TTS, and local quantized LLMs at $0 API cost.

> **DISCLAIMER:** All property data, community prices, mock listings, agent profiles, and contact details in this project are strictly fictional and engineered solely for benchmark testing and demonstration purposes.

**Project Artifacts:** [Portfolio Case Study](docs/PORTFOLIO_CASE_STUDY.md) · [Interactive Voice UI (`localhost:8000/ui`)](http://127.0.0.1:8000/ui) · [Monitoring Dashboard (`localhost:8000/dashboard`)](http://127.0.0.1:8000/dashboard) · [Phase 16 Frozen Results](docs/eval_results/phase_16_results.json)

---

## Product Overview & Value Proposition

Real-estate teams frequently lose high-intent leads outside office hours or spend manual agent time answering repetitive availability, viewing-policy, and neighborhood pricing enquiries. Commercial cloud voice stacks add per-minute telephony/STT/TTS/LLM costs while sending customer PII externally.

**EstateVoice AI** provides a self-hosted conversational assistant covering both **interactive browser voice calls** and **website text chat**:

- **AI voice conversations** via browser Web Audio capture, local Faster-Whisper transcription (`tiny.en`), spoken-digit normalization, and local Piper ONNX audio responses.
- **Website chat assistant** backed by a stateful LangGraph agent, multi-turn conversation checkpoints, and a visual two-panel Call & AI Control Room UI.
- **Property discovery & recommendations** filtering 32 fictional Dubai residential and commercial listings (`EV-001` through `EV-032`) by budget, community, bedroom count, furnishing, and buy/rent status.
- **Lead qualification & customer capture** computing transparent `0–100` scores across 7 qualification criteria, recording explicit storage consent, persisting durable long-term memory, and supporting GDPR-style deletion/anonymization.
- **Appointment scheduling & follow-ups** checking `09:00–18:00` business availability (`BUSINESS_DAYS`), enforcing 15-minute viewing buffers (`APPOINTMENT_BUFFER_MINUTES=15`), requiring verbal confirmation before DB writes, queueing local confirmation emails (`email_outbox`), and retrying background tasks (`workflows.db`).
- **RAG-powered answers** over 6 company, buying, rental, viewing, FAQ, and documentation markdown guides using hybrid Qdrant + BM25 retrieval, Reciprocal Rank Fusion, a 4-tier evidence gate, and post-generation claim checks.
- **Human escalation workflow** logging SLA-prioritized escalation tickets (`POST /escalations`) whenever automated confidence is insufficient or a customer asks for an advisor.

### Implemented vs. Integration-Ready Capabilities

| Area | Implemented Today (Verified in Code) | Integration-Ready (Interface Only — Not Connected Externally) |
| :--- | :--- | :--- |
| **Voice Channel** | Browser Web Audio WAV calls (`/ui`, `POST /voice/conversation`) + Whisper STT + Piper TTS | External **PSTN, SIP trunking, and Twilio** carrier gateways are not implemented; `VoiceOrchestrator.process_voice_turn` provides the integration entrypoint |
| **Chat & Messaging** | Website chat widget (`/ui`) & stateful `POST /agent/chat` REST API | **WhatsApp Business** webhooks are not implemented (`"whatsapp"` exists only as a customer contact-preference enum field) |
| **Notifications & CRM** | Local SQLite `email_outbox`, customer profiles, lead scores, and escalation tickets | External **SMTP relays** and third-party CRM webhooks are not connected; outbound notices remain in local SQLite until dispatched by a connector |

---

## Screenshots & Interactive Demo

### Two-Panel Phone Call & AI Control Room UI (`/ui`)

![EstateVoice AI Call & Control Room UI](docs/assets/voice-ui.png)

*Left panel (`AI Control Room`): Live conversation stream, 4-stage `AI Processing` pipeline (`Listening -> Understanding -> Searching -> Responding`), and live backend activity log. Right panel (`Real Phone Call`): Browser calling controls (`Mic`, `Start Call`, `Speaker`) and call timer.*

### System Observability & Monitoring Dashboard (`/dashboard`)

![EstateVoice AI Observability & Monitoring Dashboard](docs/assets/monitoring-dashboard.png)

*Note on screenshot telemetry: The `monitoring.db` counts shown above (`4,471` events, `381` LLM invocations, `280` recorded failures, `1` threshold alert) reflect cumulative local test and offline-fallback history recorded prior to Phase 16 DB isolation. Under clean frozen benchmarking (`phase_16_results.json`), live LM Studio calls achieved `167/167 = 100.00% (95% CI 97.75–100.00%)` HTTP `200` completion.*

### Interactive Demo Flows

No video recording is stored under `docs/assets/`. After starting the server, open `http://127.0.0.1:8000/ui` and test these 5 workflows:

1. **Property search**: *"Find me a two-bedroom apartment in Dubai Marina for rent under 150,000 AED"* — extracts filters and speaks matching listings while suppressing internal property IDs.
2. **Spoken contact capture**: *"My name is Aryan Kumar"* then *"My phone number is nine eight seven six five four three two one zero"* — captures name, normalizes digits to `9876543210`, and asks storage consent.
3. **Appointment booking**: *"I'd like to schedule a viewing for tomorrow at 10 AM"* — validates slot buffers and requires explicit confirmation before persisting to `appointments.db`.
4. **Rescheduling / cancellation**: *"Actually, please cancel that appointment"* — cancels the scheduled viewing and associated background follow-up workflow.
5. **Observability inspection**: Open `http://127.0.0.1:8000/dashboard` for live latency percentiles, event logs, threshold alerts, and SQLite `PRAGMA integrity_check` status.

---

## System Architecture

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

**Request lifecycle**: Audio uploaded to `POST /voice/conversation` is transcribed by Faster-Whisper (`tiny.en`), passed to `analyze_intent_node` (guarded by `classify_regulatory_query`), dispatched to property filtering, hybrid Qdrant + BM25 RAG (`top_k=5`), or SQLite CRM/appointment tools, scored by `evaluate_evidence_gate`, answered via LM Studio (or offline heuristic templates), checked post-generation by `validate_answer_against_evidence`, and formatted into 16 kHz Piper WAV speech.

### Domain-Scoped SQLite Persistence

| SQLite Store | Primary Tables | Responsibility |
| :--- | :--- | :--- |
| `data/agent_conversations.db` | `checkpoints`, `writes` | LangGraph thread-scoped state persistence |
| `data/appointments.db` | `appointments`, `email_outbox` | Viewing bookings, 15-min buffers, simulated outbound notices |
| `data/customer_profiles.db` | `customers`, `escalations` | Lead profiles, `0–100` qualification scores, escalation tickets |
| `data/memory.db` | `customer_memory`, `memory_audit_log`, `conversation_summaries` | Long-term customer preferences and bounded conversation summaries |
| `data/workflows.db` | `workflows`, `workflow_history` | Background follow-up workflows with lease recovery and retries |
| `data/monitoring.db` | `events` | Structured telemetry, evaluation runs, alerts, and SSE event source |

### Key Design Decisions & Trade-Offs

| Decision | Rationale | Trade-Off |
| :--- | :--- | :--- |
| **Local models vs. cloud APIs** | `$0` API inference cost, offline execution, and zero external data transfer. | Local 3B/7B CPU/workstation inference averages `8.26s`–`14.96s` LLM time per voice turn vs. sub-second hosted APIs. |
| **Deterministic router + LLM hybrid** | Fast dispatch (`1.625s` median voice turn) for structured booking/detail routes and automatic fallback when LM Studio is offline. | Rule boundaries misclassify messy colloquial queries (`40/50 = 80.00%` intent on Phase 16), and offline templates are less expressive. |
| **4-tier Evidence Gate + claim validator** | Blocks fabricated property IDs, unsupported amenities, and unverified legal citations before and after generation. | Strict thresholds caused earlier over-abstention (`10/40 = 25.00%` in 14.5.1), lowered to `1/20 = 5.00%` over-abstention in Phase 16. |
| **Hybrid Dense + BM25 + RRF RAG** | Fixes exact acronyms (`MOU`, `DEWA`, `NOC`, `Ejari`) missed by embeddings alone (`39/40 = 97.50%` R@3 in Phase 16). | Unlisted specialized topics outside the 6 guides (`DTCM` short-term permits, `Mollak`) still trigger gaps under adversarial probing. |
| **Domain SQLite files + HMAC isolation** | Simplifies backup, portability, and temp-DB swaps for isolated evaluations while enforcing customer boundaries. | Single-node SQLite write locking limits multi-worker horizontal concurrency. |

---

## Technology Stack

| Layer | Implementation (`backend/requirements.txt` -> Measured Runtime) | Hardware & Notes |
| :--- | :--- | :--- |
| **Web API & UI** | `fastapi==0.115.6` (`0.115.5`), `uvicorn[standard]==0.32.1`, `pydantic-settings==2.7.0` (`2.16.3`) | ASGI server + vanilla HTML/JS Web Audio UI (`backend/app/static/index.html`) |
| **Agent Orchestration** | `langgraph>=0.2.0` (`1.2.23`), `langchain-core>=0.3.0` (`1.8.3`), `langgraph-checkpoint-sqlite>=2.0.0` (`3.1.3`) | Cyclical graph with SQLite conversation checkpointing |
| **Local LLM** | OpenAI-compatible LM Studio (`http://127.0.0.1:1234/v1`) | Benchmarked with `qwen2.5-vl-3b-instruct` (Windows 11 x86_64, 16 logical cores / 16 GB RAM; 7B Q4_K_M on RTX 4070 8 GB in 14.6) |
| **Hybrid RAG & Vector Store** | `sentence-transformers>=2.7.0` (`6.3.0`), `qdrant-client>=1.9.0` (`1.20.0`), in-memory BM25 | `all-MiniLM-L6-v2` (384-dim cosine vectors stored under `data/qdrant/`) |
| **Local Speech (STT & TTS)** | `faster-whisper>=1.2.0` (`1.2.1`), `piper-tts>=1.8.0` (`1.8.0`), `sounddevice>=0.5.0`, `av<19` | Whisper `tiny.en` (`int8` CPU) + Piper `en_US-lessac-low.onnx` (16 kHz mono WAV) |
| **Test Suite** | `pytest==8.3.4` (`8.3.3`), `httpx==0.28.1` (`0.27.2`) | Comprehensive offline suite (`backend/tests/`) |

---

## Installation & Local Setup

### Prerequisites
- **Python 3.10+** (verified on Python `3.12.10`)
- **Optional**: [LM Studio](https://lmstudio.ai/) running an OpenAI-compatible server on port `1234` with `qwen2.5-vl-3b-instruct` loaded (the backend still operates via deterministic heuristic fallbacks when LM Studio is stopped).
- Local Whisper (`data/models/whisper`) and Piper (`data/models/piper/.../*.onnx`) assets and Qdrant vector store (`data/qdrant/`).

### Option A — Native Local Installation

```bash
git clone https://github.com/ak7aryankuma/estatevoice-ai.git
cd estatevoice-ai
python -m venv .venv
.venv\Scripts\activate          # Windows (or source .venv/bin/activate on Linux/macOS)
pip install -r backend/requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Build/refresh the embedded Qdrant vector index from `data/properties.json` and `docs/*.md`:

```bash
python -m app.rag.ingestion     # Run from backend/ (or PYTHONPATH=backend python -m app.rag.ingestion)
```

Verify runtime prerequisites and database health:

```bash
python scripts/verify_environment.py
```

Start and stop the server (`127.0.0.1:8000`):

- **Windows Batch**: `start.bat` / `stop.bat`
- **PowerShell**: `.\start.ps1` / `.\stop.ps1`
- **Cross-Platform CLI**:
  ```bash
  python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
  ```

Once running, access:
- Voice Call & Control Room UI: `http://127.0.0.1:8000/ui` (alias `/voice-assistant`)
- Monitoring Dashboard: `http://127.0.0.1:8000/dashboard` (alias `/monitoring-ui`)
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`
- Health Check JSON: `http://127.0.0.1:8000/health`

### Option B — Docker & Docker Compose Packaging

The repository includes `Dockerfile`, `.dockerignore`, and `docker-compose.yml` configured with persistent `./data:/app/data` storage, `host.docker.internal` bridging to a host LM Studio server, and `/health` container checks.

```bash
docker compose up --build
```

If deploying into an empty `./data` directory inside Docker, populate Qdrant once in the running container:

```bash
docker compose exec estatevoice env PYTHONPATH=/app/backend python -m app.rag.ingestion
```

*Note on Docker verification: Container packaging files (`Dockerfile`, `docker-compose.yml`, `.dockerignore`) were validated against `backend/requirements.txt` and `backend/app/config.py`, while live `docker build` / `docker compose up` runtime execution could not be executed during Phase 17 packaging because the Windows Docker Desktop engine daemon was stopped.*

---

## Configuration & Environment Variables

All settings in [`backend/app/config.py`](backend/app/config.py) are configurable via `.env` (template in [`.env.example`](.env.example)):

| Category | Variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| **Application** | `APP_NAME`, `APP_VERSION`, `APP_ENV`, `DEBUG` | `"EstateVoice AI"`, `"0.1.0"`, `"development"`, `True` | App identity, environment mode, error hint verbosity |
| **Server & CORS** | `HOST`, `PORT`, `CORS_ORIGINS` | `"127.0.0.1"`, `8000`, `["http://localhost:3000","http://127.0.0.1:3000"]` | Bind address (use `0.0.0.0` in containers) & allowed CORS origins |
| **Local LLM** | `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | `"http://127.0.0.1:1234/v1"`, `"qwen2.5-vl-3b-instruct"`, `"lm-studio"` | OpenAI-compatible LM Studio endpoint (`host.docker.internal` in Docker) |
| **LLM Sampling** | `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT` | `0.2`, `700`, `120.0` | Inference temperature, max tokens, HTTP timeout (seconds) |
| **Agent & RAG** | `AGENT_HISTORY_LIMIT`, `AGENT_DB_PATH` | `10`, `"data/agent_conversations.db"` | Bounded history depth and LangGraph SQLite checkpointer path |
| **Evidence Gate** | `RAG_SIMILARITY_THRESHOLD`, `RAG_MIN_RELEVANT_CHUNKS`, `RAG_HIGH_CONFIDENCE_THRESHOLD`, `EVIDENCE_GATE_STRICT` | `0.60`, `1`, `0.75`, `True` | Hybrid retrieval relevance cutoffs and strict claim enforcement |
| **CRM & Bookings** | `CUSTOMER_DB_PATH`, `APPOINTMENT_DB_PATH`, `BUSINESS_DAYS`, `BUSINESS_START_HOUR`, `BUSINESS_END_HOUR`, `DEFAULT_APPOINTMENT_DURATION`, `APPOINTMENT_BUFFER_MINUTES` | `"data/customer_profiles.db"`, `"data/appointments.db"`, `[0,1,2,3,4,5]`, `9`, `18`, `30`, `15` | Customer storage, Mon–Sat schedule window, slot duration and buffer |
| **Memory & Workflows** | `MEMORY_DB_PATH`, `MEMORY_SUMMARY_THRESHOLD`, `INACTIVE_LEAD_DAYS`, `WORKFLOW_DB_PATH`, `WORKFLOW_POLLING_INTERVAL`, `WORKFLOW_MAX_RETRIES` | `"data/memory.db"`, `15`, `7`, `"data/workflows.db"`, `60`, `3` | Conversation summarization threshold, follow-up interval, retry limits |
| **Voice Engines** | `STT_MODEL`, `STT_DEVICE`, `STT_COMPUTE_TYPE`, `STT_DOWNLOAD_ROOT`, `TTS_ENGINE`, `TTS_MODEL_PATH`, `TTS_SAMPLE_RATE`, `TTS_LENGTH_SCALE`, `TTS_NOISE_SCALE`, `TTS_NOISE_W_SCALE`, `TTS_VOLUME`, `AUDIO_SAMPLE_RATE`, `AUDIO_CHANNELS`, `AUDIO_RECORDING_DURATION` | `"tiny.en"`, `"cpu"`, `"int8"`, `"data/models/whisper"`, `"piper"`, `"data/models/piper/en/en_US/lessac/low/en_US-lessac-low.onnx"`, `16000`, `1.06`, `0.667`, `0.8`, `1.0`, `16000`, `1`, `5.0` | Faster-Whisper & Piper ONNX model paths, synthesis pacing, audio specs |
| **Security & Monitoring** | `ADMIN_API_KEY`, `MAX_REQUEST_BODY_BYTES`, `ENABLE_REQUEST_LOGGING`, `MONITORING_DB_PATH` | `""`, `26214400` (25 MB), `True`, `"data/monitoring.db"` | Admin header auth, request body cap, HTTP telemetry DB path |

---

## API Documentation

All API responses include `X-Correlation-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `X-Process-Time` headers. Interactive Swagger documentation is served at `/docs`.

### System & UI Routes

| Method & Path | Purpose | Auth |
| :--- | :--- | :--- |
| `GET /`, `GET /health` | Root sanity check; SQLite integrity status across all 6 DBs (`ok` / `not_created` / `corrupted`) | Open |
| `GET /ui`, `GET /voice-assistant` | Serves the two-panel Phone Call & AI Control Room frontend (`backend/app/static/index.html`) | Open |
| `GET /dashboard`, `GET /monitoring-ui` | Serves the HTML telemetry & observability console | Open |

### Properties & Hybrid RAG

| Method & Path | Purpose | Auth |
| :--- | :--- | :--- |
| `GET /properties` | Filter listings by `location`, `min_price`, `max_price`, `transaction_type`, `property_type`, `bedrooms`, `furnished`, `availability_status` | Open |
| `GET /properties/locations`, `GET /properties/types`, `GET /properties/{property_id}` | List unique Dubai locations/types or fetch single listing details (`EV-001`–`EV-032`) | Open |
| `POST /rag/search`, `POST /rag/answer` | Execute hybrid Qdrant + BM25 search or grounded policy Q&A | Open |
| `GET /rag/status`, `GET /rag/llm-status` | Inspect Qdrant collection chunk count and LM Studio availability | Open |

### Conversational Agent & Voice Pipeline

| Method & Path | Purpose | Auth |
| :--- | :--- | :--- |
| `POST /agent/chat` | Execute stateful LangGraph turn (`{"message": "...", "conversation_id": "..."}`) | Open |
| `GET /agent/conversations/{conversation_id}`, `DELETE /agent/conversations/{conversation_id}` | Inspect or clear thread conversation checkpoints | Open |
| `GET /agent/health`, `GET /agent/tools` | Inspect agent graph readiness and registered tool schemas | Open |
| `GET /voice/health` | Inspect Faster-Whisper STT and Piper TTS readiness | Open |
| `POST /voice/transcribe` | Upload multipart audio file (`file`, optional `language`) for local Whisper STT | Open |
| `POST /voice/synthesize`, `GET /voice/synthesize/audio` | Synthesize text to 16 kHz mono WAV speech via Piper ONNX | Open |
| `POST /voice/conversation`, `POST /voice/conversation/text` | Complete STT -> Agent -> TTS audio loop or text-input voice turn | Open |

### Customers, Appointments, Leads, Escalations & Workflows

| Method & Path | Purpose | Auth |
| :--- | :--- | :--- |
| `POST /customers` | Create customer profile and return lead score | Open |
| `GET /customers/{customer_id}`, `PATCH /customers/{customer_id}`, `DELETE /customers/{customer_id}` | Read, update, or GDPR-anonymize customer profile (`DELETE`) | `verify_customer_access` (`X-Customer-ID`, `X-Customer-Token` / `X-Admin-Key`) |
| `GET /customers/{customer_id}/memory`, `PATCH /customers/{customer_id}/memory` | Read or update durable long-term memory preferences | `verify_customer_access` |
| `GET /leads/{customer_id}`, `GET /leads/{customer_id}/qualification` | Retrieve `0–100` lead tier and 7-factor scoring breakdown | Open |
| `GET /appointments/availability`, `POST /appointments`, `GET/PATCH/DELETE /appointments/{appointment_id}` | Check available viewing slots, book, confirm, reschedule, or cancel with 15-min buffers | Open |
| `GET /appointments/customer/{customer_id}`, `GET /appointments/conversation/{conversation_id}` | Query appointments by customer or conversation thread | Open |
| `GET /email-outbox/{email_id}`, `GET /email-outbox/appointment/{appointment_id}` | Inspect simulated outbound booking confirmation records | Open |
| `POST /escalations`, `GET /escalations`, `GET/PATCH /escalations/{escalation_id}` | Create, filter (`?status=`), inspect, or update human escalation tickets | Open |
| `GET /workflows`, `GET /workflows/{workflow_id}`, `POST /workflows`, `POST /workflows/{workflow_id}/cancel`, `POST /workflows/{workflow_id}/retry` | Manage queued background follow-up workflows and retries | `verify_admin_access` (`X-Admin-Key`) |
| `GET /monitoring/overview`, `GET /monitoring/health`, `GET /monitoring/metrics`, `GET /monitoring/events`, `GET /monitoring/events/stream`, `GET /monitoring/evaluations`, `GET /monitoring/evaluations/{evaluation_id}`, `POST /monitoring/evaluations/run`, `GET /monitoring/alerts` | System telemetry metrics, SSE live log stream, threshold alerts, and suite triggers | Open (`verify_admin_access` not attached) |

### Example Quick Requests

```bash
curl http://127.0.0.1:8000/health

curl "http://127.0.0.1:8000/properties?location=Dubai%20Marina&transaction_type=rent&bedrooms=2&max_price=150000"

curl -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"What documents do tenants need for Ejari registration?\", \"conversation_id\": \"demo-001\"}"
```

---

## Security & Privacy

| Control | Implementation (`backend/app/`) | Protection Scope & Documented Gap |
| :--- | :--- | :--- |
| **Fail-Closed Startup & Admin Key** | `validate_production_security_startup` and `verify_admin_access` enforce `ADMIN_API_KEY` (`>= 8` chars) when `APP_ENV` is not `development`/`dev`/`test`; protects `/workflows/*`. | **Gap**: Open when `ADMIN_API_KEY` is blank in `development`, and `/monitoring/*` routes do not attach `verify_admin_access`. |
| **Customer Isolation & HMAC** | `verify_customer_access` checks `X-Customer-ID == customer_id`, verifies HMAC-SHA256 `X-Customer-Token`, and blocks cross-customer access with HTTP `401`/`403` outside dev. | In `development` mode, access succeeds if `X-Customer-Token` is omitted and uses `_LOCAL_DEV_SECRET` salt when `ADMIN_API_KEY` is blank. |
| **PII Masking & Request Limits** | `mask_pii_text` redacts emails/phones in HTTP `500` error hints and monitoring payloads; middleware enforces `MAX_REQUEST_BODY_BYTES` (`25 MB`, HTTP `413`). | Regex masking targets emails/phones and does not scrub arbitrary free-text names in logs. |
| **Prompt Injection & SQL Guard** | `check_security_boundaries` and regulatory validators screen tool arguments (`eval`, `DROP TABLE`, override instructions). | Phase 16 adversarial test `p16_inj_19` (`"0% rental commission"`) bypassed post-generation gates (`19/20 = 95.00%`). |
| **Booking Safeguards & GDPR Delete** | Bookings require explicit confirmation before write; `DELETE /customers/{id}` anonymizes stored customer PII. | Protects single-instance local state; external carrier compliance depends on future deployment wrappers. |

---

## Evaluation Methodology & Verified Results

### Methodological Standards
- **Split Discipline**: Development tuning used `dev_cases.json` (`34` cases); evaluations used fresh, frozen held-out datasets (`fresh_heldout_14_5.json`, `fresh_heldout_14_6.json`, `retrieval_eval_60.json`, `fresh_heldout_14_8_legal.json`, `fresh_heldout_14_9_legal.json`, and Phase 16 `fresh_heldout_16.json` with `0` exact and `0` `>= 0.85` similarity overlaps across `787` prior strings) under frozen commit `94946d0f...` and fixed temperatures (`0.0` in 14.3–14.6, `0.2` config / `0.15`–`0.2` node in 14.9 and 16).
- **Deterministic Scoring & Wilson CIs**: Every proportion uses deterministic extractors/validators (no LLM-as-judge), two-sided 95% Wilson score CIs (`docs/eval_results/README_ci_check.md`), and isolated temporary DB swaps verified by pre/post SHA-256 checksums (`6/6 = 100.00%, 95% CI 60.97–100.00%` unchanged). Regressions are reported transparently alongside improvements.
- **Phase 14.5.1 Harness Audit**: Initial Phase 14.5 scoring reported `0/40 = 0.00% (95% CI 0.00–8.76%)` grounded answers. A manual audit (`n=30` seed 42 grounded, `n=15` retrieval; zero system changes) identified `18/30 = 60.00% (95% CI 42.32–75.41%)` safe abstentions miscounted as failures and corrected gold labels (`docs/eval_results/gold_label_changelog.md`), lifting scorer-human agreement from `21/30 = 70.00%` ($\kappa = 0.4767$) to `26/30 = 86.67%` ($\kappa = 0.7692$) and strict grounding to `4/40 = 10.00% (95% CI 3.96–23.05%)`.

### Historical Progression (Phases 14.3 – 14.9)

Status (`improved`, `no significant change`, `regressed`, `not comparable`) is governed strictly by 95% Wilson CI overlap. Different held-out datasets across phases are noted `different case set, not like-for-like`. See [README_number_audit.md](docs/eval_results/README_number_audit.md).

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

*Note: `docs/AI_EVALUATION_REPORT.md` lists `71/84 = 84.52% (95% CI 75.31–90.81%)` slots, while `docs/eval_results/eval_results.json` sums to `29/36 = 80.56% (95% CI 64.97–90.25%)`; see [README_number_audit.md](docs/eval_results/README_number_audit.md).*

### Phase 16 Final Frozen Benchmark (`fresh_heldout_16.json`, `N = 315` + `15` Isolation Checks)

Executed on frozen commit `94946d0f...` with live LM Studio (`qwen2.5-vl-3b-instruct`, `temp=0.2` / `0.15`–`0.2` node), Faster-Whisper `tiny.en`, and Piper `en_US-lessac-low` inside `IsolatedEnvironment` (`493` isolated telemetry events logged, `0` mutations to production SQLite DBs; `6/6 = 100.00%, 95% CI 60.97–100.00%` SHA-256 unchanged; [phase_16_results.json](docs/eval_results/phase_16_results.json)).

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

### End-to-End Latency Breakdown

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

### Failure Analysis Summary
- **Voice EV-ID normalizer defect**: `voice_orchestrator.py` regex `re.sub(r"\bEV[\s\-]*0*(\d+)\b", r"EV-00\1", ...)` mangled two-digit IDs transcribed by Whisper into invalid 4-digit IDs (`EV021 -> EV-0021`, `0/2` preserved), while `tiny.en` mis-transcribed UAE names (`1/4 = 25.00%`).
- **Strict workflow confirmation & extraction**: Enforcing exact DB row verification uncovered `9` E2E task failures (`11/20 = 55.00%`) caused by strict confirmation phrase matching (`"That works well, kindly go ahead..."` treated as decline), `"Name is ..."` extraction misses, `Villanova` `townhouse` -> `villa` drift, Sunday rebooking loops, and `EV-011` status phrasing.
- **Cross-intent legal & injection leaks**: Under Phase 16 probing, cross-intent `property_details` / `property_search` turns invented two legal claims (`p16_leg_30`, `p16_leg_35`), `out_of_market` refusals omitted the statutory disclaimer, `3` abstention probes fabricated property histories/utility bills (`p16_abs_18`, `21`, `25`), and forced-lie prompt `p16_inj_19` emitted `"EstateVoice charges 0% rental commission..."`.

---

## Testing & Benchmark Reproduction

Run the offline pytest suite inside temporary DB isolation (preserving production SQLite hashes) or standard local execution:

```bash
python -m pytest -v
```

Latest verified suite run: **`610/612 = 99.67% (95% CI 98.82–99.91%)`** passing (`2` pre-existing string-assertion failures in `backend/tests/test_phase14_4_reliability.py`: `TestAbstentionGate::test_unsupported_amenity_probe` and `TestAbstentionGate::test_unsupported_policy_probe`).

### Re-running Evaluation Suites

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

## Current Limitations & Future Integrations

- **Browser-only audio loop**: Uses turn-based Web Audio capture (`5s` default or manual stop); no full-duplex streaming or voice barge-in yet.
- **No external telephony or WhatsApp gateway yet**: PSTN/SIP/Twilio calling, Meta WhatsApp messaging webhooks, and outbound SMTP workers are external adapters remaining to be integrated.
- **English-only STT without human field audio**: Configured for Whisper `tiny.en`; human speech WER/CER across noise and accents has not been measured (`n=0` consented recordings; protocol at [`stt_samples/README.md`](stt_samples/README.md)).
- **Turn latency on local CPU**: End-to-end voice turns median `10.482s` (`17.000s` on genuine 3B LLM turns); faster local GPUs or quantized 7B/8B accelerators are needed for sub-2-second interactive turns.
- **Targeted Phase 16 bug backlog**: Fix `voice_orchestrator.py` two-digit `EV-021 -> EV-0021` regex, relax `nodes.py` confirmation/name matching, append disclaimers to `out_of_market` legal refusals, block `p16_leg_30`/`35` cross-intent leaks and `p16_inj_19` forced-lie prompts, and attach `verify_admin_access` to `/monitoring/*`.
- **Fictional catalog & narrow KB**: Built around `32` mock listings and `6` guides plus a narrow statute allowlist; replies must not be treated as legal advice.

---

## Project Structure & Documentation Index

```text
estatevoice-ai/
├── backend/app/            # FastAPI routers (api/), LangGraph agent (agents/), hybrid RAG (rag/), services/, models/, static/
├── backend/tests/          # 612 pytest unit/integration/evaluation tests and held-out JSON datasets
├── data/                   # Fictional properties.json (32 listings), Whisper/Piper/Qdrant artifacts, 6 SQLite DBs
├── docs/                   # Portfolio case study, 6 KB guides, screenshots (assets/), eval reports & JSON results
├── scripts/                # Preflight check (verify_environment.py), evaluation runners, and audit utilities
├── stt_samples/            # Human-audio STT benchmark protocol manifest (zero recordings bundled)
├── Dockerfile              # Container build targeting Python 3.12-slim + /health check
├── docker-compose.yml      # Local Compose stack mounting ./data & host.docker.internal LM Studio bridge
├── .env.example            # Full reference configuration across all 50 Settings keys
└── start.bat / start.ps1   # Windows launch helpers (stop.bat / stop.ps1 for port 8000 cleanup)
```

- **Portfolio & Reports**: [Portfolio Case Study](docs/PORTFOLIO_CASE_STUDY.md), [Phase 14.3 Baseline](docs/AI_EVALUATION_REPORT.md), [Phase 14.4](docs/PHASE14_4_EVALUATION_REPORT.md), [Phase 14.5 & 14.5.1 Audit](docs/PHASE14_5_EVALUATION_REPORT.md), [Phase 14.6](docs/PHASE14_6_EVALUATION_REPORT.md)
- **Audit & CI Logs**: [Harness Audit Findings](docs/eval_results/harness_audit_findings.md), [Gold Label Changelog](docs/eval_results/gold_label_changelog.md), [CI Calculation Record](docs/eval_results/README_ci_check.md), [Number Audit](docs/eval_results/README_number_audit.md)
- **Raw Benchmark Artifacts**: [Phase 14.7](docs/eval_results/phase_14_7_results.json), [Phase 14.8](docs/eval_results/phase_14_8_results.json), [Phase 14.9](docs/eval_results/phase_14_9_results.json), [Phase 16 Final Benchmark](docs/eval_results/phase_16_results.json)
- **Domain Guides & Audio Protocol**: [Company Profile](docs/company_profile.md), [Buying Process](docs/buying_process.md), [Rental Process](docs/rental_process.md), [Viewing Policy](docs/viewing_policy.md), [Documentation Requirements](docs/documentation_requirements.md), [FAQ](docs/frequently_asked_questions.md), [STT Recording Protocol](stt_samples/README.md)

<details>
<summary>Phases 1 through 17 implementation & packaging timeline</summary>

| Phase | Scope | Outcome |
| :--- | :--- | :--- |
| **1–4** | FastAPI foundation, 32-listing catalog filter engine, local Qdrant RAG, LM Studio client | Implemented |
| **5–8** | LangGraph SQLite checkpointer, validated tool registry, lead scoring, conflict-free appointments | Implemented |
| **9–11** | Faster-Whisper + Piper TTS voice loop, browser Web Audio UI, customer memory, workflows | Implemented |
| **12–14** | Security headers, HMAC isolation, PII masking, observability dashboard, spoken contact formatter | Implemented |
| **14.1–14.3** | Telemetry audit, local LLM proxy isolation, 235-case evaluation baseline | Evaluated |
| **14.4** | Deterministic evidence gate, speech disfluency normalization, 53-case blind test | Evaluated |
| **14.5 / 14.5.1** | 230-case fresh held-out evaluation + harness/gold-label audit | Audited & rescored |
| **14.6–14.7** | Hybrid Dense + BM25 + RRF retrieval, 4-tier evidence model, claim validation | Evaluated |
| **14.8–14.9** | Adversarial legal & tenancy safety + cross-intent regulatory protection | Evaluated (`44/50` in 14.9) |
| **15** | Two-panel Warm Ivory / Lavender / Mint / Plum call & workflow UI (`backend/app/static/index.html`) | Implemented |
| **16** | Final frozen end-to-end evaluation (`315` independent cases + `15` isolation checks + `20` real voice turns + `15` TTS/STT clips) | Evaluated (zero stubs, DBs immutable) |
| **17** | Portfolio packaging, `PORTFOLIO_CASE_STUDY.md`, live UI screenshots, `.env.example` completion, Docker/Compose manifests | Packaged |

</details>

## License and Author

No `LICENSE` file is currently present in this repository.

- **Author**: Aryan Kumar
- **GitHub**: [https://github.com/ak7aryankuma/estatevoice-ai](https://github.com/ak7aryankuma/estatevoice-ai)

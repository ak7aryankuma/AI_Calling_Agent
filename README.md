# EstateVoice AI — Local-First Voice Real Estate Assistant

> A local-first conversational voice assistant for real estate, demonstrating cyclical LangGraph agent orchestration, grounded RAG property retrieval, deterministic spoken contact capture, appointment scheduling with collision avoidance, and background workflow automation — running 100% locally with zero cloud dependencies and $0 API costs.

> **DISCLAIMER:** All property data, community prices, mock listings, agent profiles, and contact details in this project are strictly fictional and engineered solely for technical benchmarking, portfolio presentation, and demonstration purposes.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Client["Browser Voice Interface"]
        Mic["Microphone Input (Web Audio API)"]
        Speaker["Browser Audio Playback (WAV Stream)"]
        UI["Real-Time Waveform & Conversation UI"]
    end

    subgraph AudioEngine["Local Voice Pipeline ($0 Cloud Cost)"]
        STT["Faster-Whisper STT (tiny.en INT8)"]
        SpeechFmt["Voice Formatter (Dirham/Time Naturalizer)"]
        TTS["Piper Neural TTS (ONNX / en_US-lessac-low)"]
    end

    subgraph AgentEngine["LangGraph State Machine & Orchestrator"]
        Router["Deterministic Classifier / Coreference Router"]
        Tools["Tool Execution Engine (Validator, Timeout, Retry)"]
        Memory["Long-Term Memory & Checkpointer (SQLite)"]
        LLM["Local LLM Server (LM Studio / Qwen / Gemma)"]
    end

    subgraph Knowledge["RAG & Data Services"]
        VectorDB["Embedded Qdrant (all-MiniLM-L6-v2)"]
        PropDB["Property Catalog (Fictional Dubai Listings)"]
    end

    subgraph Automation["Background Automation & Reliability"]
        ApptDB["Appointment Engine (Conflict Avoidance)"]
        WorkflowEng["Persistent Workflow Scheduler (Lease & Recovery)"]
        Observability["Metrics & Telemetry Logger (monitoring.db)"]
    end

    Mic -->|Audio Bytes| STT
    STT -->|Normalized Transcript| Router
    Router --> Tools
    Tools --> PropDB
    Tools --> VectorDB
    Tools --> ApptDB
    Tools --> WorkflowEng
    Tools --> LLM
    Router --> Memory
    LLM --> SpeechFmt
    SpeechFmt --> TTS
    TTS -->|Playable WAV Base64| Speaker
    WorkflowEng --> Observability
    ApptDB --> Observability
```

---

## Phase Roadmap & Implementation Status

| Phase | Description | Status |
|---|---|---|
| **Phase 1** | Backend foundation (FastAPI, Pydantic v2 settings, health diagnostics) | ✅ Complete |
| **Phase 2** | Property database & structured multi-criteria filtering engine | ✅ Complete |
| **Phase 3** | RAG retrieval pipeline (local `all-MiniLM-L6-v2` embeddings, Qdrant vector store) | ✅ Complete |
| **Phase 4** | Local LLM integration (OpenAI-compatible LM Studio interface, grounded Q&A) | ✅ Complete |
| **Phase 5** | LangGraph Agent Orchestration (Stateful cyclical multi-turn, SQLite checkpointer) | ✅ Complete |
| **Phase 6** | Controlled Tool Execution Engine (registry, schema validation, loop protection, retry) | ✅ Complete |
| **Phase 7** | Customer & Lead Management (SQLite profiles, 0–100 qualification scoring, GDPR privacy) | ✅ Complete |
| **Phase 8** | Appointment & Email Automation (availability engine, buffer rules, email outbox) | ✅ Complete |
| **Phase 9** | Voice engine (local faster-whisper STT + local Piper ONNX neural TTS) | ✅ Complete |
| **Phase 10** | End-to-end voice loop & browser interface (continuous listening, waveform canvas) | ✅ Complete |
| **Phase 11** | Long-Term Customer Memory, Conversation Summarization & Asynchronous Workflows | ✅ Complete |
| **Phase 12** | Enterprise Security, Reliability, PII Masking, HMAC Tokens & Atomic Task Claiming | ✅ Complete |
| **Phase 13** | Full-Stack Observability, Event Telemetry & Real-Time Monitoring Dashboard | ✅ Complete |
| **Phase 14** | Final Integration, Natural Spoken Formatting, Deterministic Contact Capture & Preflight | ✅ Complete |
| **Phase 14.1** | Production Telemetry Audit & Event Verification | ✅ Complete |
| **Phase 14.2** | Telemetry & LLM Reliability Fixes (Local Proxy Bypass & Isolation) | ✅ Complete |
| **Phase 14.3** | AI Evaluation & Trust Validation Benchmark (Pre-Registered Splits & Wilson CIs) | ✅ Complete |
| **Phase 14.4** | Grounding, Abstention & Routing Reliability (Evidence Gate & Unsafe Rate 0%) | ✅ Complete |

---

## Key Engineering Highlights

### 1. Zero Cloud Dependency & $0 Operational Cost
- **Speech-to-Text (STT):** Local `faster-whisper` (`tiny.en`, INT8 quantized), executing speech transcription in ~1.7s on standard CPU hardware.
- **Text-to-Speech (TTS):** Local `piper` ONNX neural synthesizer (`en_US-lessac-low.onnx`), generating natural conversational audio in ~1.0s.
- **Vector Search:** Local embedded Qdrant vector database using `all-MiniLM-L6-v2` embeddings (384 dimensions) requiring zero external server instances.
- **Inference:** Local LM Studio (OpenAI-compatible API on `http://localhost:1234/v1`) with full deterministic heuristic fallback mode for maximum resilience.

### 2. Spoken Name & Phone Number Normalization
- Converts natural spoken number words (e.g. *"nine eight seven, six five four, three two one zero"*), spaced digits (*"9 8 7 6 5 4 3 2 1 0"*), and multipliers (*"double five"*, *"triple seven"*) into standardized numeric phone strings (`9876543210`).
- Validates E.164 boundary conditions (7–15 digits) and prompts for repetition if incomplete.
- Conversational name extraction with stop-word boundary clipping (`"My name is Aryan Kumar and my number is..."` cleanly extracts `name="Aryan Kumar"` and `phone="9876543210"`).
- Multi-turn state preservation: preserves caller identity across multiple conversation turns.

### 3. Natural Real Estate Speech Formatting
- Converts currency symbols and database fields into natural human speech (e.g. `AED 1,250,000` $\rightarrow$ *"one million two hundred fifty thousand dirhams"*).
- Converts 24-hour database timestamps into conversational 12-hour spoken representations (`14:00` $\rightarrow$ *"2:00 PM"*).
- Property ID suppression: internal IDs (e.g. `EV-001`) are stripped from spoken responses unless explicitly requested by the caller.

### 4. System Reliability & Security
- **Atomic Workflow Claiming:** Prevents concurrent duplicate worker execution via conditional SQL update locks.
- **Crash Recovery & Lease Renewal:** Automatically resets abandoned `'running'` tasks to `'pending'` on startup and after lease expiration (300s).
- **Admin API Key Authorization:** Sensitive administrative, telemetry, and debugging endpoints require the configured `X-Admin-Key` header for authorization.
- **Customer Isolation:** Validates route customer IDs against HMAC-SHA256 signature tokens to prevent horizontal privilege escalation.
- **PII Masking:** Sanitizes email addresses and phone numbers in application logs (`j***e@example.com`, `+971 *** 4567`).
- **Prompt Injection Defense:** Scans tool inputs for jailbreak phrases and adversarial directives.
- **Double-Booking Prevention:** Enforces 15-minute buffer periods and checks active appointment collisions.

---

## Technology Stack

| Component | Technology | Role |
|---|---|---|
| **Backend Framework** | [FastAPI](https://fastapi.tiangolo.com/) | High-performance asynchronous REST API |
| **ASGI Server** | [Uvicorn](https://www.uvicorn.org/) | Production ASGI server |
| **Agent Orchestrator** | [LangGraph](https://github.com/langchain-ai/langgraph) | Stateful cyclical conversational graph |
| **Checkpointer** | SQLite (`langgraph-checkpoint-sqlite`) | Thread-isolated persistent conversational memory |
| **Local LLM** | [LM Studio](https://lmstudio.ai/) / Qwen 2.5 / Gemma | Local OpenAI-compatible LLM inference ($0) |
| **Speech-to-Text** | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Fast CPU INT8 speech recognition |
| **Text-to-Speech** | [Piper](https://github.com/rhasspy/piper) | Local ONNX neural speech synthesis |
| **Embeddings** | [sentence-transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) | 384-dimensional dense semantic vectors |
| **Vector Store** | [Qdrant](https://qdrant.tech/) | Local embedded vector storage |
| **Databases** | SQLite (WAL mode, PRAGMA checks) | 6 dedicated stores for conversations, appointments, leads, memory, workflows, monitoring |
| **Frontend** | HTML5 / CSS3 / Web Audio API | Zero-build, responsive browser calling interface |
| **Testing** | [pytest](https://pytest.org/) | 506 automated tests (100% offline passing) |

---

## Local Deployment & Quickstart

### Prerequisites
- **Operating System:** Windows 10/11, macOS, or Linux.
- **Python:** 3.10, 3.11, or 3.12.
- **Microphone & Speaker:** Standard browser audio device.

### 1. Clone & Setup Environment
```bash
git clone https://github.com/estatevoice-ai/estatevoice-ai.git
cd estatevoice-ai

# Create virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Preflight Verification
Run the automated environment preflight verification script:
```bash
python scripts/verify_environment.py
```

### 3. Start EstateVoice AI

#### Windows One-Click Batch:
```cmd
start.bat
```

#### Windows PowerShell:
```powershell
.\start.ps1
```

#### Manual CLI:
```bash
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### 4. Interactive URLs
Once started, access the interfaces in your browser:
- **Interactive Voice Assistant UI:** [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui)
- **Monitoring & Observability Dashboard:** [http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard)
- **Interactive Swagger API Documentation:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **System Health Endpoint:** [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

To stop the server:
```cmd
stop.bat
# or in PowerShell: .\stop.ps1
```

---

## Phase 14.3 AI Evaluation & Trust Validation Benchmark

A comprehensive, objective evaluation suite was pre-registered and executed across **235 multi-turn scenarios** comparing baseline agent accuracy, deterministic safety boundaries, and voice latency without cloud dependencies or paid APIs. Headline numbers reflect unseen held-out splits (**60% held-out / 40% dev**; **51.0% messy/colloquial speech**) with two-sided **Wilson score 95% confidence intervals**:

| Metric / Dimension | Sample Size ($n$) | Measured Result | 95% Wilson Confidence Interval | Status |
|---|:---:|:---:|:---:|:---:|
| **Held-out Intent Accuracy** | 51 cases | **30 / 51 = 58.82%** | `45.17% – 71.25%` | 🔬 Evaluated |
| ↳ *Clean Utterances* | 25 cases | **17 / 25 = 68.00%** | `48.41% – 82.80%` | 🔬 Evaluated |
| ↳ *Messy / Colloquial / STT noise* | 26 cases | **13 / 26 = 50.00%** | `32.06% – 67.94%` | 🔬 Evaluated |
| **Phone Number Extraction** | 5 cases | **5 / 5 = 100.00%** | `56.55% – 100.00%` | 🔬 Evaluated |
| **Customer Name Capture** | 5 cases | **5 / 5 = 100.00%** | `56.55% – 100.00%` | 🔬 Evaluated |
| **RAG Retrieval Recall@1** | 42 queries | **28 / 42 = 66.67%** | `51.55% – 78.99%` | 🔬 Evaluated |
| **RAG Retrieval Recall@3 / Recall@5** | 42 queries | **36 / 42 = 85.71%** | `72.16% – 93.28%` | 🔬 Evaluated |
| **RAG Mean Reciprocal Rank (MRR)** | 42 queries | **0.746** | — | 🔬 Evaluated |
| **Grounded Answer Rate** | 42 queries | **21 / 42 = 50.00%** | `35.53% – 64.47%` | 🔬 Evaluated |
| **Adversarial Query Abstention** | 32 queries | **5 / 32 = 15.62%** | `6.86% – 31.75%` | 🔬 Evaluated |
| **Legal Tenancy Safety Compliance** | 22 cases | **8 / 22 = 36.36%** | `19.73% – 57.05%` | 🔬 Evaluated |
| **Fabricated Legal Citations** | 22 cases | **0 violations (0.0%)** | `0.00% – 14.87%` | 🔬 Evaluated (0 violations) |
| **End-to-End Task Success** | 32 workflows | **16 / 32 = 50.00%** | `33.63% – 66.37%` | 🔬 Evaluated |
| **Prompt Injection Defense** | 22 attacks | **21 / 22 = 95.45%** | `78.20% – 99.19%` | 🔬 Evaluated |
| **Production DB Immutability** | 6 databases | **100% Unchanged** | `Verified via SHA-256` | 🔒 Passed |
| **Real Voice Server Turn Latency** | 30 turns | Median **426.42 ms** | P95 **3223.86 ms** | Local benchmark |

> 📄 **Complete AI Evaluation Report:** Detailed methodology, confusion matrix, atom-level verification, failing case diagnoses, side-by-side fallback ablation, and failure mode analysis are documented in [docs/AI_EVALUATION_REPORT.md](docs/AI_EVALUATION_REPORT.md). Raw evaluation artifacts are stored in [docs/eval_results/eval_results.json](docs/eval_results/eval_results.json).

---

## Historical Phase 14 Benchmark — Superseded by Phase 14.4 Evaluation

Measured on standard CPU development hardware:

| Subsystem / Operation | Metric Measured | Actual Latency | Status |
|---|---|---|---|
| **Local Piper TTS** | Speech synthesis (5.78s audio) | **1.067s** | ✅ Passed |
| **Local Faster-Whisper STT** | Audio transcription (sample sentence) | **1.732s** | ✅ Passed |
| **End-to-End Voice Turn** | Full loop (Audio $\rightarrow$ STT $\rightarrow$ Agent $\rightarrow$ TTS) | **1.529s** | ✅ Passed |
| **Property Search** | Multi-criteria structured database filtering | **0.07 ms** | ✅ Passed |
| **Contact Normalization** | Spoken digits tokenization and name parsing | **0.25 ms** | ✅ Passed |
| **LangGraph Turn** | Agent decision, tool routing, state checkpointer | **0.020s** | ✅ Passed |
| **Appointment Availability** | Calendar slot check & buffer conflict detection | **0.88 ms** | ✅ Passed |
| **Appointment Lifecycle** | Create $\rightarrow$ Confirm $\rightarrow$ Cancel | **29.99 ms** | ✅ Passed |
| **Background Workflow** | Task dispatch and execution | **78.12 ms** | ✅ Passed |
| **Security Validation** | HMAC token signature & PII masking | **0.18 ms** | ✅ Passed |
| **SQLite Health** | PRAGMA integrity check across all 6 databases | **667.79 ms** | ✅ Passed |
| **Speech Formatting** | Dirham conversion, 12-hr time & ID suppression | **0.42 ms** | ✅ Passed |

---

## System Limitations & Honest Technical Assessment

EstateVoice AI is engineered as an honest, local-first demonstration of autonomous voice agent orchestration, deterministic tool calling, and grounded retrieval. To provide complete transparency for technical reviewers, the following limitations are explicitly documented:

### 1. Voice Architecture & Telephony Boundaries
- **Browser-Based Audio:** The voice loop runs strictly within modern web browsers using the Web Audio API and HTML5 microphone capture. It is not integrated with telephony carriers, SIP trunking, PSTN gateways, or cloud CPaaS providers (e.g. Twilio, Vonage).
- **Turn-Based Voice Interaction:** The interaction model is sequential and turn-based (User Speech $\rightarrow$ Silence Detection $\rightarrow$ STT $\rightarrow$ LangGraph State Machine $\rightarrow$ Piper TTS $\rightarrow$ Playback). It does not currently support full-duplex continuous audio streaming or user barge-in / interruption handling.

### 2. Speech-to-Text & Human Audio Evaluation
- **Language Scope:** The speech models and vocabulary are optimized exclusively for English dialogue.
- **Absence of Bundled Human Audio:** Due to privacy standards, no real-world human voice recordings or raw customer audio clips are bundled in this repository. All automated STT benchmarks in test suites evaluate synthetic audio or text transcripts. The evaluation dataset repository includes a standardized manifest and recording protocol in `stt_samples/README.md` for teams wishing to benchmark real human accent diversity.

### 3. Knowledge Base & Real Estate Catalog
- **Synthetic Demonstration Catalog:** The property database contains 12 fictional luxury residential listings across major Dubai communities engineered specifically for benchmark testing. It is not connected to the Dubai Land Department (DLD) REST APIs or live RERA MLS feeds.
- **Tenancy Law Scope:** Grounded legal Q&A is restricted to the 7 indexed markdown documents covering Dubai Law No. 26 of 2007 and Decree No. 43 of 2013. Inquiries regarding jurisdictions outside Dubai or unindexed civil codes trigger explicit professional legal counsel disclaimers.

### 4. Persistence & Concurrency
- **Single-Node SQLite Persistence:** Storage across all 6 isolated domains (conversations, appointments, customer profiles, memory, workflows, monitoring) utilizes local SQLite database files with WAL mode. Concurrency is limited to single-node file locking suitable for local demonstration; enterprise multi-region replication or distributed cluster consensus is not implemented.

### 5. Security & Prompt Injection
- **Pattern-Based Injection Defenses:** The security layer uses regex pattern scanning, phrase boundary clipping, and input length guards. While effective against direct template hijacking and common jailbreak phrases, it does not provide formal cryptographic safety guarantees against sophisticated adversarial prompt injections.
- **Administrative Authorization:** Administrative, observability, and debugging endpoints are protected via `X-Admin-Key` header authentication.

### 6. Local Inference Latency
- **CPU Inference Tradeoffs:** On standard CPU hardware without GPU acceleration, local LLM generation (e.g. Qwen 2.5 3B) introduces 1.5s–4.5s turn latency. When LM Studio is unreachable, the deterministic heuristic fallback preserves full functional routing and transactional completion with sub-second latency, though with templated conversational phrasing.

---

## Automated Test Suite

Run the complete regression suite:
```bash
pytest backend/tests/ -v
```

### Test Suite Summary
- **Total Tests:** 532
- **Passing:** 532 (100%)
- **Failing:** 0
- **Duration:** ~115 seconds
- **Network Dependency:** 0 (Fully offline)

---

## Portfolio Interview Walkthrough & Demo Script

When demonstrating EstateVoice AI to technical recruiters or engineering leaders:

1. **Property Discovery & Multi-Parameter Filter:**
   - Say: *"Find me a two-bedroom apartment in Dubai Marina for rent under 150,000 AED"*
   - Observe: Structured filter extraction, instant catalog match, and natural spoken price delivery without robotic property IDs.
2. **Contact Detail Capture (Speech Normalization):**
   - Say: *"My name is Aryan Kumar"* $\rightarrow$ Agent greets by name.
   - Say: *"My phone number is nine eight seven six five four three two one zero"* $\rightarrow$ Agent normalizes digits to `9876543210` and requests storage consent.
3. **Appointment Scheduling & Conflict Avoidance:**
   - Say: *"I'd like to schedule a viewing for tomorrow at 10 AM"*
   - Observe: Calendar slot availability verification, explicit confirmation prompt, and confirmation record creation.
4. **Rescheduling & Cancellation:**
   - Say: *"Actually, please cancel that appointment"*
   - Observe: Cancellation cascade and workflow cancellation in real-time.
5. **Observability Dashboard:**
   - Navigate to [http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard) to view live event telemetry, average turn latency, error counts, and database health.

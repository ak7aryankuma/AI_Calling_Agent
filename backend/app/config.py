import os
from functools import lru_cache
from typing import List
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def resolve_project_path(path: str) -> str:
    """
    Resolves relative file/directory paths against the project root repository directory
    so they work consistently regardless of which working directory uvicorn or pytest is executed from.
    """
    if not path:
        return path
    if os.path.isabs(path):
        return os.path.normpath(path)
    # Check if exists in current working directory
    if os.path.exists(path):
        return os.path.abspath(path)
    # Check if exists in project root
    candidate = os.path.join(PROJECT_ROOT, path)
    if os.path.exists(candidate):
        return os.path.abspath(candidate)
    # Default to candidate in project root
    return os.path.abspath(candidate)


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "EstateVoice AI"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # ── LLM (LM Studio Local Inference) ──────────────────────────────────────
    llm_base_url: str = "http://127.0.0.1:1234/v1"
    llm_model: str = "qwen2.5-vl-3b-instruct"
    llm_api_key: str = "lm-studio"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 700
    llm_timeout: float = 120.0

    # ── Agent Orchestration (Phase 5 & 6) ─────────────────────────────────────
    agent_history_limit: int = 10
    agent_db_path: str = "data/agent_conversations.db"

    # ── RAG & Grounding Evidence Gate (Phase 14.4) ─────────────────────────────
    rag_similarity_threshold: float = 0.60
    rag_min_relevant_chunks: int = 1
    rag_high_confidence_threshold: float = 0.75
    evidence_gate_strict: bool = True

    # ── Customer & Lead Management (Phase 7) ──────────────────────────────────
    customer_db_path: str = "data/customer_profiles.db"

    # ── Appointment & Email Automation (Phase 8) ──────────────────────────────
    appointment_db_path: str = "data/appointments.db"
    business_days: List[int] = [0, 1, 2, 3, 4, 5]  # Mon=0 .. Sat=5
    business_start_hour: int = 9
    business_end_hour: int = 18
    default_appointment_duration: int = 30  # minutes
    appointment_buffer_minutes: int = 15

    # ── Memory & Workflow (Phase 11) ──────────────────────────────────────────
    memory_db_path: str = "data/memory.db"
    memory_summary_threshold: int = 15
    inactive_lead_days: int = 7
    workflow_db_path: str = "data/workflows.db"
    workflow_polling_interval: int = 60
    workflow_max_retries: int = 3

    # ── Security & Reliability (Phase 12 & 13) ───────────────────────────────
    admin_api_key: str = ""  # Optional local admin key; when blank, open for demo
    max_request_body_bytes: int = 25 * 1024 * 1024  # 25 MB max body
    enable_request_logging: bool = True
    monitoring_db_path: str = "data/monitoring.db"

    # ── Local Voice Engine (Phase 9) ──────────────────────────────────────────
    stt_model: str = "tiny.en"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_download_root: str = "data/models/whisper"

    tts_engine: str = "piper"
    tts_model_path: str = "data/models/piper/en/en_US/lessac/low/en_US-lessac-low.onnx"
    tts_sample_rate: int = 16000
    tts_length_scale: float = 1.06  # Pacing factor: 1.06 delivers calm, natural consultant pacing
    tts_noise_scale: float = 0.667  # Natural phoneme variability
    tts_noise_w_scale: float = 0.8  # Natural phoneme duration variability
    tts_volume: float = 1.0

    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_recording_duration: float = 5.0

    @field_validator(
        "agent_db_path",
        "customer_db_path",
        "appointment_db_path",
        "memory_db_path",
        "workflow_db_path",
        "monitoring_db_path",
        "stt_download_root",
        "tts_model_path",
        mode="after",
    )
    @classmethod
    def _resolve_paths(cls, v: str) -> str:
        return resolve_project_path(v)


@lru_cache
def get_settings() -> Settings:
    """Return a cached instance of the application settings."""
    return Settings()

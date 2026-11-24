"""Services package for EstateVoice AI."""

from app.services.customer_service import (
    anonymize_customer,
    calculate_lead_score,
    create_customer,
    create_escalation,
    get_customer_by_conversation_id,
    get_customer_by_id,
    get_escalation_by_id,
    init_customer_db,
    list_escalations,
    mask_pii,
    update_customer,
    update_escalation,
)
from app.services.llm_service import LLMService, get_llm_service
from app.services.property_service import get_property_by_id, search_properties
from app.services.appointment_service import (
    cancel_appointment,
    check_availability,
    confirm_appointment,
    create_appointment,
    generate_confirmation_email,
    get_alternative_slots,
    get_appointment_by_id,
    get_appointments_by_conversation,
    get_appointments_by_customer,
    get_email_by_id,
    get_emails_by_appointment,
    init_appointment_db,
    parse_appointment_datetime,
    reschedule_appointment,
)
from app.services.stt_service import STTService, get_stt_service
from app.services.tts_service import TTSService, get_tts_service
from app.services.audio_recorder import AudioRecorder, get_audio_recorder
from app.services.voice_service import VoiceService, get_voice_service
from app.services.voice_orchestrator import VoiceOrchestrator, get_voice_orchestrator

__all__ = [
    "search_properties",
    "get_property_by_id",
    "LLMService",
    "get_llm_service",
    "init_customer_db",
    "create_customer",
    "get_customer_id",
    "get_customer_by_id",
    "get_customer_by_conversation_id",
    "update_customer",
    "anonymize_customer",
    "calculate_lead_score",
    "create_escalation",
    "get_escalation_by_id",
    "update_escalation",
    "list_escalations",
    "mask_pii",
    "init_appointment_db",
    "parse_appointment_datetime",
    "check_availability",
    "get_alternative_slots",
    "create_appointment",
    "confirm_appointment",
    "reschedule_appointment",
    "cancel_appointment",
    "get_appointment_by_id",
    "get_appointments_by_customer",
    "get_appointments_by_conversation",
    "generate_confirmation_email",
    "get_email_by_id",
    "get_emails_by_appointment",
    "STTService",
    "get_stt_service",
    "TTSService",
    "get_tts_service",
    "AudioRecorder",
    "get_audio_recorder",
    "VoiceService",
    "get_voice_service",
    "VoiceOrchestrator",
    "get_voice_orchestrator",
]

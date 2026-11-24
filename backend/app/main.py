"""
EstateVoice AI — FastAPI application entry point.

Phase 1: Backend foundation.
Phase 2: Property knowledge base API.
"""

import os
import time
import uuid
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.api.properties import router as properties_router
from app.api.rag import router as rag_router
from app.api.agent import router as agent_router
from app.api.customers import router as customers_router
from app.api.leads import router as leads_router
from app.api.escalations import router as escalations_router
from app.api.appointments import router as appointments_router
from app.api.voice import router as voice_router
from app.api.customers_memory import router as customers_memory_router
from app.api.workflows import router as workflows_router
from app.api.monitoring import router as monitoring_router, get_monitoring_dashboard_ui
from app.services.diagnostics_service import check_all_databases
from app.services.security import mask_pii_text, validate_production_security_startup
from app.services.observability_service import init_monitoring_db, record_event

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="A local, RAG-powered real estate voice assistant.",
)


@app.on_event("startup")
async def startup_security_and_observability():
    """Verify security prerequisites and initialize monitoring database."""
    validate_production_security_startup()
    init_monitoring_db()
    from app.services.memory_service import init_memory_db
    init_memory_db()


# ---------------------------------------------------------------------------
# Security & Observability Middleware (Phase 12 & 13)
# ---------------------------------------------------------------------------
@app.middleware("http")
async def security_and_observability_middleware(request: Request, call_next):
    # Correlation ID
    correlation_id = request.headers.get("X-Correlation-ID") or f"req-{uuid.uuid4().hex[:10]}"
    request.state.correlation_id = correlation_id

    # Request size limit check
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > settings.max_request_body_bytes:
        return JSONResponse(
            status_code=413,
            content={"detail": "Request entity too large."},
            headers={"X-Correlation-ID": correlation_id},
        )

    t0 = time.perf_counter()
    try:
        response: Response = await call_next(request)
        elapsed = round(time.perf_counter() - t0, 4)
        response.headers["X-Correlation-ID"] = correlation_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Process-Time"] = str(elapsed)

        # Phase 13 Centralized API observability event logging
        try:
            record_event(
                category="api",
                event_type="request_completed",
                duration_ms=elapsed * 1000.0,
                status="success" if response.status_code < 400 else ("warning" if response.status_code < 500 else "error"),
                correlation_id=correlation_id,
                payload={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                },
            )
        except Exception:
            pass

        return response
    except Exception as exc:
        # Prevent stack trace leakage in API responses
        elapsed = round(time.perf_counter() - t0, 4)
        safe_msg = mask_pii_text(str(exc))

        try:
            record_event(
                category="api",
                event_type="request_error",
                duration_ms=elapsed * 1000.0,
                status="error",
                correlation_id=correlation_id,
                payload={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                },
                error_message=safe_msg,
            )
        except Exception:
            pass

        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error occurred.",
                "correlation_id": correlation_id,
                "error_hint": safe_msg if settings.debug else "Contact support with correlation ID.",
            },
            headers={
                "X-Correlation-ID": correlation_id,
                "X-Process-Time": str(elapsed),
            },
        )


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(properties_router)
app.include_router(rag_router)
app.include_router(agent_router)
app.include_router(customers_router)
app.include_router(leads_router)
app.include_router(escalations_router)
app.include_router(appointments_router)
app.include_router(voice_router)
app.include_router(customers_memory_router)  # Memory subsystem router
app.include_router(workflows_router)  # Workflow automation router
app.include_router(monitoring_router)  # Observability, metrics & monitoring router


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.exists(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/ui", tags=["UI"], include_in_schema=False)
@app.get("/voice-assistant", tags=["UI"], include_in_schema=False)
def serve_voice_ui():
    """Serves the interactive browser voice assistant interface."""
    index_file = os.path.join(_STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file, media_type="text/html")
    return {"message": "Voice UI template not found."}


@app.get("/dashboard", tags=["UI"], include_in_schema=False)
@app.get("/monitoring-ui", tags=["UI"], include_in_schema=False)
def serve_monitoring_ui():
    """Serves the interactive system observability & monitoring dashboard."""
    return get_monitoring_dashboard_ui()


@app.get("/health", tags=["System"])
def health_check():
    """Return the current health and database integrity status of the application."""
    db_report = check_all_databases()
    return {
        "status": "ok" if db_report["overall_status"] == "ok" else "degraded",
        "app": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "databases": db_report["databases"],
    }


@app.get("/", tags=["System"])
def root():
    """Root endpoint — quick sanity check."""
    return {"message": f"Welcome to {settings.app_name}. Visit /docs for the API."}

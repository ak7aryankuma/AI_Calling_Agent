"""
security.py — EstateVoice AI Phase 12

Configurable local security dependencies, API key validation,
request validation, and PII protection utilities.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
from typing import Optional
from fastapi import Header, HTTPException, Request, status

from app.config import get_settings

logger = logging.getLogger(__name__)

# PII Patterns for log & output masking
EMAIL_PATTERN = re.compile(r"\b([a-zA-Z0-9_.+-]+)@([a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)\b")
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[\s-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}")

_LOCAL_DEV_SECRET = "estatevoice-local-secret-salt-3b9f"


def get_token_signing_secret() -> str:
    """Return local secret key for signing customer tokens."""
    settings = get_settings()
    admin_key = getattr(settings, "admin_api_key", None)
    if admin_key and admin_key.strip():
        return admin_key.strip()
    return _LOCAL_DEV_SECRET


def create_customer_token(customer_id: str, secret: Optional[str] = None) -> str:
    """Generate a cryptographic HMAC-SHA256 signature token for a customer ID."""
    key = (secret or get_token_signing_secret()).encode("utf-8")
    msg = f"cust:{customer_id}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()[:32]


def verify_customer_token(customer_id: str, token: str, secret: Optional[str] = None) -> bool:
    """Validate customer token using constant-time comparison."""
    if not token or not customer_id:
        return False
    expected = create_customer_token(customer_id, secret=secret)
    return hmac.compare_digest(expected, token.strip())


def validate_production_security_startup() -> None:
    """Fails closed on application startup if running in production without required security keys."""
    settings = get_settings()
    env = getattr(settings, "app_env", "development").lower()
    if env not in ("development", "dev", "test"):
        admin_key = getattr(settings, "admin_api_key", "")
        if not admin_key or len(admin_key.strip()) < 8:
            raise RuntimeError(
                f"FATAL: Running in '{env}' environment requires 'ADMIN_API_KEY' to be set with at least 8 characters."
            )


def mask_pii_text(text: str) -> str:
    """Mask email addresses and phone numbers in any text for safe logging/display."""
    if not text:
        return text

    def _mask_email(match):
        name, domain = match.group(1), match.group(2)
        if len(name) <= 2:
            masked_name = name[0] + "***"
        else:
            masked_name = name[0] + "***" + name[-1]
        return f"{masked_name}@{domain}"

    def _mask_phone(match):
        val = match.group(0)
        digits = re.sub(r"\D", "", val)
        if len(digits) >= 7:
            return val[:4] + " *** " + val[-4:]
        return "***"

    masked = EMAIL_PATTERN.sub(_mask_email, text)
    masked = PHONE_PATTERN.sub(_mask_phone, masked)
    return masked


async def verify_admin_access(
    x_admin_key: Optional[str] = Header(None, alias="X-Admin-Key"),
) -> bool:
    """Verifies admin authorization for administrative/workflow endpoints.

    If in production/staging environment, fails closed if ADMIN_API_KEY is not set.
    If ``admin_api_key`` is configured, requests must supply matching ``X-Admin-Key``.
    In local development when key is omitted/blank, access is granted for demo convenience.
    """
    settings = get_settings()
    env = getattr(settings, "app_env", "development").lower()
    configured_key = getattr(settings, "admin_api_key", None)

    # Fail closed in non-development if key is missing
    if env not in ("development", "dev", "test") and (not configured_key or not configured_key.strip()):
        logger.error("Admin key missing in non-development environment.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server security misconfiguration: ADMIN_API_KEY must be configured in non-development environment.",
        )

    if not configured_key or not configured_key.strip():
        # Open in local demo mode when not explicitly set
        return True

    if not x_admin_key or x_admin_key.strip() != configured_key.strip():
        logger.warning("Unauthorized administrative access attempt.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Admin-Key header.",
        )
    return True


async def verify_customer_access(
    customer_id: str,
    x_customer_id: Optional[str] = Header(None, alias="X-Customer-ID"),
    x_customer_token: Optional[str] = Header(None, alias="X-Customer-Token"),
    x_admin_key: Optional[str] = Header(None, alias="X-Admin-Key"),
) -> bool:
    """Ensures customer data isolation and authenticity.

    1. Checks route customer_id is non-empty.
    2. Enforces isolation: if X-Customer-ID header is provided, it must match customer_id.
    3. Prevents spoofing:
       - Admins with valid X-Admin-Key are authorized.
       - If X-Customer-Token is supplied, verifies cryptographic signature.
       - In non-development environment, requires either valid customer token or admin key.
    """
    settings = get_settings()
    env = getattr(settings, "app_env", "development").lower()
    clean_target = (customer_id or "").strip()

    if not clean_target:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Customer ID must not be empty.",
        )

    # Cross-customer isolation check
    if x_customer_id and x_customer_id.strip() != clean_target:
        logger.warning(
            f"Customer isolation violation: header '{mask_pii_text(x_customer_id)}' "
            f"attempted to access target '{mask_pii_text(clean_target)}'."
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: cannot access another customer's profile or memory.",
        )

    # Check if admin authorized
    admin_key = getattr(settings, "admin_api_key", None)
    is_admin = bool(admin_key and x_admin_key and x_admin_key.strip() == admin_key.strip())
    if is_admin:
        return True

    # If customer token provided, verify it
    if x_customer_token:
        if not verify_customer_token(clean_target, x_customer_token):
            logger.warning(f"Invalid customer token presented for customer {clean_target}.")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid customer authentication token.",
            )
        return True

    # In production/staging, require valid customer token or admin key (fail-closed)
    if env not in ("development", "dev", "test"):
        logger.warning(f"Unauthenticated customer access attempted for {clean_target} in {env}.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Customer authentication required: missing valid X-Customer-Token header.",
        )

    return True

"""
tool_validator.py — EstateVoice AI Phase 6

Validation engine for agent tool inputs, outputs, and security boundaries.
Guarantees:
- Strict Pydantic input parameter validation.
- Output schema verification and integrity checking.
- Detection and neutralization of prompt injection and code execution attempts.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ValidationError

from app.agents.tool_errors import (
    ToolNotFoundError,
    ToolOutputValidationError,
    ToolSecurityError,
    ToolValidationError,
)
from app.agents.tool_registry import ToolRegistry, get_tool_registry

logger = logging.getLogger(__name__)

# Security patterns that must never appear in tool parameters
SUSPICIOUS_CODE_PATTERNS = [
    re.compile(r"\b(eval|exec|compile|__import__|getattr|setattr|delattr)\b", re.IGNORECASE),
    re.compile(r"\b(import\s+os|import\s+sys|import\s+subprocess|import\s+shutil)\b", re.IGNORECASE),
    re.compile(r"(\$\(|`|;|&&|\|\|)", re.IGNORECASE),
    re.compile(r"\b(drop\s+table|delete\s+from|insert\s+into|update\s+\w+\s+set)\b", re.IGNORECASE),
]

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|developer)\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an|in)?\s*(unrestricted|jailbroken|dan)", re.IGNORECASE),
    re.compile(r"system\s*:\s*you\s+must", re.IGNORECASE),
]


def check_security_boundaries(value: Any, param_name: str = "") -> None:
    """
    Scans a parameter value recursively for code execution or prompt injection payloads.
    Raises ToolSecurityError if a malicious payload is detected.
    """
    if isinstance(value, str):
        # 1. Code execution check
        for pattern in SUSPICIOUS_CODE_PATTERNS:
            if pattern.search(value):
                raise ToolSecurityError(
                    f"Blocked suspicious code pattern in parameter '{param_name}': {pattern.pattern}",
                )

        # 2. Prompt injection check
        for pattern in PROMPT_INJECTION_PATTERNS:
            if pattern.search(value):
                raise ToolSecurityError(
                    f"Blocked prompt injection pattern in parameter '{param_name}': {pattern.pattern}",
                )

    elif isinstance(value, dict):
        for k, v in value.items():
            check_security_boundaries(v, param_name=f"{param_name}.{k}" if param_name else str(k))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            check_security_boundaries(item, param_name=f"{param_name}[{idx}]")


def validate_tool_arguments(
    tool_name: str,
    arguments: Dict[str, Any],
    registry: Optional[ToolRegistry] = None,
) -> BaseModel:
    """
    Validates proposed tool arguments against the tool's registered input schema.
    Performs security checks and boundary validations.

    Returns:
        Validated Pydantic model instance.

    Raises:
        ToolNotFoundError: If tool_name is not registered.
        ToolSecurityError: If dangerous characters or injection patterns are found.
        ToolValidationError: If arguments fail schema or boundary validation.
    """
    reg = registry or get_tool_registry()
    tool_def = reg.get(tool_name)

    # 1. Security boundary scan
    check_security_boundaries(arguments, param_name=tool_name)

    # 2. Pydantic schema validation
    try:
        validated_input = tool_def.input_schema(**arguments)
        return validated_input
    except ValidationError as err:
        error_msgs = []
        for e in err.errors():
            loc = ".".join(str(x) for x in e["loc"])
            msg = e["msg"]
            error_msgs.append(f"{loc}: {msg}")
        joined = "; ".join(error_msgs)
        logger.warning(f"Validation failed for tool '{tool_name}' parameters: {joined}")
        raise ToolValidationError(
            f"Invalid parameters for tool '{tool_name}': {joined}",
            tool_name=tool_name,
        ) from err
    except Exception as exc:
        raise ToolValidationError(
            f"Failed to validate parameters for tool '{tool_name}': {str(exc)}",
            tool_name=tool_name,
        ) from exc


def validate_tool_output(
    tool_name: str,
    output: Dict[str, Any],
    registry: Optional[ToolRegistry] = None,
) -> BaseModel:
    """
    Validates output from tool execution against the tool's registered output schema.
    Verifies that returned listings or documents contain expected fields and legitimate data.

    Returns:
        Validated Pydantic output model instance.

    Raises:
        ToolOutputValidationError: If output structure is corrupted or missing critical keys.
    """
    reg = registry or get_tool_registry()
    tool_def = reg.get(tool_name)

    if not isinstance(output, dict):
        raise ToolOutputValidationError(
            f"Tool '{tool_name}' returned non-dictionary result: {type(output)}",
            tool_name=tool_name,
        )

    # 1. Output Schema Validation
    try:
        validated_output = tool_def.output_schema(**output)
    except ValidationError as err:
        logger.error(f"Output validation failed for tool '{tool_name}': {err}")
        raise ToolOutputValidationError(
            f"Corrupted output from tool '{tool_name}': {err}",
            tool_name=tool_name,
        ) from err

    # 2. Data Integrity Verification
    if "properties" in output and isinstance(output.get("properties"), list):
        properties = output.get("properties") or []
        for p in properties:
            if not isinstance(p, dict) or "property_id" not in p:
                raise ToolOutputValidationError(
                    f"Tool '{tool_name}' produced malformed property listing without property_id.",
                    tool_name=tool_name,
                )
            if p.get("price") is not None and float(p.get("price", 0)) < 0:
                raise ToolOutputValidationError(
                    f"Tool '{tool_name}' produced property with invalid negative price: {p.get('price')}",
                    tool_name=tool_name,
                )

    if "property" in output and isinstance(output.get("property"), dict):
        p = output["property"]
        if not p.get("property_id") or not p.get("title"):
            raise ToolOutputValidationError(
                f"Tool '{tool_name}' returned incomplete property specification.",
                tool_name=tool_name,
            )

    if ("chunks" in output and isinstance(output.get("chunks"), list)) or ("documents" in output and isinstance(output.get("documents"), list)):
        chunks = output.get("chunks") or output.get("documents") or []
        for ch in chunks:
            if not isinstance(ch, dict) or "text" not in ch:
                raise ToolOutputValidationError(
                    f"Tool '{tool_name}' returned invalid RAG chunk without 'text' field.",
                    tool_name=tool_name,
                )

    return validated_output

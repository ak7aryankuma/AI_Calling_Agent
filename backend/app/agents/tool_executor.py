"""
tool_executor.py — EstateVoice AI Phase 6

Safe, controlled execution engine for agent tools.
Features:
- Schema and security validation before execution.
- Configurable timeout and transient retry policy.
- Dependent vs. independent multi-tool orchestration.
- Loop prevention (max tool calls per turn limit).
- In-turn result deduplication to prevent redundant calls.
- Partial failure recovery (returns successful results alongside failure reasons).
- Granular telemetry recording (latencies, retries, validation status).
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.agents.tool_errors import (
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolOutputValidationError,
    ToolSecurityError,
    ToolTimeoutError,
    ToolValidationError,
)
from app.agents.tool_registry import ToolRegistry, get_tool_registry
from app.agents.tool_validator import validate_tool_arguments, validate_tool_output

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS_PER_TURN = 4


# ---------------------------------------------------------------------------
# Telemetry Models
# ---------------------------------------------------------------------------

class ToolExecutionRecord(BaseModel):
    """Detailed record of an individual tool execution turn."""

    tool_name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    status: str = "success"  # "success", "failed", "retried", "skipped"
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    duration_seconds: float = 0.0
    retry_count: int = 0


class MultiToolExecutionSummary(BaseModel):
    """Aggregated outcome of multi-tool plan execution."""

    total_tools: int = 0
    successful_tools: int = 0
    failed_tools: int = 0
    records: List[ToolExecutionRecord] = Field(default_factory=list)
    combined_properties: List[Dict[str, Any]] = Field(default_factory=list)
    combined_documents: List[Dict[str, Any]] = Field(default_factory=list)
    active_property_id: Optional[str] = None
    total_duration_seconds: float = 0.0
    partial_failure: bool = False
    failure_explanation: Optional[str] = None


# ---------------------------------------------------------------------------
# Single Tool Execution
# ---------------------------------------------------------------------------

def execute_single_tool(
    tool_name: str,
    parameters: Dict[str, Any],
    registry: Optional[ToolRegistry] = None,
    timeout_override: Optional[float] = None,
) -> ToolExecutionRecord:
    """
    Validates arguments and executes a single registered tool with retry protection
    and output verification.
    """
    start_t = time.perf_counter()
    reg = registry or get_tool_registry()

    # 1. Resolve Tool Definition
    try:
        tool_def = reg.get(tool_name)
    except ToolNotFoundError as exc:
        elapsed = time.perf_counter() - start_t
        return ToolExecutionRecord(
            tool_name=tool_name,
            parameters=parameters,
            status="failed",
            error=str(exc),
            duration_seconds=round(elapsed, 3),
        )

    # 2. Validate Input Parameters & Security Boundaries
    try:
        validated_input = validate_tool_arguments(tool_name, parameters, registry=reg)
        clean_params = validated_input.model_dump(exclude_none=True)
    except (ToolValidationError, ToolSecurityError) as exc:
        elapsed = time.perf_counter() - start_t
        logger.warning(f"Tool '{tool_name}' rejected invalid parameters: {exc}")
        return ToolExecutionRecord(
            tool_name=tool_name,
            parameters=parameters,
            status="failed",
            error=str(exc),
            duration_seconds=round(elapsed, 3),
        )

    # 3. Execution with Retry Policy
    timeout_limit = timeout_override or tool_def.timeout_seconds
    max_retries = tool_def.max_retries
    retries_used = 0
    last_error: Optional[Exception] = None
    raw_result: Optional[Dict[str, Any]] = None

    for attempt in range(max_retries + 1):
        try:
            # Execute within timeout thread
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(tool_def.func, **clean_params)
                raw_result = future.result(timeout=timeout_limit)

            # Success
            break

        except concurrent.futures.TimeoutError:
            retries_used += 1
            last_error = ToolTimeoutError(
                f"Tool '{tool_name}' timed out after {timeout_limit}s.",
                tool_name=tool_name,
            )
            logger.warning(f"Timeout on tool '{tool_name}' (attempt {attempt + 1}/{max_retries + 1})")
        except Exception as exc:
            retries_used += 1
            last_error = ToolExecutionError(
                f"Execution failed for tool '{tool_name}': {str(exc)}",
                tool_name=tool_name,
            )
            logger.warning(f"Execution error on tool '{tool_name}' (attempt {attempt + 1}): {exc}")

        if attempt < max_retries:
            time.sleep(0.1 * (attempt + 1))  # Short backoff

    elapsed = time.perf_counter() - start_t

    # Handle final failure if no result was produced
    if raw_result is None:
        err_msg = str(last_error) if last_error else "Tool execution produced no output."
        return ToolExecutionRecord(
            tool_name=tool_name,
            parameters=clean_params,
            status="failed",
            error=err_msg,
            duration_seconds=round(elapsed, 3),
            retry_count=retries_used,
        )

    # 4. Validate Output Schema & Integrity
    try:
        _ = validate_tool_output(tool_name, raw_result, registry=reg)
    except ToolOutputValidationError as exc:
        logger.error(f"Integrity validation failed for tool '{tool_name}': {exc}")
        return ToolExecutionRecord(
            tool_name=tool_name,
            parameters=clean_params,
            status="failed",
            error=str(exc),
            duration_seconds=round(elapsed, 3),
            retry_count=retries_used,
        )

    return ToolExecutionRecord(
        tool_name=tool_name,
        parameters=clean_params,
        status="retried" if retries_used > 0 else "success",
        result=raw_result,
        duration_seconds=round(elapsed, 3),
        retry_count=retries_used,
    )


# ---------------------------------------------------------------------------
# Multi-Tool Plan Execution
# ---------------------------------------------------------------------------

def execute_tool_plan(
    tool_calls: List[Dict[str, Any]],
    registry: Optional[ToolRegistry] = None,
    current_active_property_id: Optional[str] = None,
) -> MultiToolExecutionSummary:
    """
    Executes a structured sequence of tool calls with dependency resolution,
    in-turn deduplication, and loop protection.

    Each item in tool_calls:
        {
            "tool_name": str,
            "parameters": dict,
            "depends_on": Optional[str],
            "reason": Optional[str]
        }
    """
    total_start = time.perf_counter()
    reg = registry or get_tool_registry()

    summary = MultiToolExecutionSummary(total_tools=len(tool_calls))
    active_property_id = current_active_property_id
    executed_dedup_cache: Dict[str, ToolExecutionRecord] = {}
    completed_tool_names: Dict[str, ToolExecutionRecord] = {}

    # Enforce loop protection
    capped_calls = tool_calls[:MAX_TOOL_CALLS_PER_TURN]
    if len(tool_calls) > MAX_TOOL_CALLS_PER_TURN:
        logger.warning(
            f"Tool plan exceeded maximum limit ({len(tool_calls)} > {MAX_TOOL_CALLS_PER_TURN}); capping calls."
        )

    for item in capped_calls:
        tool_name = item.get("tool_name", "")
        params = dict(item.get("parameters") or {})
        depends_on = item.get("depends_on")

        # 1. Dependency Resolution
        if depends_on:
            parent_record = completed_tool_names.get(depends_on)
            if not parent_record or parent_record.status == "failed":
                rec = ToolExecutionRecord(
                    tool_name=tool_name,
                    parameters=params,
                    status="skipped",
                    error=f"Dependency '{depends_on}' failed or was not executed.",
                )
                summary.records.append(rec)
                summary.failed_tools += 1
                continue

            # Inject active property ID into dependent lookup if needed
            if tool_name == "property_details" and not params.get("property_id") and active_property_id:
                params["property_id"] = active_property_id

        # 2. In-Turn Deduplication Check
        cache_key = f"{tool_name}:{sorted(params.items())}"
        if cache_key in executed_dedup_cache:
            cached_rec = executed_dedup_cache[cache_key]
            logger.info(f"Reusing in-turn cached result for {tool_name}")
            summary.records.append(cached_rec)
            if cached_rec.status in ("success", "retried"):
                summary.successful_tools += 1
            else:
                summary.failed_tools += 1
            continue

        # 3. Execute Single Tool
        rec = execute_single_tool(tool_name, params, registry=reg)
        summary.records.append(rec)
        executed_dedup_cache[cache_key] = rec
        completed_tool_names[tool_name] = rec

        if rec.status in ("success", "retried"):
            summary.successful_tools += 1
            result = rec.result or {}

            # Aggregate properties
            if "properties" in result and isinstance(result["properties"], list):
                summary.combined_properties.extend(result["properties"])
                if len(result["properties"]) == 1:
                    active_property_id = result["properties"][0].get("property_id")

            if "property" in result and isinstance(result["property"], dict):
                p = result["property"]
                summary.combined_properties.append(p)
                active_property_id = p.get("property_id")

            # Aggregate documents
            if "chunks" in result and isinstance(result["chunks"], list):
                summary.combined_documents.extend(result["chunks"])
            elif "documents" in result and isinstance(result["documents"], list):
                summary.combined_documents.extend(result["documents"])

        else:
            summary.failed_tools += 1

    summary.active_property_id = active_property_id
    summary.total_duration_seconds = round(time.perf_counter() - total_start, 3)

    # 4. Partial Failure Assessment
    if summary.successful_tools > 0 and summary.failed_tools > 0:
        summary.partial_failure = True
        failed_names = [r.tool_name for r in summary.records if r.status in ("failed", "skipped")]
        summary.failure_explanation = (
            f"Some information could not be retrieved ({', '.join(failed_names)}). "
            f"Presenting verified results from successfully executed tools."
        )

    return summary

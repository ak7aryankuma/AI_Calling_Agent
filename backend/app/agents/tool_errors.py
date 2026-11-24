"""
tool_errors.py — EstateVoice AI Phase 6

Granular exception hierarchy for safe, observable agent tool execution.
"""

from typing import Optional


class ToolError(Exception):
    """Base exception for all agent tool-related errors."""

    def __init__(self, message: str, tool_name: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.tool_name = tool_name

    def __str__(self) -> str:
        if self.tool_name:
            return f"[{self.tool_name}] {self.message}"
        return self.message


class ToolNotFoundError(ToolError):
    """Raised when an unregistered tool name is requested."""
    pass


class ToolValidationError(ToolError):
    """Raised when input parameters fail schema, boundary, or type validation."""
    pass


class ToolExecutionError(ToolError):
    """Raised when internal tool execution fails."""
    pass


class ToolTimeoutError(ToolError):
    """Raised when tool execution exceeds the configured timeout."""
    pass


class ToolOutputValidationError(ToolError):
    """Raised when tool output fails integrity or schema verification."""
    pass


class ToolSecurityError(ToolError):
    """Raised when prompt injection, unauthorized code, or security boundaries are violated."""
    pass

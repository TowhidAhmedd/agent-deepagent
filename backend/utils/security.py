"""
AgentForge AI — Security Utilities
Input validation, rate limiting helpers, and sanitization.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Maximum input lengths
MAX_QUERY_LEN = 4000
MAX_SESSION_ID_LEN = 64
ALLOWED_SESSION_PATTERN = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")

# Prompt injection patterns to block
_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bignore\b.{0,30}\binstructions\b",
        r"\byou are now\b",
        r"\bdisregard\b.{0,30}\b(your|all|previous|instructions)\b",
        r"\bsystem prompt\b",
        r"<\|.*?\|>",          # token-injection style
        r"\[INST\].*?\[/INST\]",
        r"\bforget (all |your |previous )?instructions\b",
    ]
]


def validate_user_input(text: str) -> tuple[bool, Optional[str]]:
    """
    Validate raw user input before processing.

    Returns:
        (is_valid, error_message_or_None)
    """
    if not text or not text.strip():
        return False, "Query cannot be empty."

    if len(text) > MAX_QUERY_LEN:
        return False, f"Query too long. Maximum {MAX_QUERY_LEN} characters allowed."

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            logger.warning(f"[Security] Possible prompt injection detected: {text[:80]}")
            return False, "Input contains disallowed patterns."

    return True, None


def validate_session_id(session_id: str) -> tuple[bool, Optional[str]]:
    """Validate session ID format."""
    if not session_id:
        return False, "Session ID is required."
    if len(session_id) > MAX_SESSION_ID_LEN:
        return False, f"Session ID too long (max {MAX_SESSION_ID_LEN} chars)."
    if not ALLOWED_SESSION_PATTERN.match(session_id):
        return False, "Session ID may only contain letters, numbers, hyphens, and underscores."
    return True, None


def sanitize_filename(filename: str) -> str:
    """Remove dangerous characters from uploaded filenames."""
    # Strip path components
    name = filename.replace("\\", "/").split("/")[-1]
    # Keep only safe characters
    name = re.sub(r"[^\w\-_\. ]", "", name)
    name = name.strip(". ")
    if not name:
        name = "upload"
    return name[:200]


def mask_api_key(key: str) -> str:
    """Return a masked version of an API key for logging."""
    if not key or len(key) < 8:
        return "****"
    return f"{key[:4]}...{key[-4:]}"

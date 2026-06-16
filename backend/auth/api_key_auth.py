"""
AgentForge AI — API Key Authentication
======================================
Lets you generate shareable API keys (like: agf_xxxxxxxxxxxx) and give
them to anyone. Each request must include:

    X-API-Key: agf_xxxxxxxxxxxx

Keys are stored in  data/api_keys.json  (never committed to git).
The owner's MASTER_API_KEY in .env bypasses the key store — always valid.

Key lifecycle
-------------
  POST /auth/keys            → create a new key  (master key required)
  GET  /auth/keys            → list all keys      (master key required)
  DELETE /auth/keys/{key_id} → revoke a key       (master key required)
  Any other endpoint         → just supply any valid key in X-API-Key header
"""

import hashlib
import json
import logging
import os
import secrets
import string
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

# ── where keys are persisted ──────────────────────────────────────────────────
_KEY_STORE_PATH = Path("data/api_keys.json")

# ── FastAPI security scheme (reads X-API-Key header) ─────────────────────────
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


# ══════════════════════════════════════════════════════════════════════════════
#  Key store helpers
# ══════════════════════════════════════════════════════════════════════════════

def _load_store() -> dict:
    """Load the JSON key store from disk. Returns {} if missing."""
    if not _KEY_STORE_PATH.exists():
        return {}
    try:
        return json.loads(_KEY_STORE_PATH.read_text())
    except Exception as e:
        logger.error(f"[Auth] Key store read error: {e}")
        return {}


def _save_store(store: dict) -> None:
    """Persist the key store to disk."""
    _KEY_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _KEY_STORE_PATH.write_text(json.dumps(store, indent=2))


def _hash_key(raw_key: str) -> str:
    """SHA-256 hash so we never store raw keys on disk."""
    return hashlib.sha256(raw_key.encode()).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
#  Public API
# ══════════════════════════════════════════════════════════════════════════════

def create_api_key(label: str, created_by: str = "owner") -> dict:
    """
    Generate a new API key and persist it.

    Returns
    -------
    {
        "key":        "agf_...",   # raw key — show ONCE, never stored
        "key_id":     "kid_...",   # stable ID used to revoke
        "label":      "...",
        "created_by": "...",
        "created_at": "ISO-8601",
        "active":     True
    }
    """
    alphabet = string.ascii_letters + string.digits
    raw = "agf_" + "".join(secrets.choice(alphabet) for _ in range(40))
    key_id = "kid_" + secrets.token_hex(8)

    record = {
        "key_id":     key_id,
        "key_hash":   _hash_key(raw),
        "label":      (label[:120] if label else "")[:120],
        "created_by": created_by,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "active":     True,
        "last_used":  None,
        "use_count":  0,
    }

    store = _load_store()
    store[key_id] = record
    _save_store(store)

    logger.info(f"[Auth] Created key {key_id} ({label})")

    return {
        "key":        raw,          # only time the raw key is returned
        "key_id":     key_id,
        "label":      record["label"],
        "created_by": created_by,
        "created_at": record["created_at"],
        "active":     True,
    }


def list_api_keys() -> list[dict]:
    """Return all keys (without hashes or raw values)."""
    store = _load_store()
    safe = []
    for kid, rec in store.items():
        safe.append({
            "key_id":     rec["key_id"],
            "label":      rec["label"],
            "created_by": rec.get("created_by", ""),
            "created_at": rec["created_at"],
            "active":     rec["active"],
            "last_used":  rec.get("last_used"),
            "use_count":  rec.get("use_count", 0),
        })
    # Newest first
    safe.sort(key=lambda x: x["created_at"], reverse=True)
    return safe


def revoke_api_key(key_id: str) -> bool:
    """
    Deactivate a key by ID. Returns True if found, False if not.
    Does NOT delete — keeps audit trail.
    """
    store = _load_store()
    if key_id not in store:
        return False
    store[key_id]["active"] = False
    _save_store(store)
    logger.info(f"[Auth] Revoked key {key_id}")
    return True


def _validate_key(raw_key: str) -> bool:
    """
    Return True if raw_key is valid and active.
    Also bumps use_count and last_used timestamp.
    """
    # 1. Check master key first (never touches key store)
    from backend.config import get_settings
    settings = get_settings()
    if settings.master_api_key and raw_key == settings.master_api_key:
        return True

    # 2. Check key store
    key_hash = _hash_key(raw_key)
    store = _load_store()

    for key_id, rec in store.items():
        if rec["key_hash"] == key_hash and rec["active"]:
            # Update usage stats (best-effort, don't crash on error)
            try:
                rec["last_used"] = datetime.now(timezone.utc).isoformat()
                rec["use_count"] = rec.get("use_count", 0) + 1
                _save_store(store)
            except Exception:
                pass
            return True

    return False


# ══════════════════════════════════════════════════════════════════════════════
#  FastAPI dependency
# ══════════════════════════════════════════════════════════════════════════════

async def require_api_key(
    api_key: Optional[str] = Security(_api_key_header),
) -> str:
    """
    FastAPI dependency — inject into any route that needs protection.

    Usage
    -----
        @app.post("/chat")
        async def chat(body: ChatRequest, key: str = Depends(require_api_key)):
            ...

    Raises 401 if missing or 403 if invalid.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required. Add header: X-API-Key: <your-key>",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if not _validate_key(api_key):
        logger.warning(f"[Auth] Rejected invalid key: {api_key[:12]}...")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or revoked API key.",
        )

    return api_key


async def require_master_key(
    api_key: Optional[str] = Security(_api_key_header),
) -> str:
    """
    Stricter dependency — only accepts the MASTER_API_KEY from .env.
    Used to protect key-management endpoints (create / list / revoke).
    """
    from backend.config import get_settings
    settings = get_settings()

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Master API key required to manage keys.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if not settings.master_api_key or api_key != settings.master_api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the master API key can manage other keys.",
        )

    return api_key

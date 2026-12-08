"""Shared FastAPI dependencies."""
from __future__ import annotations

from fastapi import Header, HTTPException

from . import config


def require_admin(x_admin_key: str = Header(default="")) -> None:
    """Optional API-key guard for admin actions. Disabled when no key is configured."""
    if config.ADMIN_API_KEY and x_admin_key != config.ADMIN_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid admin key")

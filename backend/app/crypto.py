"""Template encryption at rest (Fernet / AES128-CBC + HMAC).

Privacy-by-design: face embeddings are biometric data, so they are stored
encrypted in SQLite. The key lives outside the database (env var or a 0600 file).
"""
from __future__ import annotations

import os

from cryptography.fernet import Fernet, InvalidToken

from . import config

_KEY_FILE = config.DATA_DIR / "secret.key"
_fernet: Fernet | None = None


def _load_or_create_key() -> bytes:
    if config.ENCRYPTION_KEY:
        return config.ENCRYPTION_KEY.encode()
    if _KEY_FILE.exists():
        return _KEY_FILE.read_bytes().strip()
    key = Fernet.generate_key()
    _KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    _KEY_FILE.write_bytes(key)
    os.chmod(_KEY_FILE, 0o600)
    return key


def _f() -> Fernet:
    global _fernet
    if _fernet is None:
        _fernet = Fernet(_load_or_create_key())
    return _fernet


def encrypt_vector(raw: bytes) -> bytes:
    return _f().encrypt(raw)


def decrypt_vector(token: bytes) -> bytes:
    try:
        return _f().decrypt(token)
    except InvalidToken as exc:  # wrong key or tampered data
        raise ValueError("Template decryption failed (wrong key or corrupted data)") from exc

"""Encryption of biometric templates and the access log helper.

Embeddings are encrypted at rest with Fernet (AES-128-CBC + HMAC).
The key lives outside the database (default: data/secret.key, mode 0600).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from cryptography.fernet import Fernet
from sqlalchemy.orm import Session as DbSession

from .db import AccessLog


def load_or_create_cipher(key_file: Path) -> Fernet:
    key_file.parent.mkdir(parents=True, exist_ok=True)
    if key_file.exists():
        key = key_file.read_bytes().strip()
    else:
        key = Fernet.generate_key()
        key_file.write_bytes(key)
        os.chmod(key_file, 0o600)
    return Fernet(key)


def encrypt_vector(cipher: Fernet, vector: np.ndarray) -> bytes:
    return cipher.encrypt(np.asarray(vector, dtype=np.float32).tobytes())


def decrypt_vector(cipher: Fernet, blob: bytes) -> np.ndarray:
    return np.frombuffer(cipher.decrypt(blob), dtype=np.float32)


def log_access(db: DbSession, action: str, target: str = "", actor: str = "admin") -> None:
    db.add(AccessLog(actor=actor, action=action, target=target))

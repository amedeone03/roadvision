"""Validate auth env configuration without printing secrets.

Usage:

    python -m backend.check_auth_config

Exit code 0 means the configured hash/secret look acceptable to RoadVision.
"""

from __future__ import annotations

import os
import sys

from backend.auth import AuthConfigurationError, validate_auth_configuration
from backend import settings


_PLACEHOLDERS = (
    "REPLACE_WITH",
    "changeme",
    "password",
    "secret",
)


def _looks_like_placeholder(value: str) -> bool:
    lowered = value.lower()
    return any(token in lowered for token in _PLACEHOLDERS)


def main() -> int:
    hash_value = settings.ADMIN_PASSWORD_HASH
    secret = settings.SESSION_SECRET
    username = settings.ADMIN_USERNAME

    checks = {
        "username_present": bool(username.strip()),
        "password_hash_present": bool(hash_value.strip()),
        "password_hash_starts_with_argon2id": hash_value.startswith("$argon2id$"),
        "password_hash_not_double_dollar_escaped": not hash_value.startswith("$$"),
        "password_hash_has_no_placeholder": not _looks_like_placeholder(hash_value),
        "session_secret_present": bool(secret.strip()),
        "session_secret_long_enough": len(secret.strip()) >= 32,
        "session_secret_has_no_placeholder": not _looks_like_placeholder(secret),
    }

    try:
        validate_auth_configuration()
        checks["validator_accepts_configuration"] = True
    except AuthConfigurationError:
        checks["validator_accepts_configuration"] = False

    all_ok = all(checks.values())
    for name, ok in checks.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
    print(f"overall: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    # Prefer process environment already loaded into settings at import time.
    # Re-read critical keys if the caller exported them after import.
    if "ROADVISION_ADMIN_PASSWORD_HASH" in os.environ:
        settings.ADMIN_PASSWORD_HASH = os.environ["ROADVISION_ADMIN_PASSWORD_HASH"].strip()
    if "ROADVISION_SESSION_SECRET" in os.environ:
        settings.SESSION_SECRET = os.environ["ROADVISION_SESSION_SECRET"].strip()
    if "ROADVISION_ADMIN_USERNAME" in os.environ:
        settings.ADMIN_USERNAME = os.environ["ROADVISION_ADMIN_USERNAME"].strip()
    raise SystemExit(main())

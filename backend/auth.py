"""Single-administrator authentication with server-side sessions.

Password hashes use Argon2id. Session IDs are random, stored in SQLite for
revocation, and delivered in a signed HttpOnly cookie. Secrets and hashes are
never logged.
"""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from typing import Annotated

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from backend import settings
from backend.db import connect, init_db, utc_now
from backend.logging_config import get_logger

logger = get_logger("roadvision.auth")

_password_hasher = PasswordHasher()


class AuthConfigurationError(RuntimeError):
    """Raised when required auth environment is missing or invalid."""


def _parse_iso(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def validate_auth_configuration() -> None:
    """Fail closed when admin credentials or session secret are unset."""

    missing = []
    if not settings.ADMIN_USERNAME:
        missing.append("ROADVISION_ADMIN_USERNAME")
    if not settings.ADMIN_PASSWORD_HASH:
        missing.append("ROADVISION_ADMIN_PASSWORD_HASH")
    if not settings.SESSION_SECRET or len(settings.SESSION_SECRET) < 32:
        missing.append("ROADVISION_SESSION_SECRET (>= 32 characters)")
    if missing:
        raise AuthConfigurationError(
            "authentication is not configured; set " + ", ".join(missing)
        )
    # Reject accidental plaintext-looking hash values without verifying the secret.
    if not settings.ADMIN_PASSWORD_HASH.startswith("$argon2"):
        raise AuthConfigurationError(
            "ROADVISION_ADMIN_PASSWORD_HASH must be an Argon2 hash "
            "(generate with: python -m backend.hash_password)"
        )


def hash_password(password: str) -> str:
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError, UnicodeEncodeError):
        return False


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(
        settings.SESSION_SECRET,
        salt="roadvision-session-v1",
    )


def create_session() -> str:
    session_id = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    expires = now + timedelta(seconds=max(settings.SESSION_TTL_SECONDS, 60))
    with connect() as connection:
        init_db(connection)
        connection.execute(
            "INSERT INTO sessions (session_id, created_at, expires_at) VALUES (?, ?, ?)",
            (session_id, now.isoformat(), expires.isoformat()),
        )
        connection.commit()
    logger.info("session created")
    return session_id


def destroy_session(session_id: str | None) -> None:
    if not session_id:
        return
    with connect() as connection:
        init_db(connection)
        connection.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        connection.commit()
    logger.info("session destroyed")


def purge_expired_sessions() -> int:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    with connect() as connection:
        init_db(connection)
        cursor = connection.execute(
            "DELETE FROM sessions WHERE expires_at < ?",
            (now,),
        )
        connection.commit()
        return int(cursor.rowcount)


def session_is_valid(session_id: str) -> bool:
    with connect() as connection:
        init_db(connection)
        row = connection.execute(
            "SELECT expires_at FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if row is None:
        return False
    try:
        expires = _parse_iso(row["expires_at"])
    except ValueError:
        return False
    return expires > datetime.now(timezone.utc)


def sign_session_id(session_id: str) -> str:
    return _serializer().dumps(session_id)


def unsign_session_cookie(value: str | None) -> str | None:
    if not value:
        return None
    try:
        session_id = _serializer().loads(
            value,
            max_age=max(settings.SESSION_TTL_SECONDS, 60),
        )
    except (BadSignature, SignatureExpired, TypeError, ValueError):
        return None
    if not isinstance(session_id, str) or not session_id:
        return None
    return session_id


def read_session_id(request: Request) -> str | None:
    raw = request.cookies.get(settings.SESSION_COOKIE_NAME)
    session_id = unsign_session_cookie(raw)
    if session_id is None:
        return None
    if not session_is_valid(session_id):
        return None
    return session_id


def set_session_cookie(response: Response, session_id: str) -> None:
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=sign_session_id(session_id),
        httponly=True,
        samesite="lax",
        secure=settings.SECURE_COOKIES,
        max_age=max(settings.SESSION_TTL_SECONDS, 60),
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key=settings.SESSION_COOKIE_NAME,
        path="/",
        samesite="lax",
        secure=settings.SECURE_COOKIES,
        httponly=True,
    )


def authenticate_admin(username: str, password: str) -> bool:
    """Constant-ish failure path: always verify against the real hash when possible."""

    expected_user = settings.ADMIN_USERNAME
    expected_hash = settings.ADMIN_PASSWORD_HASH
    # compare_digest rejects non-ASCII strings, so compare bytes.
    user_ok = secrets.compare_digest(
        username.strip().encode("utf-8", "surrogatepass"), expected_user.encode("utf-8")
    )
    password_ok = verify_password(password, expected_hash)
    return bool(user_ok and password_ok)


def require_session(request: Request) -> str:
    session_id = read_session_id(request)
    if session_id is None:
        raise HTTPException(status_code=401, detail="authentication required")
    return session_id


RequireSession = Annotated[str, Depends(require_session)]

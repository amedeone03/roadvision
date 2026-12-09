"""CSRF defense for cookie-authenticated state changes.

Combines:
1. Double-submit cookie + X-CSRF-Token header (readable cookie for the SPA).
2. Origin / Referer allow-list checks against ROADVISION_TRUSTED_ORIGINS.

SameSite alone is not treated as sufficient.
"""

from __future__ import annotations

import secrets
from urllib.parse import urlparse

from fastapi import HTTPException, Request, Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeSerializer

from backend import settings


def _serializer() -> URLSafeSerializer:
    return URLSafeSerializer(settings.SESSION_SECRET, salt="roadvision-csrf-v1")


def issue_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def sign_csrf_token(token: str) -> str:
    return _serializer().dumps(token)


def unsign_csrf_cookie(value: str | None) -> str | None:
    if not value:
        return None
    try:
        token = _serializer().loads(value)
    except (BadSignature, SignatureExpired, TypeError, ValueError):
        return None
    if not isinstance(token, str) or not token:
        return None
    return token


def set_csrf_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=settings.CSRF_COOKIE_NAME,
        value=sign_csrf_token(token),
        httponly=False,
        samesite="lax",
        secure=settings.SECURE_COOKIES,
        max_age=max(settings.SESSION_TTL_SECONDS, 60),
        path="/",
    )


def clear_csrf_cookie(response: Response) -> None:
    response.delete_cookie(
        key=settings.CSRF_COOKIE_NAME,
        path="/",
        samesite="lax",
        secure=settings.SECURE_COOKIES,
    )


def _origin_allowed(origin: str) -> bool:
    normalized = origin.strip().rstrip("/")
    return normalized in settings.TRUSTED_ORIGINS


def validate_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin:
        if not _origin_allowed(origin):
            raise HTTPException(status_code=403, detail="invalid request origin")
        return

    referer = request.headers.get("referer")
    if referer:
        parsed = urlparse(referer)
        if not parsed.scheme or not parsed.netloc:
            raise HTTPException(status_code=403, detail="invalid request origin")
        candidate = f"{parsed.scheme}://{parsed.netloc}"
        if not _origin_allowed(candidate):
            raise HTTPException(status_code=403, detail="invalid request origin")
        return

    # Browser navigations and XHR/fetch send Origin or Referer. Reject when both
    # are missing so cross-site toolkits cannot skip the allow-list check.
    raise HTTPException(status_code=403, detail="invalid request origin")


def require_csrf(request: Request) -> None:
    validate_origin(request)
    cookie_token = unsign_csrf_cookie(request.cookies.get(settings.CSRF_COOKIE_NAME))
    header_token = request.headers.get(settings.CSRF_HEADER_NAME)
    if not cookie_token or not header_token:
        raise HTTPException(status_code=403, detail="csrf validation failed")
    if not secrets.compare_digest(cookie_token, header_token):
        raise HTTPException(status_code=403, detail="csrf validation failed")

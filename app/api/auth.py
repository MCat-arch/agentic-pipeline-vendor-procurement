"""Autentikasi service-to-service untuk endpoint orchestrator."""

import secrets

from fastapi import HTTPException, Request, status

from app.config import Settings, get_settings


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1]
    return token if token else None


def _get_app_settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    return settings if isinstance(settings, Settings) else get_settings()


def require_service_token(request: Request) -> None:
    """Wajibkan Bearer token yang cocok; gagal tertutup bila secret kosong."""
    settings = _get_app_settings(request)
    expected = settings.orchestrator_service_token.get_secret_value()
    supplied = _extract_bearer_token(request.headers.get("authorization"))

    if not expected or not supplied:
        raise _unauthorized()

    expected_bytes = expected.encode("utf-8")
    supplied_bytes = supplied.encode("utf-8")
    if not secrets.compare_digest(supplied_bytes, expected_bytes):
        raise _unauthorized()

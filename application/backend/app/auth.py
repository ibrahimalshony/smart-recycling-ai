"""Bearer-token validation for Neon Managed Better Auth.

Authentication is opt-in per deployment. Production remains in legacy
anonymous mode until AUTH_REQUIRED and AUTH_SCHEMA_ENABLED are explicitly set.
"""

from functools import lru_cache
import os
from urllib.parse import urlsplit

import jwt
from fastapi import HTTPException
from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError, PyJWKClientError, PyJWTError


def _enabled(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def auth_required() -> bool:
    """Whether anonymous requests are disabled for this deployment."""
    return _enabled("AUTH_REQUIRED", False)


def auth_schema_enabled() -> bool:
    """Whether prediction_records.user_id is migrated and available."""
    return _enabled("AUTH_SCHEMA_ENABLED", False)


@lru_cache(maxsize=4)
def _jwks_client(jwks_url: str) -> PyJWKClient:
    return PyJWKClient(jwks_url, cache_keys=True)


def _issuer_from_base_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or not parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "NEON_AUTH_BASE_URL must be an HTTPS Auth URL including its path."
        )
    # Neon Managed Auth's JWT issuer is the full branch Auth URL, including
    # its database/auth path, not merely the hostname.
    return base_url.rstrip("/")


def get_authenticated_user_id(authorization: str | None) -> str | None:
    """Validate an optional JWT and return its immutable subject.

    A supplied but invalid token always fails closed; it never falls back to
    browser UUID identity.
    """
    if not authorization:
        if auth_required():
            raise HTTPException(
                status_code=401,
                detail="Sign in is required to use this endpoint.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return None

    scheme, separator, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not separator or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="A valid Bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not auth_schema_enabled():
        raise HTTPException(
            status_code=503,
            detail="Account authentication is not enabled on this deployment.",
        )

    base_url = os.getenv("NEON_AUTH_BASE_URL", "").strip()
    jwks_url = os.getenv("NEON_AUTH_JWKS_URL", "").strip()
    if not base_url or not jwks_url:
        raise HTTPException(
            status_code=503,
            detail="Account authentication is not configured on this deployment.",
        )

    try:
        issuer = _issuer_from_base_url(base_url)
        signing_key = _jwks_client(jwks_url).get_signing_key_from_jwt(token.strip())
    except PyJWKClientConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail="The authentication service is temporarily unavailable.",
        ) from exc
    except (PyJWKClientError, ValueError, OSError, TimeoutError) as exc:
        raise HTTPException(
            status_code=401,
            detail="The access token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    try:
        payload = jwt.decode(
            token.strip(),
            signing_key.key,
            algorithms=["EdDSA"],
            issuer=issuer,
            leeway=30,
            options={
                "require": ["exp", "iat", "sub", "iss"],
                "verify_aud": False,
            },
        )
    except PyJWTError as exc:
        raise HTTPException(
            status_code=401,
            detail="The access token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject.strip() or len(subject) > 255:
        raise HTTPException(
            status_code=401,
            detail="The access token does not contain a valid user identity.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return subject

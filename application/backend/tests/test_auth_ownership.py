"""Tests for verified account ownership and non-migrated anonymous history."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import HTTPException

from app import auth, database
from app.analytics import resolve_history_owner
from app import analytics


def _prediction_result():
    return {
        "model": "EfficientNet-B0 Transfer V1",
        "predicted_class": "Plastic",
        "confidence_percent": 93.5,
        "probabilities": [
            {"class_name": "Plastic", "probability": 0.935, "percentage": 93.5},
            {"class_name": "Paper", "probability": 0.02, "percentage": 2.0},
            {"class_name": "Metal", "probability": 0.015, "percentage": 1.5},
            {"class_name": "Glass", "probability": 0.02, "percentage": 2.0},
            {"class_name": "Organic", "probability": 0.01, "percentage": 1.0},
        ],
        "inference_time_ms": 12.0,
        "image_width": 224,
        "image_height": 224,
        "image_format": "PNG",
        "upload_size_bytes": 1024,
        "device": "cpu",
    }


def _configure_sqlite(monkeypatch, tmp_path):
    db_path = tmp_path / "auth-ownership.sqlite3"
    monkeypatch.setattr(database, "DATABASE_PATH", db_path)
    monkeypatch.setattr(database, "DATABASE_DIR", tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("DATABASE_REQUIRE_POSTGRES", raising=False)
    monkeypatch.delenv("AUTH_SCHEMA_ENABLED", raising=False)
    return db_path


def test_auth_schema_migration_is_opt_in_and_preserves_legacy_rows(monkeypatch, tmp_path):
    _configure_sqlite(monkeypatch, tmp_path)
    client_id = str(uuid4())

    # Default initialization must retain the old schema; this is the Production
    # behavior until the account-ownership rollout is explicitly enabled.
    database.initialize_database()
    with database._connect() as connection:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(prediction_records)")
        }
    assert "user_id" not in columns

    legacy = database.save_prediction_record(
        client_id=client_id,
        filename="legacy.png",
        result=_prediction_result(),
    )

    # Enabling the Preview migration adds a nullable ownership column only.
    monkeypatch.setenv("AUTH_SCHEMA_ENABLED", "1")
    database.initialize_database()
    with database._connect() as connection:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(prediction_records)")
        }
        rows = connection.execute(
            "SELECT id, client_id, user_id FROM prediction_records"
        ).fetchall()

    assert "user_id" in columns
    assert len(rows) == 1
    assert rows[0]["user_id"] is None
    assert rows[0]["id"] == legacy["id"]

    account_record = database.save_prediction_record(
        client_id=client_id,
        user_id="verified-neon-user-123",
        filename="account.png",
        result=_prediction_result(),
    )

    anonymous_history, anonymous_total = database.list_prediction_history(
        client_id=client_id
    )
    account_history, account_total = database.list_prediction_history(
        user_id="verified-neon-user-123"
    )

    assert anonymous_total == 1
    assert [row["id"] for row in anonymous_history] == [legacy["id"]]
    assert account_total == 1
    assert [row["id"] for row in account_history] == [account_record["id"]]

    # Deleting one identity must never delete the other's records.
    assert database.delete_prediction_history(client_id=client_id) == 1
    account_history, account_total = database.list_prediction_history(
        user_id="verified-neon-user-123"
    )
    assert account_total == 1
    assert account_history[0]["id"] == account_record["id"]

    assert database.delete_prediction_history(user_id="verified-neon-user-123") == 1
    assert database.list_prediction_history(client_id=client_id)[1] == 0


def _make_signed_token(private_key, subject="neon-user-1", issuer="https://auth.example.neon.tech/neondb/auth"):
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "sub": subject,
            "iss": issuer,
            "iat": now,
            "exp": now + timedelta(minutes=5),
        },
        private_key,
        algorithm="EdDSA",
    )


def test_valid_neon_jwt_returns_verified_subject(monkeypatch):
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    class FakeJwksClient:
        def get_signing_key_from_jwt(self, token):
            return SimpleNamespace(key=public_key)

    monkeypatch.setenv("AUTH_SCHEMA_ENABLED", "1")
    monkeypatch.setenv("AUTH_REQUIRED", "1")
    monkeypatch.setenv("NEON_AUTH_BASE_URL", "https://auth.example.neon.tech/neondb/auth")
    monkeypatch.setenv("NEON_AUTH_JWKS_URL", "https://auth.example.neon.tech/neondb/auth/.well-known/jwks.json")
    monkeypatch.setattr(auth, "_jwks_client", lambda _url: FakeJwksClient())

    token = _make_signed_token(private_key)
    assert auth.get_authenticated_user_id(f"Bearer {token}") == "neon-user-1"


def test_invalid_issuer_fails_closed_without_anonymous_fallback(monkeypatch):
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    class FakeJwksClient:
        def get_signing_key_from_jwt(self, token):
            return SimpleNamespace(key=public_key)

    monkeypatch.setenv("AUTH_SCHEMA_ENABLED", "1")
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)
    monkeypatch.setenv("NEON_AUTH_BASE_URL", "https://auth.example.neon.tech/neondb/auth")
    monkeypatch.setenv("NEON_AUTH_JWKS_URL", "https://auth.example.neon.tech/neondb/auth/.well-known/jwks.json")
    monkeypatch.setattr(auth, "_jwks_client", lambda _url: FakeJwksClient())

    token = _make_signed_token(private_key, issuer="https://attacker.example")
    with pytest.raises(HTTPException) as error:
        auth.get_authenticated_user_id(f"Bearer {token}")

    assert error.value.status_code == 401


def test_auth_required_rejects_missing_bearer_token(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "1")

    with pytest.raises(HTTPException) as error:
        auth.get_authenticated_user_id(None)

    assert error.value.status_code == 401
    assert error.value.headers["WWW-Authenticate"] == "Bearer"


def test_invalid_bearer_does_not_fall_back_to_browser_uuid(monkeypatch):
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)
    monkeypatch.setenv("AUTH_SCHEMA_ENABLED", "1")
    monkeypatch.setenv("NEON_AUTH_BASE_URL", "https://auth.example.neon.tech/neondb/auth")
    monkeypatch.setenv("NEON_AUTH_JWKS_URL", "https://auth.example.neon.tech/neondb/auth/.well-known/jwks.json")

    class FakeJwksClient:
        def get_signing_key_from_jwt(self, token):
            raise jwt.PyJWKClientError("No matching key found")

    monkeypatch.setattr(auth, "_jwks_client", lambda _url: FakeJwksClient())

    with pytest.raises(HTTPException) as error:
        resolve_history_owner(
            client_id=str(uuid4()),
            authorization="Bearer not-a-valid-token",
        )

    assert error.value.status_code == 401


def test_history_owner_prefers_verified_user_and_preserves_anonymous_uuid(monkeypatch):
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)

    anonymous_id = str(uuid4())
    assert resolve_history_owner(anonymous_id, None) == {
        "user_id": None,
        "client_id": anonymous_id,
    }

    monkeypatch.setattr(analytics, "get_authenticated_user_id", lambda _token: "verified-user")
    assert resolve_history_owner(anonymous_id, "Bearer valid") == {
        "user_id": "verified-user",
        "client_id": None,
    }


def test_non_bearer_authorization_is_rejected(monkeypatch):
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)

    with pytest.raises(HTTPException) as error:
        auth.get_authenticated_user_id("Basic not-a-bearer-token")

    assert error.value.status_code == 401
    assert error.value.headers["WWW-Authenticate"] == "Bearer"


def test_jwks_service_unavailable_returns_503(monkeypatch):
    monkeypatch.setenv("AUTH_SCHEMA_ENABLED", "1")
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)
    monkeypatch.setenv("NEON_AUTH_BASE_URL", "https://auth.example.neon.tech/neondb/auth")
    monkeypatch.setenv("NEON_AUTH_JWKS_URL", "https://auth.example.neon.tech/neondb/auth/.well-known/jwks.json")

    class UnavailableJwksClient:
        def get_signing_key_from_jwt(self, token):
            raise auth.PyJWKClientConnectionError("JWKS endpoint unavailable")

    monkeypatch.setattr(auth, "_jwks_client", lambda _url: UnavailableJwksClient())

    with pytest.raises(HTTPException) as error:
        auth.get_authenticated_user_id("Bearer syntactically-valid-enough")

    assert error.value.status_code == 503


def test_empty_subject_is_rejected(monkeypatch):
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    class FakeJwksClient:
        def get_signing_key_from_jwt(self, token):
            return SimpleNamespace(key=public_key)

    monkeypatch.setenv("AUTH_SCHEMA_ENABLED", "1")
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)
    monkeypatch.setenv("NEON_AUTH_BASE_URL", "https://auth.example.neon.tech/neondb/auth")
    monkeypatch.setenv("NEON_AUTH_JWKS_URL", "https://auth.example.neon.tech/neondb/auth/.well-known/jwks.json")
    monkeypatch.setattr(auth, "_jwks_client", lambda _url: FakeJwksClient())

    token = _make_signed_token(private_key, subject="   ")
    with pytest.raises(HTTPException) as error:
        auth.get_authenticated_user_id(f"Bearer {token}")

    assert error.value.status_code == 401


def test_expired_neon_jwt_is_rejected(monkeypatch):
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()
    now = datetime.now(timezone.utc)

    class FakeJwksClient:
        def get_signing_key_from_jwt(self, token):
            return SimpleNamespace(key=public_key)

    monkeypatch.setenv("AUTH_SCHEMA_ENABLED", "1")
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)
    monkeypatch.setenv("NEON_AUTH_BASE_URL", "https://auth.example.neon.tech/neondb/auth")
    monkeypatch.setenv("NEON_AUTH_JWKS_URL", "https://auth.example.neon.tech/neondb/auth/.well-known/jwks.json")
    monkeypatch.setattr(auth, "_jwks_client", lambda _url: FakeJwksClient())

    token = jwt.encode(
        {
            "sub": "neon-user-expired",
            "iss": "https://auth.example.neon.tech/neondb/auth",
            "iat": now - timedelta(minutes=10),
            "exp": now - timedelta(minutes=5),
        },
        private_key,
        algorithm="EdDSA",
    )

    with pytest.raises(HTTPException) as error:
        auth.get_authenticated_user_id(f"Bearer {token}")

    assert error.value.status_code == 401


def test_two_account_owners_cannot_read_or_delete_each_others_history(monkeypatch, tmp_path):
    _configure_sqlite(monkeypatch, tmp_path)
    monkeypatch.setenv("AUTH_SCHEMA_ENABLED", "1")
    database.initialize_database()

    # Deliberately reuse one client UUID: account access must be scoped only
    # by the verified subject, never by the accompanying browser UUID.
    shared_client_id = str(uuid4())
    account_a = database.save_prediction_record(
        client_id=shared_client_id,
        user_id="verified-account-a",
        filename="account-a.png",
        result=_prediction_result(),
    )
    account_b = database.save_prediction_record(
        client_id=shared_client_id,
        user_id="verified-account-b",
        filename="account-b.png",
        result=_prediction_result(),
    )
    anonymous = database.save_prediction_record(
        client_id=shared_client_id,
        filename="anonymous.png",
        result=_prediction_result(),
    )

    history_a, total_a = database.list_prediction_history(
        user_id="verified-account-a"
    )
    history_b, total_b = database.list_prediction_history(
        user_id="verified-account-b"
    )
    anonymous_history, anonymous_total = database.list_prediction_history(
        client_id=shared_client_id
    )

    assert total_a == 1
    assert [row["id"] for row in history_a] == [account_a["id"]]
    assert total_b == 1
    assert [row["id"] for row in history_b] == [account_b["id"]]
    assert anonymous_total == 1
    assert [row["id"] for row in anonymous_history] == [anonymous["id"]]

    assert database.delete_prediction_history(user_id="verified-account-a") == 1
    assert database.list_prediction_history(user_id="verified-account-a")[1] == 0
    assert database.list_prediction_history(user_id="verified-account-b")[1] == 1
    assert database.list_prediction_history(client_id=shared_client_id)[1] == 1

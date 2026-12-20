"""Regression tests for API response hardening and upload validation."""

import io
from uuid import UUID

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from app.analytics import normalize_client_id
from app.main import app, decode_uploaded_image


@pytest.fixture
def client():
    # Avoid the lifespan hook: these tests do not need a live database or model.
    app.state.classifier = None
    return TestClient(app)


def test_api_responses_include_security_and_no_store_headers(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "not_ready"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["permissions-policy"] == (
        "camera=(), microphone=(), geolocation=()"
    )
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["pragma"] == "no-cache"


def test_security_headers_also_apply_to_root_response(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_analytics_api_requires_client_identifier(client):
    response = client.get("/api/analytics/history")

    assert response.status_code == 422
    assert response.headers["cache-control"] == "no-store"


def test_decode_uploaded_image_accepts_png():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 12), color=(120, 80, 40)).save(
        buffer,
        format="PNG",
    )

    image, image_format = decode_uploaded_image(buffer.getvalue())

    assert image_format == "PNG"
    assert image.mode == "RGB"
    assert image.size == (16, 12)


def test_decode_uploaded_image_rejects_unsupported_format():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="TIFF")

    with pytest.raises(HTTPException) as error:
        decode_uploaded_image(buffer.getvalue())

    assert error.value.status_code == 415


def test_decode_uploaded_image_rejects_corrupt_bytes():
    with pytest.raises(HTTPException) as error:
        decode_uploaded_image(b"not an image")

    assert error.value.status_code == 400


def test_client_identifier_is_normalized_as_uuid():
    client_id = "A3C9C1A4-2AB3-4F5A-8A32-4D9BFC345678"

    normalized = normalize_client_id(client_id)

    assert normalized == str(UUID(client_id))

"""Regression tests for API response hardening and upload validation."""

import asyncio
import io
from uuid import UUID

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image

from app.analytics import normalize_client_id
from app.main import app, decode_uploaded_image


@pytest.fixture(autouse=True)
def classifier_not_ready():
    # Keep API route tests independent of Neon and the ONNX model lifecycle.
    app.state.classifier = None


def request_api(method: str, path: str) -> httpx.Response:
    """Exercise the ASGI app without starting its database/model lifespan."""

    async def send_request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.request(method, path)

    return asyncio.run(send_request())


def test_api_responses_include_security_and_no_store_headers():
    response = request_api("GET", "/api/health")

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


def test_security_headers_also_apply_to_root_response():
    response = request_api("GET", "/")

    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_analytics_api_requires_client_identifier():
    response = request_api("GET", "/api/analytics/history")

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

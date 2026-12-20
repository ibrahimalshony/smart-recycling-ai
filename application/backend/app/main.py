
import io
import os
import warnings

from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID, uuid4

from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi import (
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile
)

from fastapi.middleware.cors import CORSMiddleware

from .model import WasteClassifier
from .database import initialize_database, save_prediction_record
from .analytics import router as analytics_router, normalize_client_id
from .auth import get_authenticated_user_id


# ============================================================
# 1. API CONFIGURATION
# ============================================================

APP_NAME = "Smart Recycling API"

API_VERSION = "1.0.0"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

ALLOWED_IMAGE_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP"
}

EXPECTED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}

Image.MAX_IMAGE_PIXELS = 25_000_000


# ============================================================
# 2. CORS CONFIGURATION
# Development origins; Vite will proxy /api requests.
# ============================================================

frontend_origins = os.getenv(
    "FRONTEND_ORIGINS",
    "https://ibrahimalshony.github.io,http://localhost:5173,http://127.0.0.1:5173"
)

allowed_origins = [
    origin.strip()
    for origin in frontend_origins.split(",")
    if origin.strip()
]


# ============================================================
# 3. LOAD MODEL DURING APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.classifier = None

    try:

        initialize_database()

        print("Prediction history database initialized.")

        app.state.classifier = WasteClassifier()

        print(
            "Smart Recycling EfficientNet-B0 loaded successfully."
        )

        print(
            "Device:",
            app.state.classifier.device
        )

        print(
            "Classes:",
            app.state.classifier.classes
        )

        yield

    finally:

        app.state.classifier = None

        print(
            "Smart Recycling API shutting down."
        )


# ============================================================
# 4. INITIALIZE FASTAPI
# ============================================================

app = FastAPI(

    title=APP_NAME,

    description=(
        "Five-class image classification API "
        "powered by EfficientNet-B0 Transfer V1 using ONNX Runtime on CPU."
    ),

    version=API_VERSION,

    lifespan=lifespan
)


app.add_middleware(

    CORSMiddleware,

    allow_origins=allowed_origins,

    allow_credentials=False,

    allow_methods=[
        "GET",
        "POST",
        "DELETE"
    ],

    allow_headers=[
        "Content-Type",
        "X-Client-ID",
        "Authorization"
    ]
)

app.include_router(analytics_router)


# ============================================================
# 4A. SECURITY RESPONSE HEADERS
# ============================================================

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Apply defensive headers and prevent API responses from being cached."""
    response = await call_next(request)

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), microphone=(), geolocation=()",
    )

    # Prediction and history responses can contain user-scoped data.
    # Do not allow browsers, CDNs, or intermediaries to cache API responses.
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"

    return response


# ============================================================
# 5. ROOT ENDPOINT
# ============================================================

@app.get("/")
async def root():

    return {

        "application": APP_NAME,

        "version": API_VERSION,

        "message": "Smart Recycling API is running.",

        "documentation": "/docs"
    }


# ============================================================
# 6. HEALTH ENDPOINT
# ============================================================

@app.get("/api/health")
async def health(request: Request):

    classifier = request.app.state.classifier

    return {

        "status": (
            "healthy"
            if classifier is not None
            else "not_ready"
        ),

        "model_loaded": classifier is not None,

        "model": "EfficientNet-B0 Transfer V1",

        "device": (
            str(classifier.device)
            if classifier is not None
            else None
        )
    }


# ============================================================
# 7. SUPPORTED CLASSES ENDPOINT
# ============================================================

@app.get("/api/classes")
async def get_classes(request: Request):

    classifier = request.app.state.classifier

    if classifier is None:

        raise HTTPException(
            status_code=503,
            detail="Classification model is not ready."
        )

    return {

        "classes": classifier.classes,

        "num_classes": len(classifier.classes),

        "supports_unknown_detection": False,

        "supported_formats": [
            "JPEG",
            "PNG",
            "WEBP"
        ]
    }


# ============================================================
# 8. IMAGE DECODING AND VALIDATION
# ============================================================

def decode_uploaded_image(content: bytes):

    if not content:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(
                io.BytesIO(content)
            ) as source:

                actual_format = source.format

                if actual_format not in ALLOWED_IMAGE_FORMATS:

                    raise HTTPException(
                        status_code=415,
                        detail=(
                            "Unsupported image format. "
                            "Use JPEG, PNG, or WEBP."
                        )
                    )

                image = ImageOps.exif_transpose(
                    source
                ).convert("RGB")

                image.load()

        return image, actual_format

    except HTTPException:
        raise

    except Image.DecompressionBombError:

        raise HTTPException(
            status_code=413,
            detail="The image dimensions are too large."
        )

    except Image.DecompressionBombWarning:

        raise HTTPException(
            status_code=413,
            detail="The image dimensions are too large."
        )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid or corrupted image file."
            )
        )


# ============================================================
# 9. PREDICTION ENDPOINT
# ============================================================

@app.post("/api/predict")
async def predict_image(

    request: Request,

    file: Annotated[
        UploadFile,
        File(description="Image to classify")
    ],

    client_id: str | None = Header(default=None, alias="X-Client-ID"),

    authorization: str | None = Header(default=None, alias="Authorization")
):

    # A valid JWT always takes precedence over the browser UUID. Invalid
    # bearer tokens fail closed and can never fall back to anonymous ownership.
    user_id = get_authenticated_user_id(authorization)
    if user_id is not None:
        normalized_client_id = normalize_client_id(client_id) if client_id else str(uuid4())
    else:
        normalized_client_id = normalize_client_id(client_id)

    classifier = request.app.state.classifier

    if classifier is None:

        raise HTTPException(
            status_code=503,
            detail="Classification model is not ready."
        )

    try:

        # --------------------------------------------
        # Read at most 10 MB + 1 byte
        # --------------------------------------------
        content = await file.read(
            MAX_UPLOAD_BYTES + 1
        )

        if len(content) > MAX_UPLOAD_BYTES:

            raise HTTPException(
                status_code=413,
                detail=(
                    "Image exceeds the 10 MB upload limit."
                )
            )

        # --------------------------------------------
        # Decode the actual image format
        # The MIME header alone is not trusted.
        # --------------------------------------------
        image, image_format = (
            decode_uploaded_image(content)
        )

        # --------------------------------------------
        # Run the frozen EfficientNet-B0 model using ONNX Runtime.
        # --------------------------------------------
        result = classifier.predict(image)

        result["image_format"] = image_format

        result["upload_size_bytes"] = len(content)

        result["scope_note"] = (
            "This is a closed-set classifier. "
            "Unsupported materials may still receive "
            "one of the five known class predictions."
        )

        # Save prediction to persistent history before confirming success.
        try:
            original_filename = file.filename or "uploaded_image"

            safe_filename = os.path.basename(
                original_filename.replace("\\", "/")
            ) or "uploaded_image"

            saved_record = save_prediction_record(
                client_id=normalized_client_id,
                filename=safe_filename,
                result=result,
                user_id=user_id,
            )

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Prediction was generated but could not be "
                    "saved to analytics history."
                )
            ) from exc

        result["record_id"] = saved_record["id"]
        result["created_at"] = saved_record["created_at"]

        return result

    finally:

        await file.close()

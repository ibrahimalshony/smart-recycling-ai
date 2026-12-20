"""Vercel entrypoint for Smart Recycling FastAPI."""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_ROOT = PROJECT_ROOT / "application" / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Vercel must never silently fall back to instance-local SQLite.
os.environ["DATABASE_REQUIRE_POSTGRES"] = "1"
os.environ.pop("DATABASE_PATH", None)
os.environ.setdefault(
    "FRONTEND_ORIGINS",
    "https://ibrahimalshony.github.io,http://localhost:5173,http://127.0.0.1:5173",
)

from app.main import app  # noqa: E402

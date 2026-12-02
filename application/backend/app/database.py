import json
import os
import sqlite3

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DATABASE_PATH = (
    BACKEND_DIR / "data" / "smart_recycling.db"
)

DATABASE_PATH = Path(
    os.getenv("DATABASE_PATH", str(DEFAULT_DATABASE_PATH))
).expanduser()

DATABASE_DIR = DATABASE_PATH.parent


@contextmanager
def _connect():

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        str(DATABASE_PATH),
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialize_database():

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    with _connect() as connection:

        connection.execute("PRAGMA journal_mode = WAL")

        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS prediction_records (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                client_id TEXT NOT NULL,

                filename TEXT NOT NULL,

                predicted_class TEXT NOT NULL,

                confidence_percent REAL NOT NULL,

                probabilities_json TEXT NOT NULL,

                inference_time_ms REAL NOT NULL,

                image_width INTEGER NOT NULL,

                image_height INTEGER NOT NULL,

                image_format TEXT NOT NULL,

                upload_size_bytes INTEGER NOT NULL,

                device TEXT NOT NULL,

                model_name TEXT NOT NULL,

                created_at TEXT NOT NULL

            );

            CREATE INDEX IF NOT EXISTS ix_prediction_client
            ON prediction_records(client_id);

            CREATE INDEX IF NOT EXISTS ix_prediction_created
            ON prediction_records(created_at);

            CREATE INDEX IF NOT EXISTS ix_prediction_class
            ON prediction_records(predicted_class);

            CREATE INDEX IF NOT EXISTS ix_prediction_client_created
            ON prediction_records(client_id, created_at DESC);
            """
        )


def save_prediction_record(
    client_id: str,
    filename: str,
    result: dict
):

    required_fields = [
        "model",
        "predicted_class",
        "confidence_percent",
        "probabilities",
        "inference_time_ms",
        "image_width",
        "image_height",
        "image_format",
        "upload_size_bytes",
        "device"
    ]

    missing = [
        field for field in required_fields
        if field not in result
    ]

    if missing:
        raise ValueError(
            f"Missing prediction fields: {missing}"
        )

    created_at = datetime.now(
        timezone.utc
    ).isoformat(timespec="milliseconds")

    probabilities_json = json.dumps(
        result["probabilities"],
        ensure_ascii=False,
        separators=(",", ":")
    )

    with _connect() as connection:

        cursor = connection.execute(
            """
            INSERT INTO prediction_records (
                client_id,
                filename,
                predicted_class,
                confidence_percent,
                probabilities_json,
                inference_time_ms,
                image_width,
                image_height,
                image_format,
                upload_size_bytes,
                device,
                model_name,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                client_id,
                filename,
                result["predicted_class"],
                float(result["confidence_percent"]),
                probabilities_json,
                float(result["inference_time_ms"]),
                int(result["image_width"]),
                int(result["image_height"]),
                str(result["image_format"]),
                int(result["upload_size_bytes"]),
                str(result["device"]),
                str(result["model"]),
                created_at
            )
        )

        record_id = cursor.lastrowid

    return {
        "id": int(record_id),
        "created_at": created_at
    }


def list_prediction_history(
    client_id: str,
    limit: int = 5000,
    offset: int = 0
):

    with _connect() as connection:

        total = connection.execute(
            """
            SELECT COUNT(*)
            FROM prediction_records
            WHERE client_id = ?
            """,
            (client_id,)
        ).fetchone()[0]

        rows = connection.execute(
            """
            SELECT *
            FROM prediction_records
            WHERE client_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (client_id, limit, offset)
        ).fetchall()

    records = []

    for row in rows:

        records.append({
            "id": int(row["id"]),
            "filename": row["filename"],
            "predictedClass": row["predicted_class"],
            "confidence": float(row["confidence_percent"]),
            "inferenceTime": float(row["inference_time_ms"]),
            "probabilities": json.loads(
                row["probabilities_json"]
            ),
            "date": row["created_at"]
        })

    return records, int(total)


def delete_prediction_history(client_id: str):

    with _connect() as connection:

        cursor = connection.execute(
            """
            DELETE FROM prediction_records
            WHERE client_id = ?
            """,
            (client_id,)
        )

        deleted_count = cursor.rowcount

    return int(deleted_count)

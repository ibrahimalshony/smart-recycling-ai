from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Query

from .auth import get_authenticated_user_id
from .database import list_prediction_history, delete_prediction_history


router = APIRouter(tags=["Analytics"])


def normalize_client_id(client_id: str | None) -> str:
    if client_id is None:
        raise HTTPException(
            status_code=422,
            detail="A valid X-Client-ID UUID header is required for anonymous history.",
        )
    try:
        return str(UUID(client_id))
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="A valid X-Client-ID UUID header is required for anonymous history.",
        )


def resolve_history_owner(
    client_id: str | None,
    authorization: str | None,
) -> dict[str, str | None]:
    """Resolve either a verified account owner or legacy browser owner."""
    user_id = get_authenticated_user_id(authorization)
    if user_id is not None:
        return {"user_id": user_id, "client_id": None}
    return {"user_id": None, "client_id": normalize_client_id(client_id)}


@router.get("/api/analytics/history")
async def get_analytics_history(
    client_id: str | None = Header(default=None, alias="X-Client-ID"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    limit: int = Query(default=5000, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
):
    owner = resolve_history_owner(client_id, authorization)
    records, total = list_prediction_history(
        client_id=owner["client_id"],
        user_id=owner["user_id"],
        limit=limit,
        offset=offset,
    )

    return {
        "records": records,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.delete("/api/analytics/history")
async def clear_analytics_history(
    client_id: str | None = Header(default=None, alias="X-Client-ID"),
    authorization: str | None = Header(default=None, alias="Authorization"),
):
    owner = resolve_history_owner(client_id, authorization)
    deleted_count = delete_prediction_history(
        client_id=owner["client_id"],
        user_id=owner["user_id"],
    )

    return {
        "success": True,
        "deleted_count": deleted_count,
        "deleted": deleted_count,
        "message": "Prediction history cleared successfully.",
    }

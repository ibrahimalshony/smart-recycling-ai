from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Header,
    HTTPException,
    Query
)

from .database import (
    list_prediction_history,
    delete_prediction_history
)


router = APIRouter(tags=["Analytics"])


def normalize_client_id(client_id: str) -> str:

    try:
        return str(UUID(client_id))

    except (ValueError, AttributeError, TypeError):

        raise HTTPException(
            status_code=400,
            detail="A valid X-Client-ID UUID header is required."
        )


@router.get("/api/analytics/history")
async def get_analytics_history(

    client_id: Annotated[
        str,
        Header(alias="X-Client-ID")
    ],

    limit: int = Query(
        default=5000,
        ge=1,
        le=5000
    ),

    offset: int = Query(
        default=0,
        ge=0
    )
):

    normalized_id = normalize_client_id(client_id)

    records, total = list_prediction_history(
        client_id=normalized_id,
        limit=limit,
        offset=offset
    )

    return {
        "records": records,
        "total": total,
        "limit": limit,
        "offset": offset
    }


@router.delete("/api/analytics/history")
async def clear_analytics_history(

    client_id: Annotated[
        str,
        Header(alias="X-Client-ID")
    ]
):

    normalized_id = normalize_client_id(client_id)

    deleted_count = delete_prediction_history(
        normalized_id
    )

    return {
        "success": True,
        "deleted_count": deleted_count,
        "deleted": deleted_count,
        "message": "Prediction history cleared successfully."
    }

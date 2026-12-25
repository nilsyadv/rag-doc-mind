"""Is the service, with its database, ready?"""

from fastapi import APIRouter, HTTPException, status

from docmind.api.deps import ServicesDep

router = APIRouter(tags=["health"])


@router.get("/health")
def health(services: ServicesDep) -> dict[str, str]:
    if not services.store.is_up():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "document store unavailable")
    return {"status": "ok"}

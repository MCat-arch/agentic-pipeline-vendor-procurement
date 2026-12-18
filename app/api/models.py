from fastapi import APIRouter, Depends

from app.api.auth import require_service_token
from app.models.model_loader import model_loader

router = APIRouter(
    prefix="/api/v1",
    tags=["models"],
    dependencies=[Depends(require_service_token)],
)


@router.get("/models")
async def list_models() -> dict:
    """Expose versi aktif dan status artefak Model 1 & Model 2.

    Versi berasal dari metadata artefak yang dimuat saat startup. Endpoint ini
    tidak menyentuh MongoDB sehingga tetap bisa diakses saat database down.
    """
    return model_loader.info()

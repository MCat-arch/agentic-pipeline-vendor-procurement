from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.config import _PACKAGE_ROOT, _resolve_asset_path
from app.integration import (
    get_orchestrator_routers,
    run_recommendation_service,
    startup_orchestrator,
)


def test_resolve_asset_path_anchors_to_package_root(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    resolved = _resolve_asset_path("data/district_code_mapping.json")
    assert Path(resolved) == _PACKAGE_ROOT / "data/district_code_mapping.json"
    assert Path(resolved).exists()


def test_get_orchestrator_routers_defaults():
    routers = get_orchestrator_routers()
    assert len(routers) == 5


def test_startup_orchestrator_loads_models():
    with patch("app.integration.model_loader.load") as mock_load:
        startup_orchestrator()
        mock_load.assert_called_once()


@pytest.mark.asyncio
async def test_run_recommendation_service_delegates_and_formats():
    payload = {
        "product": {"keyword": "sarung", "category": "sarung", "quantity": 10},
        "user_location": {"latitude": -7.25, "longitude": 112.75, "city": "Surabaya"},
    }
    fake_raw = {
        "request_id": "req-123",
        "status": "partial_success",
        "recommendations": [],
        "explanation": None,
        "metadata": {},
    }
    with patch(
        "app.integration.RecommendationService.submit",
        new=AsyncMock(return_value=fake_raw),
    ) as mock_rec:
        result = await run_recommendation_service(payload)
        mock_rec.assert_awaited_once()
        assert result["request_id"] == "req-123"
        assert result["status"] == "partial_success"

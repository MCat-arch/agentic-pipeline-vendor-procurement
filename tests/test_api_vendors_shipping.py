"""Test endpoint profil vendor, quote pengiriman, dan health database."""

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.api.shipping import get_shipping_service, get_vendor_repository as shipping_vendor_repo
from app.api.vendors import (
    get_curation_repository,
    get_enrichment_repository,
    get_vendor_repository,
)
from app.database.repositories.curation_repository import CurationRepository
from app.database.repositories.enrichment_repository import EnrichmentRepository
from app.database.repositories.vendor_repository import VendorRepository

NOW = datetime.now(timezone.utc)


def vendor_doc(vendor_id="VND-1"):
    return {
        "id": vendor_id,
        "keyword": "sarung",
        "nama_toko": "Toko Contoh",
        "tipe_toko": "Toko Pakaian",
        "review": 4.8,
        "review_count": 20,
        "source": "internal_db",
        "location": {
            "latitude": -7.28,
            "longitude": 112.79,
            "geo": {"type": "Point", "coordinates": [112.79, -7.28]},
            "district_code": "357801",
        },
        "embedding": [0.1] * 384,
        "embedding_text": "rahasia internal",
    }


def shipping_payload(vendor_id="VND-1"):
    return {
        "vendor_id": vendor_id,
        "request": {
            "product": {"category": "sarung", "keyword": "sarung", "quantity": 2},
            "user_location": {
                "latitude": -7.2575,
                "longitude": 112.7521,
                "district_code": "357802",
            },
            "shipping": {"enabled": True, "total_weight_gram": 1500, "item_value_idr": 200000},
        },
    }


def test_get_vendor_profile_returns_vendor_with_supporting_data(
    mock_db, api_app, auth_headers
):
    async def seed():
        await VendorRepository(mock_db).upsert_vendor(vendor_doc())
        await CurationRepository(mock_db).upsert_evaluation(
            vendor_id="VND-1", category="sarung", status="VALID", confidence=0.9
        )
        await EnrichmentRepository(mock_db).save_result(
            vendor_id="VND-1",
            task_type="business",
            payload={"status": "success"},
            expires_at=NOW + timedelta(hours=1),
        )
        # Cache kedaluwarsa tidak boleh dikembalikan.
        await EnrichmentRepository(mock_db).save_result(
            vendor_id="VND-1",
            task_type="product:old",
            payload={"match_status": "not_found"},
            expires_at=NOW - timedelta(hours=1),
        )

    import asyncio

    asyncio.run(seed())

    api_app.dependency_overrides[get_vendor_repository] = lambda: VendorRepository(mock_db)
    api_app.dependency_overrides[get_curation_repository] = lambda: CurationRepository(mock_db)
    api_app.dependency_overrides[get_enrichment_repository] = lambda: EnrichmentRepository(mock_db)
    try:
        with TestClient(api_app) as client:
            response = client.get("/api/v1/vendors/VND-1", headers=auth_headers)
            missing = client.get("/api/v1/vendors/TIDAK-ADA", headers=auth_headers)
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["vendor"]["id"] == "VND-1"
    assert "embedding" not in body["vendor"]
    assert body["curation"][0]["status"] == "VALID"
    assert [row["task_type"] for row in body["enrichment"]] == ["business"]
    assert missing.status_code == 404


def test_shipping_quote_endpoint_forwards_inputs_and_skips_when_unconfigured(
    mock_db, api_app, auth_headers
):
    async def seed():
        await VendorRepository(mock_db).upsert_vendor(vendor_doc())

    import asyncio

    asyncio.run(seed())
    seen = {}

    class FakeShippingService:
        async def get_quote(self, **kwargs):
            seen.update(kwargs)
            return {
                "status": "skipped",
                "reason": "PROVIDER_NOT_CONFIGURED",
                "provider": "none",
                "rates": [],
            }

    api_app.dependency_overrides[shipping_vendor_repo] = lambda: VendorRepository(mock_db)
    api_app.dependency_overrides[get_shipping_service] = lambda: FakeShippingService()
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/shipping/quotes",
                json=shipping_payload(),
                headers=auth_headers,
            )
            missing = client.post(
                "/api/v1/shipping/quotes",
                json=shipping_payload("TIDAK-ADA"),
                headers=auth_headers,
            )
            invalid = client.post(
                "/api/v1/shipping/quotes",
                json={
                    **shipping_payload(),
                    "request": {
                        **shipping_payload()["request"],
                        "user_location": {"latitude": 200, "longitude": 112.75},
                    },
                },
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["status"] == "skipped"
    assert response.json()["reason"] == "PROVIDER_NOT_CONFIGURED"
    assert seen["vendor"]["id"] == "VND-1"
    assert seen["request"]["shipping"]["total_weight_gram"] == 1500
    assert seen["business"] is None and seen["product"] is None
    assert missing.status_code == 404
    assert invalid.status_code == 422


def test_health_exposes_database_status_without_failing(api_app, auth_headers):
    with TestClient(api_app) as client:
        response = client.get("/api/v1/health", headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {"curation_loaded", "ranking_loaded"}
    assert "database" in body
    assert body["database"]["connected"] in {True, False}
    assert body["database"]["status"] in {"ok", "unavailable"}

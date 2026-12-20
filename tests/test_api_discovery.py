from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api.discovery import (
    get_discovery_log_repository,
    get_discovery_runner,
)
from app.graph.runner import RecommendationRunResult

NOW = datetime.now(timezone.utc).isoformat()


class RecordingLogRepository:
    def __init__(self):
        self.docs = {}
        self.calls = []

    async def create_request(self, request_id, request_payload):
        self.calls.append(("create", request_id))
        doc = {
            "request_id": request_id,
            "status": "processing",
            "request": request_payload,
            "response": None,
            "errors": [],
        }
        self.docs[request_id] = doc
        return doc

    async def update_result(
        self,
        request_id,
        *,
        status,
        response=None,
        errors=None,
        execution_trace=None,
    ):
        self.calls.append(("update", request_id, status))
        doc = self.docs[request_id]
        doc["status"] = status
        doc["response"] = response
        doc["errors"] = errors or []
        doc["execution_trace"] = execution_trace

    async def get_by_request_id(self, request_id):
        return self.docs.get(request_id)


def discovery_payload(**overrides):
    payload = {
        "product": {
            "category": "kardus",
            "keyword": "kardus",
            "specifications": {},
            "quantity": 5,
            "unit": "pcs",
        },
        "user_location": {
            "latitude": -6.919932,
            "longitude": 107.646475,
            "address_text": "Bandung",
        },
        "max_distance_km": 25.0,
        "weights": {"distance": 0.4, "rating": 0.3, "review_count": 0.3},
        "shipping": {"enabled": True},
        "language": "id",
    }
    payload.update(overrides)
    return payload


def _reviews(count=15):
    # Sengaja tidak berurutan agar serializer harus mengurutkan terbaru dulu.
    order = [15, 3, 11, 1, 7, 14, 5, 9, 2, 13, 6, 10, 4, 12, 8][:count]
    return [
        {
            "nama": f"Reviewer {day}",
            "foto_profil": f"https://foto.example/{day}.jpg",
            "rating": 5,
            "isi_review": f"Ulasan hari ke-{day}",
            "tanggal_review": f"2026-01-{day:02d}T00:00:00Z",
            "foto_ulasan": None,
        }
        for day in order
    ]


def discovery_response(request_id, *, status="success"):
    reviews = _reviews()
    vendor = {
        "id": "gp:PLACE1",
        "keyword": "kardus",
        "nama_toko": "Toko Kardus Bandung",
        "tipe_toko": "Toko Perlengkapan",
        "keakuratan": None,
        "jarak": 9.99,
        "distance_km": 1.455,
        "review": 4.7,
        "review_count": 120,
        "review_user": reviews,
        "jam_buka": "Senin: 08.00-17.00",
        "website": "https://toko.example",
        "telephone": "0812-0000-0000",
        "link_gmaps": "https://www.google.com/maps/place/?q=place_id:PLACE1",
        "place_id": "PLACE1",
        "source": "google_places",
        "location": {
            "latitude": -6.9199,
            "longitude": 107.6465,
            "address": "Jl. Contoh No. 1, Bandung",
            "city": None,
            "district_name": None,
            "district_code": None,
        },
    }
    recommendations = []
    if status in {"success", "partial_success"}:
        recommendations.append(
            {
                "vendor_id": "gp:PLACE1",
                "rank": 1,
                "ranking_score": 0.91,
                "curation_status": "VALID",
                "vendor": vendor,
                "business_enrichment": {
                    "status": "success",
                    "formatted_address": "Jl. Contoh No. 1, Bandung",
                    "phone": "0812-0000-0000",
                    "website": "https://toko.example",
                    "reviews": reviews[:5],
                    "provenance": {
                        "source_type": "google_places",
                        "retrieved_at": NOW,
                    },
                },
                "product_enrichment": {
                    "match_status": "matched",
                    "matched_product_name": "Kardus Packing",
                    "unit_price": 50000.0,
                    "weight_per_unit_gram": 300.0,
                    "stock_status": "tersedia",
                },
                "shipping": {
                    "status": "available",
                    "rates": [
                        {
                            "courier_name": "JNE",
                            "service_name": "Reguler",
                            "total_price": 12000.0,
                            "etd": "2-3 hari",
                        }
                    ],
                },
            }
        )
    return {
        "request_id": request_id,
        "status": status,
        "recommendations": recommendations,
        "explanation": {
            "summary": "Toko Kardus Bandung direkomendasikan.",
            "vendor_explanations": ["Penjelasan vendor."],
            "limitations": [],
        },
        "metadata": {},
        "created_at": NOW,
    }


def _set_overrides(api_app, logs, runner):
    api_app.dependency_overrides[get_discovery_runner] = lambda: runner
    api_app.dependency_overrides[get_discovery_log_repository] = lambda: logs


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer token-salah"},
        {"Authorization": "Basic abc"},
    ],
)
def test_post_ai_discovery_requires_bearer_token(api_app, headers):
    with TestClient(api_app) as client:
        response = client.post(
            "/api/v1/ai-discovery", json=discovery_payload(), headers=headers
        )

    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_post_ai_discovery_defaults_top_k_three_and_returns_vendor_record(
    api_app, auth_headers
):
    seen = {}
    logs = RecordingLogRepository()

    async def fake_runner(request_data, *, request_id):
        seen["request_id"] = request_id
        seen["payload"] = request_data
        return RecommendationRunResult(
            response=discovery_response(request_id),
            execution_trace=[{"node": "discover_external_vendors", "status": "ok"}],
        )

    _set_overrides(api_app, logs, fake_runner)
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/ai-discovery",
                json=discovery_payload(),
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    request_id = body["request_id"]

    # Default top_k = 3 dan penanda mode/route ikut diteruskan ke service/log.
    assert seen["request_id"] == request_id
    assert seen["payload"]["top_k"] == 3
    assert seen["payload"]["_route"] == "ai_discovery"
    assert logs.docs[request_id]["request"]["top_k"] == 3
    assert logs.docs[request_id]["request"]["_route"] == "ai_discovery"
    assert logs.docs[request_id]["status"] == "completed"

    assert body["status"] == "success"
    assert body["message"]
    assert body["summary"]["total_vendors"] == 1
    assert body["metadata"]["mode"] == "ai_discovery"
    assert body["metadata"]["business_enrichment"] == "success"

    vendor = body["vendors"][0]
    assert vendor["vendor_id"] == "gp:PLACE1"
    assert vendor["location"]["distance_km"] == 1.455
    record = vendor["vendor_record"]

    # 13 kolom standar + place_id + source + location (GeoJSON [lon, lat]).
    assert set(record) == {
        "id",
        "keyword",
        "nama_toko",
        "tipe_toko",
        "keakuratan",
        "jarak",
        "review",
        "review_count",
        "review_user",
        "jam_buka",
        "website",
        "telephone",
        "link_gmaps",
        "place_id",
        "source",
        "location",
    }
    assert record["id"] == "gp:PLACE1"
    assert record["place_id"] == "PLACE1"
    assert record["source"] == "google_places"
    assert record["jarak"] == 1.455  # jarak ranking, bukan kolom statis 9.99
    assert record["review"] == 4.7
    assert record["review_count"] == 120
    assert record["location"]["latitude"] == -6.9199
    assert record["location"]["longitude"] == 107.6465
    assert record["location"]["geo"] == {
        "type": "Point",
        "coordinates": [107.6465, -6.9199],
    }
    assert record["location"]["address"] == "Jl. Contoh No. 1, Bandung"

    # review_user defense-in-depth: hanya 10 review terbaru, urut menurun.
    assert len(record["review_user"]) == 10
    assert [item["tanggal_review"] for item in record["review_user"]] == [
        f"2026-01-{day:02d}T00:00:00Z" for day in range(15, 5, -1)
    ]
    assert record["review_user"][0]["nama"] == "Reviewer 15"
    assert set(record["review_user"][0]) == {
        "nama",
        "foto_profil",
        "rating",
        "isi_review",
        "tanggal_review",
        "foto_ulasan",
    }


def test_post_ai_discovery_rejects_top_k_above_three_before_runner(
    api_app, auth_headers
):
    calls = []

    async def fake_runner(request_data, *, request_id):
        calls.append(request_data)
        return discovery_response(request_id)

    logs = RecordingLogRepository()
    _set_overrides(api_app, logs, fake_runner)
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/ai-discovery",
                json=discovery_payload(top_k=4),
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 422
    assert calls == []
    assert logs.calls == []


def test_post_ai_discovery_runner_exception_maps_to_500(api_app, auth_headers):
    async def failing_runner(request_data, *, request_id):
        raise RuntimeError("detail internal rahasia")

    logs = RecordingLogRepository()
    _set_overrides(api_app, logs, failing_runner)
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/ai-discovery",
                json=discovery_payload(top_k=3),
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 500
    body = response.json()
    assert body["status"] == "processing_error"
    assert body["vendors"] == []
    assert body["metadata"]["mode"] == "ai_discovery"
    assert "detail internal rahasia" not in response.text
    request_id = body["request_id"]
    assert logs.docs[request_id]["status"] == "failed"

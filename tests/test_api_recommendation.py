from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api.recommendation import get_log_repository, get_recommendation_runner
from app.main import app

NOW = datetime.now(timezone.utc).isoformat()


class ApiLogRepository:
    def __init__(self):
        self.docs = {}

    async def create_request(self, request_id, request_payload):
        doc = {
            "request_id": request_id,
            "status": "processing",
            "request": request_payload,
            "response": None,
            "errors": [],
        }
        self.docs[request_id] = doc
        return doc

    async def mark_failed(self, request_id, errors=None):
        doc = self.docs.setdefault(request_id, {"request_id": request_id})
        doc["status"] = "failed"
        doc["errors"] = errors or []

    async def get_by_request_id(self, request_id):
        return self.docs.get(request_id)


def valid_payload(**overrides):
    payload = {
        "product": {
            "category": "sarung",
            "keyword": "sarung",
            "specifications": {},
            "quantity": 2,
            "unit": "pcs",
        },
        "user_location": {"latitude": -7.2575, "longitude": 112.7521},
        "max_distance_km": 25.0,
        "top_k": 2,
        "weights": {"distance": 0.4, "rating": 0.3, "review_count": 0.3},
        "shipping": {"enabled": True},
        "language": "id",
    }
    payload.update(overrides)
    return payload


def response_payload(request_id, status="no_recommendation"):
    return {
        "request_id": request_id,
        "status": status,
        "recommendations": [],
        "explanation": None,
        "metadata": {"test": True},
        "created_at": NOW,
    }


def test_post_recommend_rejects_invalid_payload_before_runner():
    calls = []

    async def fake_runner(request_data, *, request_id):
        calls.append(request_id)
        return response_payload(request_id)

    logs = ApiLogRepository()
    app.dependency_overrides[get_recommendation_runner] = lambda: fake_runner
    app.dependency_overrides[get_log_repository] = lambda: logs
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/recommend",
                json=valid_payload(
                    weights={"distance": 0.8, "rating": 0.8, "review_count": 0.8}
                ),
            )
            invalid_top_k = client.post("/api/v1/recommend", json=valid_payload(top_k=4))
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
    assert invalid_top_k.status_code == 422
    assert calls == []
    assert logs.docs == {}


def test_post_and_get_recommend_roundtrip():
    seen = {}
    logs = ApiLogRepository()

    async def fake_runner(request_data, *, request_id):
        seen["request_id"] = request_id
        seen["payload"] = request_data
        result = response_payload(request_id, "no_recommendation")
        # Meniru build_response yang menyimpan hasil akhir ke recommendation_logs.
        logs.docs[request_id].update(status="completed", response=result)
        return result

    app.dependency_overrides[get_recommendation_runner] = lambda: fake_runner
    app.dependency_overrides[get_log_repository] = lambda: logs
    try:
        with TestClient(app) as client:
            post = client.post("/api/v1/recommend", json=valid_payload())
            request_id = post.json()["request_id"]
            get = client.get(f"/api/v1/recommend/{request_id}")
            missing = client.get("/api/v1/recommend/tidak-ada")
    finally:
        app.dependency_overrides.clear()

    assert post.status_code == 200
    assert post.json()["status"] == "no_recommendation"
    assert seen["request_id"] == request_id
    assert seen["payload"]["product"]["keyword"] == "sarung"
    assert logs.docs[request_id]["status"] == "completed"

    assert get.status_code == 200
    assert get.json()["request_id"] == request_id
    assert missing.status_code == 404


def test_post_recommend_runner_exception_returns_500_processing_error():
    async def failing_runner(request_data, *, request_id):
        raise RuntimeError("model atau database gagal")

    logs = ApiLogRepository()
    app.dependency_overrides[get_recommendation_runner] = lambda: failing_runner
    app.dependency_overrides[get_log_repository] = lambda: logs
    try:
        with TestClient(app) as client:
            post = client.post("/api/v1/recommend", json=valid_payload())
            request_id = post.json()["request_id"]
            get = client.get(f"/api/v1/recommend/{request_id}")
    finally:
        app.dependency_overrides.clear()

    assert post.status_code == 500
    body = post.json()
    assert body["status"] == "processing_error"
    assert body["recommendations"] == []
    assert body["metadata"]["errors"][0]["type"] == "processing_error"
    assert logs.docs[request_id]["status"] == "failed"
    assert get.status_code == 500
    assert get.json()["status"] == "processing_error"


def test_post_recommend_graph_validation_error_maps_to_422():
    async def validation_runner(request_data, *, request_id):
        return response_payload(request_id, "validation_error")

    logs = ApiLogRepository()
    app.dependency_overrides[get_recommendation_runner] = lambda: validation_runner
    app.dependency_overrides[get_log_repository] = lambda: logs
    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/recommend", json=valid_payload())
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
    assert response.json()["status"] == "validation_error"


def test_get_recommend_processing_returns_202():
    logs = ApiLogRepository()
    logs.docs["req-processing"] = {
        "request_id": "req-processing",
        "status": "processing",
        "response": None,
        "errors": [],
    }
    app.dependency_overrides[get_log_repository] = lambda: logs
    try:
        with TestClient(app) as client:
            response = client.get("/api/v1/recommend/req-processing")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 202
    assert response.json() == {"request_id": "req-processing", "status": "processing"}

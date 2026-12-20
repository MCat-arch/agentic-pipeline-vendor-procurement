from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api.recommendation import get_log_repository, get_recommendation_runner
from app.graph.runner import RecommendationRunResult

NOW = datetime.now(timezone.utc).isoformat()


class RecordingLogRepository:
    def __init__(self, *, fail_create=False, fail_update=False):
        self.docs = {}
        self.calls = []
        self.fail_create = fail_create
        self.fail_update = fail_update

    async def create_request(self, request_id, request_payload):
        self.calls.append(("create", request_id))
        if self.fail_create:
            raise ConnectionError("database tidak dapat dijangkau")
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
        if self.fail_update:
            raise ConnectionError("database tidak dapat dijangkau")
        doc = self.docs.setdefault(
            request_id, {"request_id": request_id, "response": None, "errors": []}
        )
        doc["status"] = status
        if response is not None:
            doc["response"] = response
        if errors is not None:
            doc["errors"] = errors
        if execution_trace is not None:
            doc["execution_trace"] = execution_trace

    async def get_by_request_id(self, request_id):
        self.calls.append(("read", request_id))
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


def _set_overrides(api_app, logs, runner):
    api_app.dependency_overrides[get_recommendation_runner] = lambda: runner
    api_app.dependency_overrides[get_log_repository] = lambda: logs


def test_post_recommendations_forces_top_k_one(api_app, auth_headers):
    seen = {}

    async def fake_runner(request_data, *, request_id):
        seen["top_k"] = request_data["top_k"]
        return response_payload(request_id, "no_recommendation")

    logs = RecordingLogRepository()
    _set_overrides(api_app, logs, fake_runner)
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/recommendations",
                json=valid_payload(top_k=3),
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 200
    assert seen["top_k"] == 1
    # Payload yang tercatat di log juga memakai top_k efektif = 1.
    request_id = response.json()["request_id"]
    assert logs.docs[request_id]["request"]["top_k"] == 1


def test_post_recommendations_rejects_invalid_payload_before_runner(
    api_app, auth_headers
):
    calls = []

    async def fake_runner(request_data, *, request_id):
        calls.append(request_id)
        return response_payload(request_id)

    logs = RecordingLogRepository()
    _set_overrides(api_app, logs, fake_runner)
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/recommendations",
                json=valid_payload(
                    weights={"distance": 0.8, "rating": 0.8, "review_count": 0.8}
                ),
                headers=auth_headers,
            )
            invalid_top_k = client.post(
                "/api/v1/recommendations",
                json=valid_payload(top_k=4),
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 422
    assert invalid_top_k.status_code == 422
    assert calls == []
    assert logs.calls == []


def test_post_and_get_recommendations_roundtrip_is_single_writer(
    api_app, auth_headers
):
    seen = {}
    logs = RecordingLogRepository()

    async def fake_runner(request_data, *, request_id):
        seen["request_id"] = request_id
        seen["payload"] = request_data
        return RecommendationRunResult(
            response=response_payload(request_id, "no_recommendation"),
            execution_trace=[{"node": "validate_request", "status": "ok"}],
        )

    _set_overrides(api_app, logs, fake_runner)
    try:
        with TestClient(api_app) as client:
            post = client.post(
                "/api/v1/recommendations",
                json=valid_payload(),
                headers={**auth_headers, "X-Request-ID": "client-correlation-123"},
            )
            request_id = post.json()["request_id"]
            get = client.get(
                f"/api/v1/recommendations/{request_id}", headers=auth_headers
            )
            missing = client.get("/api/v1/recommendations/tidak-ada", headers=auth_headers)
    finally:
        api_app.dependency_overrides.clear()

    assert post.status_code == 200
    body = post.json()
    assert body["status"] == "no_recommendation"
    assert "recommendations" not in body
    assert body["vendors"] == []
    assert body["summary"]["total_vendors"] == 0
    assert body["message"]
    assert post.headers["X-Request-ID"] == "client-correlation-123"
    assert request_id != "client-correlation-123"
    assert seen["request_id"] == request_id
    assert seen["payload"]["product"]["keyword"] == "sarung"
    # Log internal tetap menyimpan respons lengkap (mekanisme log tidak berubah).
    assert logs.docs[request_id]["status"] == "completed"
    assert logs.docs[request_id]["response"]["recommendations"] == []
    assert logs.docs[request_id]["execution_trace"] == [
        {"node": "validate_request", "status": "ok"}
    ]

    assert get.status_code == 200
    assert get.json() == body
    assert get.json()["request_id"] == request_id
    assert missing.status_code == 404

    writes = [call for call in logs.calls if call[0] in {"create", "update"}]
    assert writes == [
        ("create", request_id),
        ("update", request_id, "completed"),
    ]
    assert logs.calls.count(("read", request_id)) == 1


def test_post_recommendations_runner_exception_is_recorded_once_as_failed(
    api_app, auth_headers
):
    async def failing_runner(request_data, *, request_id):
        raise RuntimeError("detail internal rahasia tidak boleh bocor")

    logs = RecordingLogRepository()
    _set_overrides(api_app, logs, failing_runner)
    try:
        with TestClient(api_app) as client:
            post = client.post(
                "/api/v1/recommendations",
                json=valid_payload(),
                headers=auth_headers,
            )
            request_id = post.json()["request_id"]
            get = client.get(
                f"/api/v1/recommendations/{request_id}", headers=auth_headers
            )
    finally:
        api_app.dependency_overrides.clear()

    assert post.status_code == 500
    body = post.json()
    assert body["status"] == "processing_error"
    assert body["message"] == "Pipeline rekomendasi gagal diproses."
    assert "recommendations" not in body
    assert body["vendors"] == []
    assert set(body["metadata"]) == {
        "business_enrichment",
        "product_enrichment",
        "shipping_enrichment",
    }
    assert "errors" not in body["metadata"]
    assert "detail internal rahasia" not in post.text
    assert logs.docs[request_id]["status"] == "failed"
    # Respons internal lengkap tetap tercatat di log untuk kebutuhan backend.
    assert logs.docs[request_id]["response"]["status"] == "processing_error"
    assert logs.docs[request_id]["response"]["metadata"]["errors"][0]["type"] == "processing_error"
    assert [call[0] for call in logs.calls[:2]] == ["create", "update"]
    assert logs.calls[1][2] == "failed"

    assert get.status_code == 500
    assert get.json() == body


def test_post_recommendations_graph_validation_error_maps_to_422(
    api_app, auth_headers
):
    logs = RecordingLogRepository()

    async def validation_runner(request_data, *, request_id):
        return response_payload(request_id, "validation_error")

    _set_overrides(api_app, logs, validation_runner)
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/recommendations",
                json=valid_payload(),
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 422
    request_id = response.json()["request_id"]
    assert response.json()["status"] == "validation_error"
    assert logs.calls == [
        ("create", request_id),
        ("update", request_id, "failed"),
    ]


def test_update_log_failure_does_not_retry_or_hide_success(api_app, auth_headers):
    logs = RecordingLogRepository(fail_update=True)

    async def fake_runner(request_data, *, request_id):
        return response_payload(request_id, "no_recommendation")

    _set_overrides(api_app, logs, fake_runner)
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/recommendations",
                json=valid_payload(),
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 200
    request_id = response.json()["request_id"]
    assert logs.calls == [
        ("create", request_id),
        ("update", request_id, "completed"),
    ]


def test_create_log_failure_does_not_retry_or_hide_success(api_app, auth_headers):
    logs = RecordingLogRepository(fail_create=True)

    async def fake_runner(request_data, *, request_id):
        return response_payload(request_id, "no_recommendation")

    _set_overrides(api_app, logs, fake_runner)
    try:
        with TestClient(api_app) as client:
            response = client.post(
                "/api/v1/recommendations",
                json=valid_payload(),
                headers=auth_headers,
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 200
    request_id = response.json()["request_id"]
    assert logs.calls == [
        ("create", request_id),
        ("update", request_id, "completed"),
    ]


def test_get_recommendation_processing_is_read_only(api_app, auth_headers):
    logs = RecordingLogRepository()
    logs.docs["req-processing"] = {
        "request_id": "req-processing",
        "status": "processing",
        "response": None,
        "errors": [],
    }
    api_app.dependency_overrides[get_log_repository] = lambda: logs
    try:
        with TestClient(api_app) as client:
            response = client.get(
                "/api/v1/recommendations/req-processing", headers=auth_headers
            )
    finally:
        api_app.dependency_overrides.clear()

    assert response.status_code == 202
    assert response.json() == {
        "request_id": "req-processing",
        "status": "processing",
    }
    assert logs.calls == [("read", "req-processing")]

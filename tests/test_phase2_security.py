"""Test keamanan dan kontrak HTTP Tahap 2 (auth, docs, alias, X-Request-ID)."""

import logging
import uuid

import pytest
from fastapi.testclient import TestClient

from app.api.recommendation import get_log_repository
from app.api.shipping import (
    get_shipping_service,
    get_vendor_repository as shipping_vendor_repo,
)
from app.config import Settings
from app.main import create_app

TEST_TOKEN = "test-service-token-0123456789abcdef"


def make_app(**overrides):
    values = {
        "_env_file": None,
        "app_env": "test",
        "orchestrator_service_token": TEST_TOKEN,
        "enable_legacy_routes": False,
        "expose_api_docs": False,
    }
    values.update(overrides)
    return create_app(Settings(**values))


def valid_payload():
    return {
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


def shipping_payload():
    return {"vendor_id": "VND-1", "request": valid_payload()}


AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/api/v1/health", None),
        ("GET", "/api/v1/models", None),
        ("GET", "/api/v1/vendors/VND-1", None),
        ("POST", "/api/v1/recommendations", valid_payload()),
        ("POST", "/api/v1/ai-discovery", valid_payload()),
        ("GET", "/api/v1/recommendations/some-request-id", None),
        ("POST", "/api/v1/shipping/quotes", shipping_payload()),
    ],
)
def test_every_api_v1_route_requires_token(method, path, body, api_app):
    with TestClient(api_app) as client:
        response = client.request(method, path, json=body)

    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_auth_failures_are_uniform_and_secret_never_leaked(api_app, caplog):
    wrong_secret = "wrong-secret-token-should-not-appear"
    bad_headers = [
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": f"Bearer {wrong_secret}"},
        {"Authorization": "Bearer   "},
        {"Authorization": f"Bearer {TEST_TOKEN} extra"},
    ]
    responses = []
    with caplog.at_level(logging.DEBUG):
        with TestClient(api_app) as client:
            for headers in bad_headers:
                responses.append(client.get("/api/v1/models", headers=headers))
            ok = client.get("/api/v1/models", headers=AUTH_HEADERS)

    for response in responses:
        assert response.status_code == 401
        assert response.json() == {"detail": "Not authenticated"}
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert wrong_secret not in response.text
        assert TEST_TOKEN not in response.text

    assert ok.status_code == 200
    assert "curation" in ok.json()
    assert wrong_secret not in caplog.text
    assert TEST_TOKEN not in caplog.text


def test_empty_server_secret_fails_closed():
    app = make_app(orchestrator_service_token="")
    with TestClient(app) as client:
        response = client.get(
            "/api/v1/models",
            headers={"Authorization": "Bearer token-apapun"},
        )
    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}


def test_public_health_is_minimal_and_does_not_touch_private_details(api_app):
    with TestClient(api_app) as client:
        public = client.get("/health")
        protected = client.get("/api/v1/health", headers=AUTH_HEADERS)

    assert public.status_code == 200
    assert public.json() == {"status": "ok"}
    assert protected.status_code == 200
    assert set(protected.json()["models"]) == {"curation_loaded", "ranking_loaded"}
    assert "database" in protected.json()


def test_request_id_is_validated_and_invalid_values_are_replaced(api_app):
    valid_id = "client-req_123.45"
    invalid_ids = ["short", "contains space", "bad/slash", "a" * 65]
    with TestClient(api_app) as client:
        accepted = client.get("/health", headers={"X-Request-ID": valid_id})
        replaced = [
            client.get("/health", headers={"X-Request-ID": value})
            for value in invalid_ids
        ]
        generated = client.get("/health")

    assert accepted.headers["X-Request-ID"] == valid_id
    for original, response in zip(invalid_ids, replaced):
        assert response.status_code == 200
        value = response.headers["X-Request-ID"]
        assert response.request.headers.get("X-Request-ID") == original
        assert value != original
        uuid.UUID(value)

    assert generated.status_code == 200
    generated_value = generated.headers["X-Request-ID"]
    assert generated.request.headers.get("X-Request-ID") is None
    uuid.UUID(generated_value)


def test_legacy_routes_are_not_registered_by_default(api_app):
    with TestClient(api_app) as client:
        old_post = client.post(
            "/api/v1/recommend", json=valid_payload(), headers=AUTH_HEADERS
        )
        old_get = client.get("/api/v1/recommend/abc", headers=AUTH_HEADERS)
        old_shipping = client.post(
            "/api/v1/shipping/quote", json=shipping_payload(), headers=AUTH_HEADERS
        )

    assert old_post.status_code == 404
    assert old_get.status_code == 404
    assert old_shipping.status_code == 404


def test_legacy_routes_remain_token_protected_when_enabled():
    app = make_app(enable_legacy_routes=True)

    class ReadOnlyLogs:
        async def get_by_request_id(self, request_id):
            if request_id == "req-legacy":
                return {
                    "request_id": request_id,
                    "status": "processing",
                    "response": None,
                    "errors": [],
                }
            return None

    class EmptyVendorRepo:
        async def get_by_id(self, vendor_id):
            return None

    class UnusedShippingService:
        async def get_quote(self, **kwargs):
            raise AssertionError("tidak boleh dipanggil untuk vendor yang tidak ada")

    app.dependency_overrides[get_log_repository] = lambda: ReadOnlyLogs()
    app.dependency_overrides[shipping_vendor_repo] = lambda: EmptyVendorRepo()
    app.dependency_overrides[get_shipping_service] = lambda: UnusedShippingService()
    try:
        with TestClient(app) as client:
            unauthorized_legacy = client.get("/api/v1/recommend/req-legacy")
            canonical = client.get(
                "/api/v1/recommendations/req-legacy", headers=AUTH_HEADERS
            )
            legacy = client.get(
                "/api/v1/recommend/req-legacy", headers=AUTH_HEADERS
            )
            canonical_shipping = client.post(
                "/api/v1/shipping/quotes",
                json=shipping_payload(),
                headers=AUTH_HEADERS,
            )
            legacy_shipping = client.post(
                "/api/v1/shipping/quote",
                json=shipping_payload(),
                headers=AUTH_HEADERS,
            )
    finally:
        app.dependency_overrides.clear()

    assert unauthorized_legacy.status_code == 401
    assert canonical.status_code == legacy.status_code == 202
    assert canonical.json() == legacy.json()
    assert canonical_shipping.status_code == legacy_shipping.status_code == 404
    assert canonical_shipping.json() == legacy_shipping.json()


def test_docs_are_disabled_by_default():
    app = make_app()
    with TestClient(app) as client:
        docs = client.get("/docs")
        docs_oauth = client.get("/docs/oauth2-redirect")
        redoc = client.get("/redoc")
        openapi = client.get("/openapi.json")

    assert docs.status_code == 404
    assert docs_oauth.status_code == 404
    assert redoc.status_code == 404
    assert openapi.status_code == 404


def test_openapi_only_exposes_canonical_routes_when_enabled_locally():
    app = make_app(expose_api_docs=True)
    with TestClient(app) as client:
        openapi = client.get("/openapi.json")

    assert openapi.status_code == 200
    paths = set(openapi.json()["paths"])
    assert {
        "/health",
        "/api/v1/health",
        "/api/v1/models",
        "/api/v1/recommendations",
        "/api/v1/ai-discovery",
        "/api/v1/recommendations/{request_id}",
        "/api/v1/shipping/quotes",
        "/api/v1/vendors/{vendor_id}",
    } <= paths
    assert "/api/v1/recommend" not in paths
    assert "/api/v1/recommend/{request_id}" not in paths
    assert "/api/v1/shipping/quote" not in paths

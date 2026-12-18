import socket
from fastapi.testclient import TestClient
import pytest

from app.utils.security import UnsafeURLError, validate_safe_url


def test_health_endpoints(api_app, auth_headers):
    with TestClient(api_app) as client:
        public = client.get("/health")
        protected_without_token = client.get("/api/v1/health")
        protected = client.get("/api/v1/health", headers=auth_headers)

    assert public.status_code == 200
    assert public.json() == {"status": "ok"}
    assert "X-Request-ID" in public.headers
    assert protected_without_token.status_code == 401
    assert protected.status_code == 200
    assert protected.json()["status"] == "ok"
    assert "X-Request-ID" in protected.headers


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://example.com/file",
        "http://localhost:8000",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
    ],
)
def test_validate_safe_url_blocks_unsafe(bad_url: str):
    with pytest.raises(UnsafeURLError):
        validate_safe_url(bad_url)


def test_validate_safe_url_allows_public(monkeypatch):
    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    assert validate_safe_url("https://example.com/catalog") == "https://example.com/catalog"

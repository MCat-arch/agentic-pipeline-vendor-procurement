import socket
from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.utils.security import UnsafeURLError, validate_safe_url


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "X-Request-ID" in response.headers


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

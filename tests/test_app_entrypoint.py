"""Test entrypoint Gradio Space, metadata README, dan pemisahan requirements."""

import os
import re
import runpy
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def _front_matter() -> str:
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    assert lines[0].strip() == "---"
    end = lines.index("---", 1)
    return "\n".join(lines[1:end])


def test_readme_starts_with_gradio_space_metadata():
    meta_lines = _front_matter().splitlines()
    expected = [
        "title: Vendor Procurement Orchestrator",
        "colorFrom: blue",
        "colorTo: green",
        "sdk: gradio",
        "app_file: app.py",
        "pinned: false",
        "short_description: AI Orchestrator API for Vendor Procurement",
    ]
    for line in expected:
        assert line in meta_lines
    assert "sdk: docker" not in meta_lines


def test_root_uses_gradio_entrypoint_not_docker():
    assert (ROOT / "app.py").is_file()
    assert not (ROOT / "Dockerfile").exists()
    assert not (ROOT / ".dockerignore").exists()


def test_runtime_requirements_exclude_test_tools_and_include_gradio():
    production = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    packages = [
        line.strip()
        for line in production
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert any(re.match(r"gradio(?:[<>=!~].*)?$", item, re.I) for item in packages)
    for tool in ("pytest", "pytest-asyncio", "mongomock"):
        assert not any(
            re.match(rf"{re.escape(tool)}(?:[<>=!~].*)?$", item, re.I)
            for item in packages
        )

    development = (
        (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
    )
    normalized = [line.strip() for line in development if line.strip()]
    assert "-r requirements.txt" in normalized
    for tool in ("pytest", "pytest-asyncio", "mongomock"):
        assert any(item.lower().startswith(tool) for item in normalized)


@pytest.fixture(scope="module")
def mounted_app() -> FastAPI:
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    namespace = runpy.run_path(
        str(ROOT / "app.py"), run_name="huggingface_gradio_entrypoint"
    )
    mounted = namespace["app"]
    mounted.state.settings = Settings(
        _env_file=None,
        app_env="test",
        orchestrator_service_token="",
        enable_legacy_routes=False,
        expose_api_docs=False,
    )
    return mounted


def test_gradio_root_does_not_shadow_fastapi_routes(mounted_app):
    assert isinstance(mounted_app, FastAPI)
    with TestClient(mounted_app) as client:
        page = client.get("/")
        public_health = client.get("/health")
        protected = client.get("/api/v1/models")

    assert page.status_code == 200
    assert "text/html" in page.headers.get("content-type", "")
    assert public_health.status_code == 200
    assert public_health.json() == {"status": "ok"}
    assert protected.status_code == 401

    paths = set(mounted_app.openapi()["paths"])
    expected_paths = {
        "/health",
        "/api/v1/health",
        "/api/v1/models",
        "/api/v1/recommendations",
        "/api/v1/recommendations/{request_id}",
        "/api/v1/shipping/quotes",
        "/api/v1/vendors/{vendor_id}",
    }
    assert expected_paths <= paths


def test_mounted_gradio_keeps_disabled_docs_closed():
    import gradio as gr

    from app.main import create_app

    api_app = create_app(
        Settings(
            _env_file=None,
            app_env="test",
            orchestrator_service_token="",
            expose_api_docs=False,
        )
    )
    with gr.Blocks() as demo:
        gr.Markdown("status")
    mounted = gr.mount_gradio_app(api_app, demo, path="/")

    with TestClient(mounted) as client:
        responses = [
            client.get(path)
            for path in (
                "/docs",
                "/docs/oauth2-redirect",
                "/redoc",
                "/openapi.json",
            )
        ]

    assert [response.status_code for response in responses] == [404, 404, 404, 404]
    for response in responses:
        assert "X-Request-ID" in response.headers

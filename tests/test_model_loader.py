import pytest
from fastapi.testclient import TestClient

from app.models.model_loader import (
    CURATION_MODEL_VERSION,
    ModelLoader,
    ModelNotLoadedError,
)


def test_loader_loads_both_artifacts():
    loader = ModelLoader()
    loader.load()

    assert loader.curation_ready
    assert loader.ranking_ready
    assert loader.version == CURATION_MODEL_VERSION

    info = loader.info()
    assert info["curation"]["loaded"] is True
    assert info["curation"]["classes"] == ["INVALID", "UNCERTAIN", "VALID"]
    assert "error" not in info["curation"]

    ranking = info["ranking"]
    assert ranking["loaded"] is True
    assert ranking["model_version"] == "2.0.0-ready2use"
    assert ranking["vendors_in_artifact"] == 103
    assert ranking["bayesian_C"] == pytest.approx(4.7084)
    assert ranking["bayesian_m"] == pytest.approx(11.0)


def test_loader_is_idempotent():
    loader = ModelLoader()
    loader.load()
    first_curation = loader.curation
    first_ranking = loader.ranking
    loader.load()
    assert loader.curation is first_curation
    assert loader.ranking is first_ranking


def test_loader_missing_artifacts_does_not_raise(tmp_path):
    loader = ModelLoader(
        curation_path=str(tmp_path / "missing_curation.joblib"),
        ranking_path=str(tmp_path / "missing_ranking.joblib"),
    )
    loader.load()  # tidak boleh melempar

    assert not loader.curation_ready
    assert not loader.ranking_ready
    info = loader.info()
    assert info["curation"]["loaded"] is False
    assert "FileNotFoundError" in info["curation"]["error"]
    assert info["ranking"]["loaded"] is False
    assert "FileNotFoundError" in info["ranking"]["error"]

    with pytest.raises(ModelNotLoadedError):
        _ = loader.curation
    with pytest.raises(ModelNotLoadedError):
        _ = loader.ranking


def test_loader_rejects_corrupt_artifacts(tmp_path):
    bad = tmp_path / "corrupt.joblib"
    bad.write_bytes(b"bukan joblib")
    loader = ModelLoader(curation_path=str(bad), ranking_path=str(bad))
    loader.load()

    assert not loader.curation_ready
    assert not loader.ranking_ready
    assert "error" in loader.info()["curation"]
    assert "error" in loader.info()["ranking"]


def test_models_and_health_endpoints_expose_loader_status(api_app, auth_headers):
    with TestClient(api_app) as client:
        models_response = client.get("/api/v1/models", headers=auth_headers)
        health_response = client.get("/api/v1/health", headers=auth_headers)

    assert models_response.status_code == 200
    models = models_response.json()
    assert models["curation"]["loaded"] is True
    assert models["ranking"]["loaded"] is True
    assert models["ranking"]["model_version"] == "2.0.0-ready2use"

    assert health_response.status_code == 200
    health = health_response.json()
    assert health["status"] == "ok"
    assert health["models"] == {
        "curation_loaded": True,
        "ranking_loaded": True,
    }

"""Loader artefak ML (.joblib) yang dimuat sekali saat startup.

Kontrak docs/02:
- Model 1: ``models/curation/firaza_vendor_classifier.joblib`` (Pipeline teks).
- Model 2: ``models/ranking-cbf/vendor_cbf_artifact.joblib`` (dict artefak CBF).

Loader tidak boleh menjatuhkan aplikasi bila artefak hilang/rusak: status
disimpan dan dilaporkan lewat ``GET /api/v1/health`` dan ``/api/v1/models``.
"""

import warnings
from pathlib import Path
from typing import Any, Optional

import joblib

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CURATION_MODEL_NAME = "vendor_curation"
RANKING_MODEL_NAME = "vendor_ranking"

# Artefak Model 1 tidak menyimpan metadata versi di dalam .joblib.
CURATION_MODEL_VERSION = "1.0.0"


class ModelLoadError(RuntimeError):
    """Artefak model gagal dimuat atau tidak sesuai kontrak."""


class ModelNotLoadedError(RuntimeError):
    """Service mencoba memakai model yang belum/tidak berhasil dimuat."""


def _resolve(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class ModelLoader:
    """Menyimpan artefak Model 1 & Model 2 beserta status versinya."""

    def __init__(
        self,
        curation_path: Optional[str] = None,
        ranking_path: Optional[str] = None,
    ) -> None:
        self._curation_path_override = curation_path
        self._ranking_path_override = ranking_path
        self._curation: Any = None
        self._ranking: Any = None
        self._errors: dict[str, str] = {}
        self._loaded = False

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        """Muat kedua artefak; aman dipanggil berulang."""
        if self._loaded:
            return
        self._errors.clear()

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                curation = joblib.load(self._curation_path)
            if not hasattr(curation, "predict_proba"):
                raise ModelLoadError("Model 1 tidak memiliki predict_proba")
            classes = [int(c) for c in getattr(curation, "classes_", [])]
            if set(classes) != {0, 50, 100}:
                raise ModelLoadError(f"Kelas Model 1 tidak sesuai kontrak: {classes}")
            self._curation = curation
        except Exception as exc:  # noqa: BLE001 - status dilaporkan, app tetap hidup
            self._curation = None
            self._errors[CURATION_MODEL_NAME] = f"{type(exc).__name__}: {exc}"
            logger.error("Gagal memuat Model 1: %s", self._errors[CURATION_MODEL_NAME])

        try:
            with warnings.catch_warnings():
                # Artefak dibuat dengan scikit-learn 1.6.1; peringatan versi
                # tidak boleh memenuhi log startup.
                warnings.simplefilter("ignore")
                ranking = joblib.load(self._ranking_path)
            if not isinstance(ranking, dict):
                raise ModelLoadError("Artefak Model 2 harus berupa dict")
            for key in ("vectorizer", "tfidf_matrix", "vendors_df", "bayesian_params"):
                if key not in ranking:
                    raise ModelLoadError(f"Artefak Model 2 tidak memiliki '{key}'")
            self._ranking = ranking
        except Exception as exc:  # noqa: BLE001
            self._ranking = None
            self._errors[RANKING_MODEL_NAME] = f"{type(exc).__name__}: {exc}"
            logger.error("Gagal memuat Model 2: %s", self._errors[RANKING_MODEL_NAME])

        self._loaded = True
        logger.info(
            "Model loader selesai: curation=%s ranking=%s",
            self.curation_ready,
            self.ranking_ready,
        )

    # --------------------------------------------------------------- path/config
    @property
    def _curation_path(self) -> Path:
        settings = get_settings()
        return _resolve(
            self._curation_path_override or settings.curation_model_path
        )

    @property
    def _ranking_path(self) -> Path:
        settings = get_settings()
        return _resolve(self._ranking_path_override or settings.ranking_model_path)

    # -------------------------------------------------------------- accessors
    @property
    def curation_ready(self) -> bool:
        return self._curation is not None

    @property
    def ranking_ready(self) -> bool:
        return self._ranking is not None

    @property
    def curation(self) -> Any:
        if self._curation is None:
            raise ModelNotLoadedError(
                self._errors.get(CURATION_MODEL_NAME, "Model 1 belum dimuat")
            )
        return self._curation

    @property
    def ranking(self) -> dict[str, Any]:
        if self._ranking is None:
            raise ModelNotLoadedError(
                self._errors.get(RANKING_MODEL_NAME, "Model 2 belum dimuat")
            )
        return self._ranking

    @property
    def version(self) -> str:
        """Versi artefak Model 1."""
        return CURATION_MODEL_VERSION

    def ranking_metadata(self) -> dict[str, Any]:
        """Ringkasan artefak Model 2 untuk endpoint /models."""
        if self._ranking is None:
            return {}
        params = self._ranking.get("bayesian_params", {})
        return {
            "model_name": self._ranking.get("model_name"),
            "model_version": self._ranking.get("model_version"),
            "dataset_source": self._ranking.get("dataset_source"),
            "vendors_in_artifact": int(len(self._ranking["vendors_df"])),
            "bayesian_C": params.get("C"),
            "bayesian_m": params.get("m"),
            "blacklist_keywords": self._ranking.get("blacklist_keywords", []),
        }

    def info(self) -> dict[str, Any]:
        """Status lengkap kedua model, dipakai health & /models."""
        settings = get_settings()
        curation_info: dict[str, Any] = {
            "loaded": self.curation_ready,
            "path": self._curation_path_override or settings.curation_model_path,
            "classes": ["INVALID", "UNCERTAIN", "VALID"],
            "version": self.version,
        }
        if CURATION_MODEL_NAME in self._errors:
            curation_info["error"] = self._errors[CURATION_MODEL_NAME]

        ranking_info: dict[str, Any] = {
            "loaded": self.ranking_ready,
            "path": self._ranking_path_override or settings.ranking_model_path,
        }
        if self.ranking_ready:
            ranking_info.update(self.ranking_metadata())
        if RANKING_MODEL_NAME in self._errors:
            ranking_info["error"] = self._errors[RANKING_MODEL_NAME]

        return {"curation": curation_info, "ranking": ranking_info}


# Instance tunggal yang dipakai seluruh aplikasi.
model_loader = ModelLoader()

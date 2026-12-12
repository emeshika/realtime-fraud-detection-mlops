"""Keeps the newest 'champion' model from the MLflow registry loaded in memory.

Design rules:
  * A new model is loaded in the background, NEXT TO the model that is serving traffic.
  * Only after it loaded successfully is it swapped in (a single reference assignment).
  * If looking up or loading the new version fails, the old model keeps serving.
"""
import logging
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

logger = logging.getLogger("model_manager")


@dataclass(frozen=True)
class ModelMetadata:
    threshold: float
    model_name: Optional[str] = None
    run_id: Optional[str] = None
    alias: Optional[str] = None
    train_data_sha256: Optional[str] = None
    val_pr_auc: Optional[float] = None


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    version: str
    loaded_at: float
    metadata: ModelMetadata

    def info(self) -> dict:
        return {
            "model_name": self.metadata.model_name,
            "model_version": self.version,
            "run_id": self.metadata.run_id,
            "alias": self.metadata.alias,
            "loaded_at": _iso(self.loaded_at),
            "threshold": self.metadata.threshold,
            "train_data_sha256": self.metadata.train_data_sha256,
            "val_pr_auc": self.metadata.val_pr_auc,
        }


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


class ModelManager:
    def __init__(self, get_version: Callable[[], Optional[str]],
                 load: Callable[[str], tuple[Any, ModelMetadata]], poll_seconds: float = 10.0):
        self._get_version = get_version
        self._load = load
        self._poll_seconds = poll_seconds
        self._current: Optional[LoadedModel] = None
        self._refresh_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_check: Optional[float] = None
        self.last_error: Optional[str] = None

    @property
    def current(self) -> Optional[LoadedModel]:
        """The model that is serving right now (read without a lock; swaps are atomic)."""
        return self._current

    def refresh(self) -> str:
        """Check the registry once. Returns: loaded, unchanged, no_champion,
        registry_error or load_failed."""
        with self._refresh_lock:
            self.last_check = time.time()
            try:
                version = self._get_version()
            except Exception as exc:  # registry unreachable etc.
                self.last_error = f"registry lookup failed: {exc}"
                logger.error(self.last_error)
                return "registry_error"
            if version is None:
                return "no_champion"
            version = str(version)
            if self._current is not None and self._current.version == version:
                self.last_error = None  # registry points at what we serve again: nothing is wrong now
                return "unchanged"
            try:
                model, metadata = self._load(version)
            except Exception as exc:
                # Old model (if any) stays in place. A failed version is retried on the next check.
                self.last_error = f"failed to load version {version}: {exc}"
                logger.error(self.last_error)
                return "load_failed"
            self._current = LoadedModel(model=model, version=version, loaded_at=time.time(),
                                        metadata=metadata)
            self.last_error = None
            logger.info("Model version %s is now serving.", version)
            return "loaded"

    def status(self) -> dict:
        cur = self._current
        return {
            "model_loaded": cur is not None,
            "model_name": cur.metadata.model_name if cur else None,
            "model_version": cur.version if cur else None,
            "loaded_at": _iso(cur.loaded_at) if cur else None,
            "last_check": _iso(self.last_check),
            "last_error": self.last_error,
        }

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="model-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self._poll_seconds):
            try:
                self.refresh()
            except Exception:
                logger.exception("Unexpected error in model watcher")


def _optional_probability(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and 0 <= value <= 1 else None


def make_mlflow_backend(tracking_uri: str, model_name: str, alias: str, fallback_threshold: float):
    """Return (get_version, load) functions backed by the MLflow model registry."""
    import mlflow
    import mlflow.sklearn
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    def get_version() -> Optional[str]:
        try:
            registered = client.get_registered_model(model_name)
        except MlflowException as exc:
            if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None
            raise
        version = registered.aliases.get(alias)
        return str(version) if version is not None else None

    def load(version: str):
        mv = client.get_model_version(model_name, version)
        threshold = _optional_probability(mv.tags.get("decision_threshold"))
        train_hash = mv.tags.get("train_data_sha256")
        val_pr_auc = _optional_probability(mv.tags.get("val_pr_auc"))
        if mv.run_id and (train_hash is None or val_pr_auc is None):
            try:
                run = client.get_run(mv.run_id)
            except MlflowException as exc:
                if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
            else:
                if train_hash is None:
                    train_hash = run.data.params.get("train_data_sha256")
                if val_pr_auc is None:
                    val_pr_auc = _optional_probability(run.data.metrics.get("val_pr_auc"))
        metadata = ModelMetadata(
            model_name=mv.name, run_id=mv.run_id or None, alias=alias,
            threshold=fallback_threshold if threshold is None else threshold,
            train_data_sha256=train_hash, val_pr_auc=val_pr_auc,
        )
        return mlflow.sklearn.load_model(f"models:/{model_name}/{version}"), metadata

    return get_version, load

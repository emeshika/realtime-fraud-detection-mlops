"""Keeps the newest 'champion' model from the MLflow registry loaded in memory.

Design rules:
  * A new model is loaded in the background, NEXT TO the model that is serving traffic.
  * Only after it loaded successfully is it swapped in (a single reference assignment).
  * If looking up or loading the new version fails, the old model keeps serving.
"""
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

logger = logging.getLogger("model_manager")


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    version: str
    loaded_at: float


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


class ModelManager:
    def __init__(self, get_version: Callable[[], Optional[str]],
                 load: Callable[[str], Any], poll_seconds: float = 10.0):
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
                model = self._load(version)
            except Exception as exc:
                # Old model (if any) stays in place. A failed version is retried on the next check.
                self.last_error = f"failed to load version {version}: {exc}"
                logger.error(self.last_error)
                return "load_failed"
            self._current = LoadedModel(model=model, version=version, loaded_at=time.time())
            self.last_error = None
            logger.info("Model version %s is now serving.", version)
            return "loaded"

    def status(self) -> dict:
        cur = self._current
        return {
            "model_loaded": cur is not None,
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


def make_mlflow_backend(tracking_uri: str, model_name: str, alias: str):
    """Return (get_version, load) functions backed by the MLflow model registry."""
    import mlflow
    import mlflow.sklearn
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    def get_version() -> Optional[str]:
        try:
            return str(client.get_model_version_by_alias(model_name, alias).version)
        except MlflowException as exc:
            if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None  # no champion registered yet
            raise

    def load(version: str):
        # Load an explicit version (not the alias) so we load exactly what we just checked.
        return mlflow.sklearn.load_model(f"models:/{model_name}/{version}")

    return get_version, load

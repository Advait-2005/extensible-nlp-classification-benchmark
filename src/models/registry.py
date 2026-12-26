from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable
import numpy as np

MODEL_REGISTRY: dict[str, type["BaseTextClassifier"]] = {}


def register_model(name: str) -> Callable:
    """Decorator that registers a classifier class under a short config key."""

    def decorator(cls: type["BaseTextClassifier"]) -> type["BaseTextClassifier"]:
        cls.registry_name = name
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


class BaseTextClassifier(ABC):
    """Unified contract inherited by all linear, embedding, and transformer models."""

    registry_name: str = "base"

    def __init__(self, labels: list[str], cfg: dict) -> None:
        self.labels = list(labels)
        self.cfg = cfg

    @abstractmethod
    def fit(
        self,
        train_texts: list[str],
        train_y: np.ndarray,
        val_texts: list[str] | None = None,
        val_y: np.ndarray | None = None,
    ) -> "BaseTextClassifier":
        ...

    @abstractmethod
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        ...

    def predict(self, texts: list[str]) -> np.ndarray:
        probs = self.predict_proba(texts)
        return np.argmax(probs, axis=1)

    @abstractmethod
    def save(self, artifact_dir: str | Path) -> Path:
        ...

    @classmethod
    @abstractmethod
    def load(cls, artifact_dir: str | Path) -> "BaseTextClassifier":
        ...

    @staticmethod
    def artifact_size_mb(path: str | Path) -> float:
        p = Path(path)
        if p.is_file():
            total_bytes = p.stat().st_size
        else:
            total_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return round(total_bytes / (1024 * 1024), 2)


def build_model(name: str, labels: list[str], cfg: dict) -> BaseTextClassifier:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](labels=labels, cfg=cfg)

"""Train-only PCA feature reduction for Track A model experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


class PCAError(ValueError):
    """Raised when PCA inputs or persisted state are invalid."""


def fit_pca(
    train_features: object, *, n_components: int, random_state: int = 42
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, object]]:
    """Fit PCA on training rows only and return state, transformed train rows, and report."""
    values = _features(train_features, "train_features")
    if not isinstance(n_components, int) or isinstance(n_components, bool):
        raise PCAError("n_components must be an integer")
    if n_components < 1 or n_components >= min(values.shape):
        raise PCAError(
            "n_components must be >= 1 and smaller than "
            f"min(train rows, features)={min(values.shape)}"
        )
    estimator = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state,
    )
    transformed = estimator.fit_transform(values).astype(np.float32, copy=False)
    state = {
        "mean": np.asarray(estimator.mean_, dtype=np.float32),
        "components": np.asarray(estimator.components_, dtype=np.float32),
        "explained_variance": np.asarray(estimator.explained_variance_, dtype=np.float32),
        "explained_variance_ratio": np.asarray(
            estimator.explained_variance_ratio_, dtype=np.float32
        ),
    }
    report = {
        "method": "sklearn.decomposition.PCA",
        "solver": "randomized",
        "random_state": random_state,
        "fit_split": "train",
        "input_features": int(values.shape[1]),
        "components": int(n_components),
        "explained_variance_ratio_sum": float(estimator.explained_variance_ratio_.sum()),
    }
    return state, transformed, report


def transform_pca(features: object, state: dict[str, np.ndarray]) -> np.ndarray:
    """Apply a previously fitted PCA state without refitting."""
    values = _features(features, "features")
    mean = np.asarray(state["mean"], dtype=np.float32)
    components = np.asarray(state["components"], dtype=np.float32)
    if mean.ndim != 1 or components.ndim != 2 or components.shape[1] != mean.size:
        raise PCAError("PCA state has inconsistent mean/components shapes")
    if values.shape[1] != mean.size:
        raise PCAError(f"features must have {mean.size} columns; got {values.shape[1]}")
    if not np.isfinite(mean).all() or not np.isfinite(components).all():
        raise PCAError("PCA state must contain only finite values")
    return np.ascontiguousarray((values - mean) @ components.T, dtype=np.float32)


def load_pca(path: Path) -> dict[str, np.ndarray]:
    """Load and validate a persisted PCA state."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            state = {key: archive[key] for key in archive.files}
    except (OSError, ValueError) as exc:
        raise PCAError(f"could not load PCA state {path}: {exc}") from exc
    required = {"mean", "components", "explained_variance", "explained_variance_ratio"}
    if set(state) != required:
        raise PCAError("PCA state is missing required arrays")
    mean = np.asarray(state["mean"])
    components = np.asarray(state["components"])
    if mean.ndim != 1 or components.ndim != 2 or components.shape[1] != mean.size:
        raise PCAError("PCA state has inconsistent shapes")
    if components.shape[0] < 1 or not all(np.isfinite(value).all() for value in state.values()):
        raise PCAError("PCA state must be non-empty and finite")
    return state


def _features(values: object, name: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PCAError(f"{name} must be a numeric matrix") from exc
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise PCAError(f"{name} must be a non-empty two-dimensional matrix")
    if not np.isfinite(array).all():
        raise PCAError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array)

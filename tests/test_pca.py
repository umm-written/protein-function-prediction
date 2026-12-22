from __future__ import annotations

import numpy as np
import pytest
from sklearn.decomposition import PCA

from pfpred.pca import PCAError, fit_pca, load_pca, transform_pca


def test_fit_pca_uses_train_rows_and_transforms_holdout_with_frozen_state(tmp_path):
    rng = np.random.default_rng(42)
    train = rng.normal(size=(40, 8)).astype(np.float32)
    validation = rng.normal(loc=3.0, size=(9, 8)).astype(np.float32)

    state, train_reduced, report = fit_pca(train, n_components=3, random_state=11)
    validation_reduced = transform_pca(validation, state)

    reference = PCA(n_components=3, svd_solver="randomized", random_state=11).fit(train)
    np.testing.assert_allclose(
        train_reduced, reference.transform(train), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        validation_reduced, reference.transform(validation), rtol=1e-5, atol=1e-5
    )
    assert train_reduced.shape == (40, 3)
    assert validation_reduced.shape == (9, 3)
    assert report["fit_split"] == "train"
    assert report["components"] == 3
    assert 0.0 < report["explained_variance_ratio_sum"] <= 1.0

    path = tmp_path / "pca.npz"
    np.savez_compressed(path, **state)
    loaded = load_pca(path)
    np.testing.assert_array_equal(transform_pca(validation, loaded), validation_reduced)


@pytest.mark.parametrize("components", [0, -1, 8, 100])
def test_fit_pca_rejects_invalid_component_count(components):
    with pytest.raises(PCAError):
        fit_pca(np.ones((10, 8), dtype=np.float32), n_components=components)


def test_pca_rejects_non_finite_features():
    values = np.ones((4, 3), dtype=np.float32)
    values[0, 0] = np.nan
    with pytest.raises(PCAError, match="finite"):
        fit_pca(values, n_components=2)


def test_transform_pca_rejects_wrong_input_dimension():
    state, _, _ = fit_pca(np.arange(40, dtype=np.float32).reshape(10, 4), n_components=2)
    with pytest.raises(PCAError, match="columns"):
        transform_pca(np.ones((3, 5), dtype=np.float32), state)

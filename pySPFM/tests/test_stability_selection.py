import numpy as np

from pySPFM import StabilitySelection
from pySPFM._solvers.hrf_generator import HRFMatrix
from pySPFM._solvers.stability_selection import (
    calculate_auc,
    get_subsampling_indices,
    stability_selection,
)


def test_get_subsampling_indices():
    n_scans = 10
    n_echos = 3

    # Test same mode
    mode = "same"
    single_echo = np.array([1, 3, 5, 6, 7, 8])
    np.random.seed(200)
    subsample_idx = get_subsampling_indices(n_scans, 1, mode)
    assert np.array_equal(subsample_idx, single_echo)

    # The same time points are selected in every echo
    np.random.seed(200)
    subsample_idx = get_subsampling_indices(n_scans, n_echos, mode)
    assert np.array_equal(
        subsample_idx, np.concatenate([single_echo, single_echo + 10, single_echo + 20])
    )

    # Test different mode
    mode = "different"
    subsample_result = np.array([1, 3, 5, 6, 7, 8, 10, 12, 14, 15, 17, 19, 21, 22, 23, 24, 28, 29])
    np.random.seed(200)
    subsample_idx = get_subsampling_indices(n_scans, n_echos, mode)
    assert np.allclose(
        subsample_idx,
        subsample_result,
    )


def test_calculate_auc():
    n_surrogates = 10
    n_lambdas = 10
    lambdas = np.random.rand(n_lambdas * n_surrogates)
    coefs = np.random.rand(n_lambdas, n_surrogates)

    # Test if auc is calculated correctly
    auc = np.round(calculate_auc(coefs, lambdas, n_surrogates))

    assert auc <= 1.0
    assert auc >= 0.0


def test_stability_selection(sim_data, sim_hrf):
    y = np.load(sim_data, allow_pickle=True)[:, 0]
    hrf_matrix = np.load(sim_hrf, allow_pickle=True)
    n_lambdas = 20
    n_surrogates = 20

    # Test if stability selection works
    auc = stability_selection(hrf_matrix, y, n_lambdas, n_surrogates)
    assert auc.shape[0] == hrf_matrix.shape[1]
    assert np.count_nonzero(auc) > 0
    assert np.count_nonzero(auc) / auc.shape[0] < 0.5


def test_stability_selection_uses_all_echoes():
    """The AUC depends on the later echoes, not only on the first one."""
    n_scans = 40
    te = [14.5, 38.5, 62.5]
    hrf = HRFMatrix(te=[t / 1000 for t in te], block=False)
    hrf_matrix = hrf.generate_hrf(tr=2.0, n_scans=n_scans).hrf_

    rng = np.random.default_rng(0)
    activity = np.zeros(n_scans)
    activity[[8, 24]] = 1
    data = hrf_matrix @ activity + rng.normal(scale=0.05, size=3 * n_scans)
    noisy = data.copy()
    noisy[n_scans:] = rng.normal(scale=5, size=2 * n_scans)

    def fit_auc(y):
        np.random.seed(0)  # the same subsamples are drawn for both datasets
        model = StabilitySelection(tr=2.0, te=te, n_surrogates=10).fit(y[:, np.newaxis])
        return model.selection_frequency_[:, 0]

    auc = fit_auc(data)
    assert auc.shape == (n_scans,)
    assert set(np.argsort(auc)[-2:]) == {8, 24}
    assert not np.allclose(auc, fit_auc(noisy))

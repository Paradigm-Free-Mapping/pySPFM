import numpy as np
import pytest

from pySPFM._solvers import lars
from pySPFM._solvers.hrf_generator import HRFMatrix


def test_solve_regularization_path(sim_data, sim_hrf, coef_path_results):
    sim_data = np.load(sim_data, allow_pickle=True)[:, 0]
    sim_data = sim_data[:, np.newaxis]

    sim_hrf = np.load(sim_hrf, allow_pickle=True)

    # BIC
    coef_path, lambda_, _, _ = lars.solve_regularization_path(
        sim_hrf, sim_data, n_lambdas=50, criterion="bic"
    )

    true_path = np.load(coef_path_results, allow_pickle=True)
    assert np.allclose(lambda_, 0.003012460125648784)
    assert np.allclose(coef_path, true_path[:, 0])

    # AIC
    coef_path, lambda_, _, _ = lars.solve_regularization_path(
        sim_hrf, sim_data, n_lambdas=50, criterion="aic"
    )

    assert np.allclose(lambda_, 0.0017909675614952592)
    assert np.allclose(coef_path, true_path[:, 1])


@pytest.mark.parametrize("criterion", ["bic", "aic"])
@pytest.mark.parametrize("te", [[0], [0.011, 0.028, 0.045, 0.062, 0.080]])
def test_criterion_counts_all_echoes(te, criterion):
    n_scans, n_voxels = 100, 10
    rng = np.random.default_rng(0)
    hrf = HRFMatrix(te=te).generate_hrf(tr=2, n_scans=n_scans).hrf_
    activity = np.zeros((n_scans, n_voxels))
    activity[[20, 60]] = 0.07
    data = hrf @ activity + rng.standard_normal((hrf.shape[0], n_voxels))

    n_obs = n_scans * len(te)
    penalty = np.log(n_obs) if criterion == "bic" else 2
    for y in data.T:
        _, lambda_, coef_path, lambdas = lars.solve_regularization_path(hrf, y, n_scans, criterion)
        residuals = np.sum((y[:, np.newaxis] - hrf @ coef_path) ** 2, axis=0)
        curve = n_obs * np.log(residuals) + penalty * np.count_nonzero(coef_path, axis=0)
        assert lambda_ == lambdas[np.argmin(curve)]

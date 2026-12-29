import numpy as np
import pytest

from pySPFM._solvers.hrf_generator import HRFMatrix
from pySPFM._solvers.select_lambda import select_lambda


def test_select_lambda(sim_data, sim_hrf):
    sim_data = np.load(sim_data, allow_pickle=True)[:, 0]
    sim_hrf = np.load(sim_hrf, allow_pickle=True)
    nt = sim_hrf.shape[1]

    # MAD
    lambda_, update_lambda, noise_estimate = select_lambda(sim_hrf, sim_data, criterion="mad")
    assert np.allclose(lambda_, 0.18229948039896)
    assert update_lambda is False
    assert np.allclose(noise_estimate, lambda_)

    # MAD update
    lambda_, update_lambda, noise_estimate = select_lambda(
        sim_hrf, sim_data, criterion="mad_update"
    )
    assert np.allclose(lambda_, 0.18229948039896)
    assert update_lambda
    assert np.allclose(noise_estimate, lambda_)

    # Universal threshold
    lambda_, _, _ = select_lambda(sim_hrf, sim_data, criterion="ut")
    assert np.allclose(lambda_, noise_estimate * np.sqrt(2 * np.log(nt)))

    # Lower universal threshold
    lambda_, _, _ = select_lambda(sim_hrf, sim_data, criterion="lut")
    assert np.allclose(
        lambda_, noise_estimate * np.sqrt(2 * np.log(nt) - np.log(1 + 4 * np.log(nt)))
    )

    # Factor
    lambda_, _, _ = select_lambda(sim_hrf, sim_data, criterion="factor", factor=10)
    assert np.allclose(lambda_, noise_estimate * 10)

    # Percentage of maximum lambda
    max_lambda = np.max(np.abs(np.dot(sim_hrf.T, sim_data)), axis=0)
    lambda_, _, _ = select_lambda(sim_hrf, sim_data, criterion="pcg", pcg=0.1)
    assert np.allclose(lambda_, max_lambda * 0.1)

    # Test that the code raises an error if pcg is None
    with pytest.raises(ValueError):
        select_lambda(sim_hrf, sim_data, criterion="pcg", pcg=None)

    # Eigenvalue
    lambda_, _, _ = select_lambda(sim_hrf, sim_data[:, np.newaxis], criterion="eigval")
    # The largest singular value of an (nt x 1) Gaussian matrix is close to sigma * sqrt(nt)
    assert np.isclose(lambda_, noise_estimate * np.sqrt(nt), rtol=0.25)


@pytest.mark.parametrize("nt", [200, 400])
def test_noise_estimate_recovers_known_sigma(nt):
    """The MAD noise estimate must recover the standard deviation of white noise."""
    sigma = 2.5
    y = np.random.default_rng(0).normal(scale=sigma, size=(nt, 2000))

    _, _, noise_estimate = select_lambda(np.eye(nt), y, criterion="mad")

    assert noise_estimate.shape == (2000,)
    assert np.isclose(np.median(noise_estimate), sigma, rtol=0.05)


def test_pcg_of_one_gives_no_estimates():
    """The maximum lambda is the smallest one for which every estimate is zero."""
    from pySPFM import SparseDeconvolution

    y = np.random.default_rng(0).normal(size=(60, 5))
    for pcg, expected in ((1.001, False), (0.95, True)):
        model = SparseDeconvolution(tr=2.0, criterion="pcg", pcg=pcg, debias=False).fit(y)
        assert np.all(np.any(model.coef_ != 0, axis=0) == expected)


def test_pcg_uses_all_echoes():
    """The maximum lambda of multi-echo data must be computed from all the echoes."""
    nt, n_echoes, n_voxels = 50, 3, 4
    rng = np.random.default_rng(0)
    hrf = rng.normal(size=(nt * n_echoes, nt))
    y = rng.normal(size=(nt * n_echoes, n_voxels))

    lambda_, update_lambda, noise_estimate = select_lambda(hrf, y, criterion="pcg", pcg=0.5)

    assert update_lambda is False
    assert np.allclose(lambda_, 0.5 * np.max(np.abs(hrf.T @ y), axis=0))
    # The noise is still estimated from the last echo only
    _, _, last_echo_noise = select_lambda(np.eye(nt), y[-nt:], criterion="mad")
    assert np.allclose(noise_estimate, last_echo_noise)


@pytest.mark.parametrize("criterion", ["mad", "ut", "lut", "factor"])
@pytest.mark.parametrize("block", [False, True])
def test_multi_echo_threshold_matches_noise_of_all_echoes(criterion, block):
    """Lambda must have the same ratio to the noise in H^T y as with single-echo data."""
    nt, n_voxels, te = 200, 500, [14.5, 38.5, 62.5]
    rng = np.random.default_rng(0)
    shared = rng.normal(size=(nt, n_voxels))
    # Part of the noise is common to all the echoes, as physiological noise is
    y = np.vstack([t / 20 * (shared + rng.normal(size=(nt, n_voxels))) for t in te])
    hrf_se = HRFMatrix(te=[0], block=block).generate_hrf(tr=2, n_scans=nt).hrf_
    hrf_me = HRFMatrix(te=te, block=block).generate_hrf(tr=2, n_scans=nt).hrf_

    ratios = []
    for hrf, data in ((hrf_se, y[:nt]), (hrf_me, y)):
        lambda_, _, _ = select_lambda(hrf, data, criterion=criterion, factor=2)
        ratios.append(np.median(lambda_) / np.std(hrf[:, 50] @ data))

    assert np.isclose(ratios[0], ratios[1], rtol=0.1)


def test_lambda_echo_uses_a_single_echo():
    """An explicit echo must be the only source of the noise estimate."""
    nt = 200
    y = np.random.default_rng(0).normal(size=(nt * 2, 3)) * np.repeat([1, 4], nt)[:, np.newaxis]
    hrf = np.vstack([np.eye(nt), 2 * np.eye(nt)])

    lambda_, _, _ = select_lambda(hrf, y, criterion="mad", lambda_echo=1)

    assert np.allclose(lambda_, select_lambda(np.eye(nt), y[:nt], criterion="mad")[0])


def test_mad_update_keeps_the_noise_of_one_echo():
    """'mad_update' compares its noise estimate with the residuals of the last echo."""
    nt = 200
    y = np.random.default_rng(0).normal(size=(nt * 2, 3))
    hrf = np.vstack([np.eye(nt), 2 * np.eye(nt)])

    lambda_, update_lambda, noise_estimate = select_lambda(hrf, y, criterion="mad_update")

    assert update_lambda is True
    last_echo = select_lambda(np.eye(nt), y[nt:], criterion="mad")[0]
    assert np.allclose(noise_estimate, last_echo)
    assert np.allclose(lambda_, last_echo)

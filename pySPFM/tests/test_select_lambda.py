import numpy as np
import pytest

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
    max_lambda = np.mean(abs(np.dot(sim_hrf.T, sim_data)), axis=0)
    print(max_lambda)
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


def test_pcg_uses_all_echoes():
    """The maximum lambda of multi-echo data must be computed from all the echoes."""
    nt, n_echoes, n_voxels = 50, 3, 4
    rng = np.random.default_rng(0)
    hrf = rng.normal(size=(nt * n_echoes, nt))
    y = rng.normal(size=(nt * n_echoes, n_voxels))

    lambda_, update_lambda, noise_estimate = select_lambda(hrf, y, criterion="pcg", pcg=0.5)

    assert update_lambda is False
    assert np.allclose(lambda_, 0.5 * np.mean(np.abs(hrf.T @ y), axis=0))
    # The noise is still estimated from the last echo only
    _, _, last_echo_noise = select_lambda(np.eye(nt), y[-nt:], criterion="mad")
    assert np.allclose(noise_estimate, last_echo_noise)

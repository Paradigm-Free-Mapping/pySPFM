import os

import numpy as np
import pytest
from scipy.stats import gamma

from pySPFM import SparseDeconvolution
from pySPFM._solvers import hrf_generator


def _canonical_hrf(time, model):
    """Difference of two gamma functions with the parameters of SPM or Glover (1999)."""
    if model == "spm":
        peak, undershoot, dispersion, ratio = 6, 16, 1, 0.167
    else:
        peak, undershoot, dispersion, ratio = 6, 12, 0.9, 0.48
    return gamma.pdf(time, peak / dispersion, scale=dispersion) - ratio * gamma.pdf(
        time, undershoot / dispersion, scale=dispersion
    )


@pytest.mark.parametrize("model", ["spm", "glover"])
@pytest.mark.parametrize("tr", [0.5, 1, 2, 2.5])
def test_hrf_is_not_delayed(model, tr):
    """The HRF follows the canonical shape, with no delay that depends on the TR."""
    n_scans = 100
    hrf = hrf_generator.HRFMatrix(te=[0], model=model, block=False)
    hrf = hrf.generate_hrf(tr=tr, n_scans=n_scans).hrf_

    expected = _canonical_hrf(np.arange(n_scans) * tr, model)
    expected /= np.max(np.abs(expected))
    # nilearn delays the HRF by one sample of the fine grid, which is tr / 50
    np.testing.assert_allclose(hrf[:, 0], expected, atol=0.04)

    # Each column is the HRF of an event in that scan
    np.testing.assert_allclose(hrf[10:, 10], hrf[:-10, 0])
    assert not hrf[:10, 10].any()


def test_block_and_multi_echo_matrices():
    """The block model integrates the HRF, and each echo scales it by its echo time."""
    n_scans = 168
    spike = hrf_generator.HRFMatrix(te=[0], block=False).generate_hrf(1, n_scans).hrf_
    block = hrf_generator.HRFMatrix(te=[0], block=True).generate_hrf(1, n_scans).hrf_
    integrated = spike @ np.tril(np.ones((n_scans, n_scans)))
    np.testing.assert_allclose(block, integrated / np.abs(integrated).max(), atol=1e-12)

    te = np.array([18.4, 32.0, 48.4])
    multi_echo = hrf_generator.HRFMatrix(te=te, block=False).generate_hrf(1, n_scans).hrf_
    echoes = multi_echo.reshape(len(te), n_scans, n_scans)
    for echo, echo_time in zip(echoes, te, strict=True):
        np.testing.assert_allclose(echo, echoes[0] * echo_time / te[0], atol=1e-12)
    np.testing.assert_allclose(
        np.abs(echoes[0]) / np.abs(echoes[0]).max(), np.abs(spike), atol=1e-12
    )


@pytest.mark.parametrize("model", ["spm", "glover"])
@pytest.mark.parametrize("tr", [1, 2, 2.5])
def test_events_are_recovered_at_the_right_scan(model, tr):
    """Deconvolution finds events simulated without the HRF matrix."""
    n_scans = 150
    events = np.array([10, 40, 75, 110])
    time = np.arange(n_scans) * tr
    bold = sum(_canonical_hrf(time - event * tr, model) for event in events)
    bold /= bold.max()
    bold += np.random.default_rng(0).normal(scale=0.02, size=n_scans)

    estimator = SparseDeconvolution(tr=tr, hrf_model=model, criterion="bic", device="cpu")
    activity = estimator.fit(bold[:, np.newaxis]).coef_[:, 0]

    np.testing.assert_array_equal(np.flatnonzero(activity > 0.5), events)


def test_no_te():
    hrf_object = hrf_generator.HRFMatrix(block=False)
    hrf = hrf_object.generate_hrf(tr=1, n_scans=168).hrf_
    assert hrf.shape == (168, 168)


def test_custom_hrf_from_file(testpath):
    """Test loading custom HRF from a .txt file."""
    # Create a simple custom HRF file with n_scans length
    n_scans = 20
    custom_hrf_path = os.path.join(testpath, "custom_hrf.txt")
    custom_hrf = np.zeros(n_scans)
    custom_hrf[:7] = [0.0, 0.2, 0.5, 1.0, 0.8, 0.4, 0.1]  # HRF-like shape
    np.savetxt(custom_hrf_path, custom_hrf)

    hrf_object = hrf_generator.HRFMatrix(te=[0], block=False, model=custom_hrf_path)
    hrf = hrf_object.generate_hrf(tr=1, n_scans=n_scans).hrf_

    # Shape should be (n_scans, n_scans)
    assert hrf.shape == (n_scans, n_scans)


def test_custom_hrf_from_1d_file(testpath):
    """Test loading custom HRF from a .1D file."""
    n_scans = 20
    custom_hrf_path = os.path.join(testpath, "custom_hrf.1D")
    custom_hrf = np.zeros(n_scans)
    custom_hrf[:7] = [0.0, 0.2, 0.5, 1.0, 0.8, 0.4, 0.1]
    np.savetxt(custom_hrf_path, custom_hrf)

    hrf_object = hrf_generator.HRFMatrix(te=[0], block=False, model=custom_hrf_path)
    hrf = hrf_object.generate_hrf(tr=1, n_scans=n_scans).hrf_

    assert hrf.shape == (n_scans, n_scans)


def test_custom_hrf_too_long(testpath):
    """Test that custom HRF longer than n_scans raises ValueError."""
    custom_hrf_path = os.path.join(testpath, "long_hrf.txt")
    # Create HRF longer than n_scans
    custom_hrf = np.ones(50)
    np.savetxt(custom_hrf_path, custom_hrf)

    hrf_object = hrf_generator.HRFMatrix(te=[0], block=False, model=custom_hrf_path)

    with pytest.raises(ValueError, match="HRF is longer than the number of scans"):
        hrf_object.generate_hrf(tr=1, n_scans=20)


def test_invalid_hrf_model():
    """Test that invalid HRF model raises ValueError."""
    hrf_object = hrf_generator.HRFMatrix(te=[0], block=False, model="invalid_model")

    with pytest.raises(ValueError, match="Model must be either"):
        hrf_object.generate_hrf(tr=1, n_scans=20)


def test_multi_echo_block():
    """Test multi-echo with block model."""
    te = np.array([18.4, 32.0, 48.4])
    hrf_object = hrf_generator.HRFMatrix(te=te, block=True, model="spm")
    hrf = hrf_object.generate_hrf(tr=1, n_scans=50).hrf_

    # Multi-echo block should have shape (n_te * n_scans, n_scans)
    assert hrf.shape == (3 * 50, 50)


def test_te_in_seconds():
    """Test that TE values < 1 are assumed to be in seconds."""
    te = [0.018, 0.032, 0.048]  # TE in seconds
    hrf_object = hrf_generator.HRFMatrix(te=te, block=False, model="spm")

    # Should not be converted since they are < 1
    assert hrf_object.te == te

    hrf = hrf_object.generate_hrf(tr=1, n_scans=50).hrf_
    assert hrf.shape == (3 * 50, 50)

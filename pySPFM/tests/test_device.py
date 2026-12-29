"""Tests for GPU support. The batched solvers also run on the CPU, so CI needs no GPU."""

import jax
import numpy as np
import pytest

from pySPFM import SparseDeconvolution, decomposition
from pySPFM._solvers import batched_lars
from pySPFM._solvers.debiasing import debiasing_spike
from pySPFM._solvers.device import batch_size, on_cpu, resolve_device
from pySPFM._solvers.hrf_generator import HRFMatrix
from pySPFM._solvers.lars import criterion_weights, solve_regularization_path

CPU = jax.devices("cpu")[0]
HAS_GPU = jax.default_backend() != "cpu"


def _simulate(te, block=False, n_scans=120, n_voxels=25, seed=0):
    rng = np.random.default_rng(seed)
    hrf_obj = HRFMatrix(te=te, block=block)
    hrf = hrf_obj.generate_hrf(tr=2, n_scans=n_scans).hrf_
    activity = np.zeros((n_scans, n_voxels))
    for voxel in range(n_voxels):
        onsets = rng.choice(n_scans - 10, 4, replace=False)
        activity[onsets, voxel] = rng.choice([-1, 1], 4) * rng.uniform(0.5, 2, 4)
    return hrf, hrf @ activity + 0.3 * rng.standard_normal((hrf.shape[0], n_voxels))


def _solve_one_by_one(hrf, y, criterion):
    fits = [solve_regularization_path(hrf, v, hrf.shape[1], criterion) for v in y.T]
    return np.stack([fit[0] for fit in fits], axis=1), np.array([fit[1] for fit in fits])


@pytest.mark.parametrize("te", [[0], [0.012, 0.028, 0.044]])
@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("criterion", ["bic", "aic"])
def test_batched_lars_matches_lars(te, block, criterion):
    hrf, y = _simulate(te, block)
    coefs, lambdas = batched_lars.solve_lars_batched(hrf, y, criterion, CPU)
    expected_coefs, expected_lambdas = _solve_one_by_one(hrf, y, criterion)
    np.testing.assert_allclose(lambdas, expected_lambdas, rtol=1e-6)
    np.testing.assert_allclose(coefs, expected_coefs, atol=1e-6 * np.abs(expected_coefs).max())


def test_batched_lars_splits_voxels(monkeypatch):
    hrf, y = _simulate([0], n_voxels=7)
    expected = batched_lars.solve_lars_batched(hrf, y, "bic", CPU)
    monkeypatch.setattr(batched_lars, "batch_size", lambda *args, **kwargs: 3)
    split = batched_lars.solve_lars_batched(hrf, y, "bic", CPU)
    for a, b in zip(split, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-10)


def test_batched_lars_zero_voxel():
    hrf, y = _simulate([0], n_voxels=3)
    y[:, 1] = 0
    coefs, lambdas = batched_lars.solve_lars_batched(hrf, y, "bic", CPU)
    assert not coefs[:, 1].any()
    assert lambdas[1] == 0
    assert np.isfinite(coefs).all()


def test_batched_lars_falls_back(monkeypatch):
    hrf, y = _simulate([0], n_voxels=4)
    path_batch = batched_lars._path_batch

    def broken(*args):
        beta, lam, valid = path_batch(*args)
        return beta * np.nan, lam, valid & False

    monkeypatch.setattr(batched_lars, "_path_batch", broken)
    coefs, _ = batched_lars.solve_lars_batched(hrf, y, "bic", CPU)
    np.testing.assert_allclose(coefs, _solve_one_by_one(hrf, y, "bic")[0])


@pytest.mark.parametrize("share", [0.05, 0.4, 1.0])
def test_batched_debiasing_matches_debiasing(share):
    hrf, y = _simulate([0.012, 0.028, 0.044])
    rng = np.random.default_rng(1)
    estimates = (rng.random((hrf.shape[1], y.shape[1])) < share).astype(float)
    estimates[:, 3] = 0
    beta = batched_lars.debiasing_spike_batched(hrf, y, estimates, CPU)
    expected, _ = debiasing_spike(hrf, y, estimates)
    np.testing.assert_allclose(beta, expected, atol=1e-5 * np.abs(expected).max())
    assert not beta[estimates == 0].any()


@pytest.mark.parametrize("criterion", ["bic", "mad"])
@pytest.mark.parametrize("split", [False, True])
def test_estimator_gpu_route_matches_cpu(monkeypatch, criterion, split):
    _, y = _simulate([0], n_voxels=8)
    expected = SparseDeconvolution(tr=2.0, criterion=criterion, device="cpu").fit(y)
    monkeypatch.setattr(decomposition, "is_gpu", lambda device: True)
    if split:
        monkeypatch.setattr(decomposition, "batch_size", lambda *args, **kwargs: 3)
    model = SparseDeconvolution(tr=2.0, criterion=criterion, device="cpu").fit(y)
    np.testing.assert_allclose(model.lambda_, expected.lambda_, rtol=1e-5)
    np.testing.assert_allclose(
        model.hrf_matrix_ @ model.coef_, expected.hrf_matrix_ @ expected.coef_, atol=1e-3
    )


def test_resolve_device():
    assert resolve_device("cpu") == CPU
    assert resolve_device("auto") == jax.devices()[0]
    with jax.default_device(CPU):
        assert resolve_device("auto") == CPU
    with pytest.raises(ValueError, match="device must be one of"):
        resolve_device("tpu")


@pytest.mark.skipif(HAS_GPU, reason="Needs a machine without a GPU")
def test_gpu_not_available():
    with pytest.raises(RuntimeError, match="cuda12"):
        resolve_device("gpu")
    with pytest.raises(RuntimeError, match="cuda12"):
        SparseDeconvolution(tr=2.0, device="gpu").fit(np.random.randn(50, 2))


@pytest.mark.skipif(not HAS_GPU, reason="Needs a GPU")
@pytest.mark.parametrize("criterion", ["bic", "aic", "mad"])
def test_gpu_matches_cpu(criterion):
    _, y = _simulate([0])
    # FISTA runs in single precision, so a coefficient next to the threshold can be zero on
    # one device only, which debiasing would amplify
    kwargs = {"tr": 2.0, "criterion": criterion, "debias": criterion != "mad"}
    cpu = SparseDeconvolution(device="cpu", **kwargs).fit(y)
    gpu = SparseDeconvolution(device="gpu", **kwargs).fit(y)
    fitted = cpu.hrf_matrix_ @ cpu.coef_
    np.testing.assert_allclose(gpu.hrf_matrix_ @ gpu.coef_, fitted, atol=5e-3)


def test_on_cpu():
    assert on_cpu(lambda: jax.numpy.ones(1).devices())() == {CPU}


def test_batch_size():
    assert batch_size(CPU, 10, 1000, max_bytes=100) == 10
    assert batch_size(CPU, 1000, 5, max_bytes=100) == 1
    assert batch_size(CPU, 1, 5) == 5


def test_criterion_weights():
    assert criterion_weights(100, "bic") == (100, np.log(100))
    assert criterion_weights(100, "aic") == (100, 2)
    with pytest.raises(ValueError, match="criterion must be"):
        criterion_weights(100, "mad")

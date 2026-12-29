import jax.numpy as jnp
import numpy as np
import pytest
from pyproximal.proximal import L21_plus_L1

from pySPFM._solvers.fista import _VoxelwiseL21PlusL1, fista, proximal_operator_lasso
from pySPFM._solvers.hrf_generator import HRFMatrix
from pySPFM._solvers.select_lambda import select_lambda

# Lambda used to generate the reference estimates stored on OSF. It is passed explicitly so
# that these tests check the solver independently of the lambda selection criteria.
REFERENCE_LAMBDA = 0.60157822


def test_fista(sim_data, sim_hrf, fista_results):
    y = np.load(sim_data, allow_pickle=True)
    hrf_matrix = np.load(sim_hrf, allow_pickle=True)

    # Run FISTA without pylops
    reference_lambda = np.full(y.shape[1], REFERENCE_LAMBDA)
    estimates, lambda_ = fista(
        hrf_matrix, y, lambda_=reference_lambda, group=0.2, use_pylops=False, max_iter=50
    )

    # Compare estimates
    assert np.allclose(lambda_, reference_lambda)
    assert np.allclose(estimates, np.load(fista_results, allow_pickle=True), atol=1e-6)


def test_fista_positives(sim_data, sim_hrf, fista_positives):
    y = np.load(sim_data, allow_pickle=True)
    hrf_matrix = np.load(sim_hrf, allow_pickle=True)

    # Run FISTA without pylops
    reference_lambda = np.full(y.shape[1], REFERENCE_LAMBDA)
    estimates, lambda_ = fista(
        hrf_matrix,
        y,
        lambda_=reference_lambda,
        group=0.2,
        use_pylops=False,
        max_iter=50,
        positive_only=True,
    )

    # Compare estimates. The positive_only clamp is sensitive to small numerical
    # differences across jax/jaxlib versions (CI installs the latest, unpinned),
    # so use a looser tolerance here than the other reference comparisons.
    assert np.allclose(lambda_, reference_lambda)
    assert np.allclose(
        estimates, np.maximum(np.load(fista_positives, allow_pickle=True), 0), atol=1e-4
    )


def test_fista_pylops(sim_data, sim_hrf, pylops_results):
    y = np.load(sim_data, allow_pickle=True)
    hrf_matrix = np.load(sim_hrf, allow_pickle=True)

    # Run FISTA with pylops
    reference_lambda = np.full(y.shape[1], REFERENCE_LAMBDA)
    estimates, lambda_ = fista(
        hrf_matrix, y, lambda_=reference_lambda, group=0.2, use_pylops=True, max_iter=50
    )

    # Compare estimates
    assert np.allclose(lambda_, reference_lambda)
    assert np.allclose(estimates, np.load(pylops_results, allow_pickle=True), atol=1e-6)


def test_fista_weights_neutral(sim_data, sim_hrf):
    """Unit weights (w=1) reproduce the unweighted multivariate result."""
    y = np.load(sim_data, allow_pickle=True)
    hrf_matrix = np.load(sim_hrf, allow_pickle=True)
    n_voxels = y.shape[1]

    est_none, lambda_none = fista(hrf_matrix, y, group=0.2, use_pylops=False, max_iter=50)
    est_ones, lambda_ones = fista(
        hrf_matrix, y, group=0.2, use_pylops=False, max_iter=50, weights=np.ones(n_voxels)
    )

    assert np.allclose(lambda_none, lambda_ones)
    assert np.allclose(est_none, est_ones, atol=1e-6)


def test_fista_weights_direction(sim_data, sim_hrf):
    """Higher weights penalize less (retain more activity); lower weights penalize more."""
    y = np.load(sim_data, allow_pickle=True)
    hrf_matrix = np.load(sim_hrf, allow_pickle=True)
    n_voxels = y.shape[1]

    est_neutral, _ = fista(hrf_matrix, y, group=0.2, use_pylops=False, max_iter=50)
    est_less_penalty, _ = fista(
        hrf_matrix, y, group=0.2, use_pylops=False, max_iter=50, weights=np.full(n_voxels, 2.0)
    )
    est_more_penalty, _ = fista(
        hrf_matrix, y, group=0.2, use_pylops=False, max_iter=50, weights=np.full(n_voxels, 0.5)
    )

    # Total L1 energy of the estimates is monotonic in the penalty strength.
    assert np.sum(np.abs(est_less_penalty)) > np.sum(np.abs(est_neutral))
    assert np.sum(np.abs(est_neutral)) > np.sum(np.abs(est_more_penalty))


def test_fista_weights_validation(sim_data, sim_hrf):
    """Invalid weights raise informative errors."""
    y = np.load(sim_data, allow_pickle=True)
    hrf_matrix = np.load(sim_hrf, allow_pickle=True)
    n_voxels = y.shape[1]

    # Wrong shape
    with pytest.raises(ValueError, match="weights must have shape"):
        fista(hrf_matrix, y, group=0.2, max_iter=5, weights=np.ones(n_voxels + 1))

    # Non-positive values
    bad = np.ones(n_voxels)
    bad[0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        fista(hrf_matrix, y, group=0.2, max_iter=5, weights=bad)

    # Non-finite values (NaN / Inf)
    for bad_val in (np.nan, np.inf):
        bad_nf = np.ones(n_voxels)
        bad_nf[0] = bad_val
        with pytest.raises(ValueError, match="finite and strictly positive"):
            fista(hrf_matrix, y, group=0.2, max_iter=5, weights=bad_nf)

    # Weights require multivariate mode (group > 0)
    with pytest.raises(ValueError, match="multivariate mode"):
        fista(hrf_matrix, y, group=0.0, max_iter=5, weights=np.ones(n_voxels))

    # Weights are not supported with the pylops backend
    with pytest.raises(ValueError, match="pylops"):
        fista(hrf_matrix, y, group=0.2, max_iter=5, use_pylops=True, weights=np.ones(n_voxels))


def test_fista_univariate_batched_equals_per_voxel(sim_data, sim_hrf):
    """Univariate (group=0) FISTA over all voxels at once == solving each voxel alone.

    SparseDeconvolution relies on this equivalence to batch the univariate path
    into a single solve instead of one call per voxel (~50x faster on whole-brain
    data). The lasso proximal operator is element-wise, so batching changes only
    the convergence gating, not the per-voxel result (up to float32 rounding).
    """
    y = np.load(sim_data, allow_pickle=True)
    hrf_matrix = np.load(sim_hrf, allow_pickle=True)

    batched, lambdas = fista(hrf_matrix, y, group=0.0, criterion="ut", max_iter=100)
    batched = np.asarray(batched)

    # The batched solve covers all voxels; only loop over a small deterministic
    # subset for the per-voxel comparison so the test stays fast in CI.
    n_check = min(5, y.shape[1])
    per_voxel = np.zeros((batched.shape[0], n_check))
    for v in range(n_check):
        coef_v, _ = fista(hrf_matrix, y[:, v], group=0.0, criterion="ut", max_iter=100)
        per_voxel[:, v] = np.squeeze(np.asarray(coef_v))
    batched_subset = batched[:, :n_check]

    # One lambda per voxel, identical sparse support, near-identical amplitudes.
    assert np.asarray(lambdas).reshape(-1).shape == (y.shape[1],)
    support_match = (np.abs(batched_subset) > 1e-6) == (np.abs(per_voxel) > 1e-6)
    assert support_match.mean() > 0.99
    assert np.allclose(batched_subset, per_voxel, atol=1e-3)


@pytest.mark.parametrize("group", [0, 0.2])
@pytest.mark.parametrize("per_voxel", [False, True])
def test_fista_pylops_lambda_per_voxel(group, per_voxel):
    """The pylops backend must handle one lambda per voxel and fewer voxels than iterations."""
    n_scans, n_voxels = 60, 4
    rng = np.random.default_rng(0)
    hrf = np.tril(np.ones((n_scans, n_scans))) * 0.1
    y = rng.normal(size=(n_scans, n_voxels))
    lambda_ = np.array([0.2, 0.4, 0.6, 0.8]) if per_voxel else 0.6

    kwargs = {"lambda_": lambda_, "group": group, "max_iter": 50, "min_iter": 50}
    if group == 0:
        expected, _ = fista(hrf, y, **kwargs)
    else:
        # The pylops backend groups over time, so each voxel is an independent problem
        lambdas = np.broadcast_to(lambda_, n_voxels)
        expected = np.hstack(
            [
                fista(
                    hrf, y[:, [v]], lambda_=lambdas[v], group=group, max_iter=50, use_pylops=True
                )[0]
                for v in range(n_voxels)
            ]
        )
    estimates, _ = fista(hrf, y, use_pylops=True, **kwargs)

    assert estimates.shape == (n_scans, n_voxels)
    assert np.any(estimates)
    assert np.allclose(estimates, expected, atol=1e-4)


def test_voxelwise_mixed_norm():
    """The norm must weight each voxel by its own regularization parameter."""
    x = np.random.default_rng(0).normal(size=(10, 3))
    sigma = np.array([0.5, 1.0, 2.0])

    per_voxel = [_VoxelwiseL21PlusL1(sigma=s, rho=0.8)(x[:, [v]]) for v, s in enumerate(sigma)]
    assert np.isclose(_VoxelwiseL21PlusL1(sigma=sigma, rho=0.8)(x), sum(per_voxel))
    assert np.isclose(_VoxelwiseL21PlusL1(sigma=1.5, rho=0.8)(x), L21_plus_L1(1.5, 0.8)(x))


@pytest.mark.parametrize("group", [0, 0.2])
def test_fista_mad_update_multiple_voxels(group):
    """The mad_update criterion must update the lambda of each voxel independently."""
    n_scans, n_voxels = 60, 4
    rng = np.random.default_rng(0)
    hrf = np.tril(np.ones((n_scans, n_scans))) * 0.1
    y = rng.normal(size=(n_scans, n_voxels)) * np.array([0.5, 1.0, 2.0, 4.0])
    y[20:40] += 3

    # Fix the number of iterations so that all voxels do the same number of updates
    kwargs = {"criterion": "mad_update", "group": group, "max_iter": 50, "min_iter": 50}
    estimates, lambda_ = fista(hrf, y, **kwargs)
    _, initial_lambda = fista(hrf, y, **{**kwargs, "criterion": "mad"})

    assert estimates.shape == (n_scans, n_voxels)
    assert lambda_.shape == (n_voxels,)
    assert np.all(np.isfinite(lambda_))
    assert not np.any(np.isclose(lambda_, initial_lambda))

    # Voxels are only independent of each other without spatial grouping
    if group == 0:
        for v in range(n_voxels):
            estimates_v, lambda_v = fista(hrf, y[:, v], **kwargs)
            assert np.allclose(lambda_[v], lambda_v, rtol=1e-3)
            assert np.allclose(estimates[:, [v]], estimates_v, atol=1e-3)


def test_fista_mad_update_empty_voxel():
    """A voxel without signal must not affect the others or produce invalid values."""
    n_scans = 60
    hrf = np.tril(np.ones((n_scans, n_scans))) * 0.1
    y = np.random.default_rng(0).normal(size=(n_scans, 2))
    y[:, 1] = 0

    estimates, lambda_ = fista(hrf, y, criterion="mad_update", group=0, max_iter=20)

    assert np.all(np.isfinite(lambda_))
    assert np.all(np.isfinite(estimates))
    assert lambda_[0] > 0
    assert not np.any(estimates[:, 1])


@pytest.mark.parametrize("te", [[0], [0.015, 0.03, 0.045]])
def test_fista_mad_update_reaches_noise_level(te):
    """The mad_update criterion must settle where the residuals match the noise estimate."""
    n_scans, n_voxels = 120, 20
    hrf = HRFMatrix(te=te, block=False).generate_hrf(tr=2.0, n_scans=n_scans).hrf_
    activity = np.zeros((n_scans, n_voxels))
    activity[[20, 21, 60, 61, 90]] = 2
    rng = np.random.default_rng(0)
    y = hrf @ activity + rng.normal(scale=0.3, size=(hrf.shape[0], n_voxels))

    _, _, noise = select_lambda(hrf, y, criterion="mad_update")
    estimates, lambda_ = fista(hrf, y, criterion="mad_update", group=0, max_iter=1000)

    # The noise is estimated on the last echo
    residuals = (y - hrf @ np.asarray(estimates))[-n_scans:]
    assert np.allclose(np.sqrt(np.mean(residuals**2, axis=0)), noise, rtol=0.02)
    assert np.all(lambda_ > 1e-3 * noise)
    assert np.all(lambda_ <= np.max(np.abs(hrf.T @ y), axis=0) * (1 + 1e-5))


def test_fista_mad_update_unreachable_noise_level():
    """Lambda must stay finite when even null estimates leave less than the noise level."""
    n_scans = 100
    hrf = HRFMatrix(te=[0], block=False).generate_hrf(tr=2.0, n_scans=n_scans).hrf_
    # Differentiated noise is mostly high frequency, so the noise estimate exceeds its amplitude
    y = np.diff(np.random.default_rng(0).normal(size=(n_scans + 4, 5)), n=4, axis=0)
    _, _, noise = select_lambda(hrf, y, criterion="mad_update")
    assert np.all(noise > np.sqrt(np.mean(y**2, axis=0)))

    estimates, lambda_ = fista(hrf, y, criterion="mad_update", group=0, max_iter=1000)

    assert np.all(lambda_ <= np.max(np.abs(hrf.T @ y), axis=0) * (1 + 1e-5))
    assert not np.any(estimates)


def test_proximal_operator_lasso_zero_threshold():
    """A threshold of zero must return the data unchanged, zeros included."""
    y = jnp.array([[-2.0, 0.0, 0.5]])

    assert np.allclose(proximal_operator_lasso(y, 0.0), y)
    assert np.allclose(proximal_operator_lasso(y, 1.0), [[-1.0, 0.0, 0.0]])

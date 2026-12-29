"""LASSO path and debiasing for many voxels at once, for use on a GPU.

The path is followed exactly, from knot to knot, as in ``sklearn.linear_model.lars_path``
with ``method="lasso"``, so the solutions are those of the voxel-by-voxel solver and not
an approximation on a grid of lambdas.
"""

import logging
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import enable_x64

from pySPFM._solvers.debiasing import do_debias_spike
from pySPFM._solvers.device import batch_size
from pySPFM._solvers.lars import criterion_weights, solve_regularization_path

LGR = logging.getLogger("GENERAL")

# Squared version of the 1e-7 tolerance with which scikit-learn skips a regressor that is
# (nearly) a linear combination of the active ones
_MIN_SCHUR = 1e-14


class _Path(NamedTuple):
    """State of the LASSO path of one voxel."""

    beta: jax.Array  # coefficients
    corr: jax.Array  # correlation of each regressor with the residual
    lam: jax.Array  # current lambda
    active: jax.Array  # regressors in the model
    skipped: jax.Array  # regressors that are never considered again
    sign: jax.Array  # signs of the active coefficients
    inverse: jax.Array  # inverse of the Gram matrix of the active regressors
    next_in: jax.Array  # regressor that enters at this knot, -1 if none
    just_out: jax.Array  # regressor that left at this knot, -1 if none
    n_knots: jax.Array
    n_iter: jax.Array
    done: jax.Array
    best_curve: jax.Array
    best_beta: jax.Array
    best_lam: jax.Array


def _path_voxel(gram, xy, yy, n_obs, penalty, max_knots):
    """Follow the LASSO path of a voxel and keep the solution that minimizes the criterion."""
    n = gram.shape[0]
    idx = jnp.arange(n)
    lam = jnp.max(jnp.abs(xy))
    zeros = jnp.zeros(n)
    state = _Path(
        beta=zeros,
        corr=xy,
        lam=lam,
        active=jnp.zeros(n, bool),
        skipped=jnp.zeros(n, bool),
        sign=zeros,
        inverse=jnp.zeros((n, n)),
        next_in=jnp.argmax(jnp.abs(xy)),
        just_out=jnp.asarray(-1),
        n_knots=jnp.asarray(0),
        n_iter=jnp.asarray(0),
        done=~(lam > 0),
        best_curve=n_obs * jnp.log(yy),
        best_beta=zeros,
        best_lam=lam,
    )

    def step(st):
        # Add the regressor that enters at this knot, or remove the one that left at it, with
        # a single update of the inverse, which is the most expensive operation
        new, old = st.next_in, st.just_out
        adding = new >= 0
        column = jnp.where(st.active, gram[:, new], 0.0)
        u = st.inverse @ column
        schur = gram[new, new] - column @ u
        accept = adding & (schur > _MIN_SCHUR)
        skip = adding & ~accept
        w = jnp.where(adding, u - (idx == new), st.inverse[:, old])
        scale = jnp.where(accept, 1.0 / schur, 0.0)
        scale = jnp.where(old >= 0, -1.0 / st.inverse[old, old], scale)
        active = st.active | (accept & (idx == new))
        keep = active[:, None] & active[None, :]
        inverse = jnp.where(keep, st.inverse + scale * jnp.outer(w, w), 0.0)
        skipped = st.skipped | (skip & (idx == new))
        sign = jnp.where(accept & (idx == new), jnp.sign(st.corr), st.sign)

        # Direction in which the active coefficients move, refined once
        direction = inverse @ sign
        error = jnp.where(active, sign - gram @ direction, 0.0)
        direction = direction + inverse @ error
        change = gram @ direction

        # Distance to the next knot: a regressor enters, or a coefficient reaches zero
        eps = jnp.finfo(xy.dtype).tiny
        candidates = ~active & ~skipped & (idx != st.just_out)
        up = (st.lam - st.corr) / (1 - change)
        down = (st.lam + st.corr) / (1 + change)
        up = jnp.where(candidates & (up > eps), up, jnp.inf)
        down = jnp.where(candidates & (down > eps), down, jnp.inf)
        enter = jnp.minimum(up, down)
        cross = -st.beta / direction
        cross = jnp.where(active & (cross > eps), cross, jnp.inf)
        gamma_in, gamma_out = jnp.min(enter), jnp.min(cross)
        gamma = jnp.minimum(st.lam, jnp.minimum(gamma_in, gamma_out))
        leaves = (gamma_out < gamma_in) & (gamma_out < st.lam)
        out = jnp.where(leaves, jnp.argmin(cross), -1)

        beta = jnp.where(active, st.beta + gamma * direction, 0.0)
        beta = jnp.where(idx == out, 0.0, beta)
        corr = st.corr - gamma * change
        lam = st.lam - gamma
        next_in = jnp.where(leaves, -1, jnp.argmin(enter))

        stay = active & (idx != out)

        # Criterion at the new knot
        rss = yy - beta @ (xy + corr)
        curve = n_obs * jnp.log(rss) + penalty * jnp.count_nonzero(beta)
        better = curve < st.best_curve
        failed = ~jnp.isfinite(gamma) | ~jnp.all(jnp.isfinite(beta))
        n_knots = st.n_knots + 1
        moved = _Path(
            beta=beta,
            corr=corr,
            lam=lam,
            active=stay,
            skipped=skipped,
            sign=jnp.where(stay, sign, 0.0),
            inverse=inverse,
            next_in=next_in,
            just_out=out,
            n_knots=n_knots,
            n_iter=st.n_iter + 1,
            done=(lam <= 1e-9 * jnp.max(jnp.abs(xy))) | (n_knots >= max_knots),
            best_curve=jnp.where(better, curve, st.best_curve),
            best_beta=jnp.where(better, beta, st.best_beta),
            best_lam=jnp.where(better, lam, st.best_lam),
        )

        # A regressor was skipped: stay at this knot and try the next one
        remaining = jnp.where(st.active | skipped, -jnp.inf, jnp.abs(st.corr))
        stayed = st._replace(
            skipped=skipped,
            inverse=inverse,
            next_in=jnp.argmax(remaining),
            n_iter=st.n_iter + 1,
            done=~jnp.any(jnp.isfinite(remaining)),
        )
        stopped = st._replace(done=jnp.asarray(True), inverse=inverse)

        def select(condition, a, b):
            # The inverse is the same in all cases, so it is not copied
            return jax.tree.map(lambda x, y: x if x is y else jnp.where(condition, x, y), a, b)

        return select(failed & ~skip, stopped, select(skip, stayed, moved))

    state = jax.lax.while_loop(lambda st: ~st.done & (st.n_iter < 4 * n), step, state)

    # Optimality conditions of the LASSO, computed anew from the solution
    beta, lam = state.best_beta, state.best_lam
    corr = xy - gram @ beta
    violation = jnp.where(beta != 0, jnp.abs(corr - lam * jnp.sign(beta)), jnp.abs(corr) - lam)
    scale = jnp.max(jnp.abs(xy))
    valid = jnp.where(scale > 0, jnp.max(violation) <= 1e-6 * scale, yy == 0)
    return beta, lam, valid


@partial(jax.jit, static_argnames="max_knots")
def _path_batch(gram, xy, yy, n_obs, penalty, max_knots):
    solve = partial(_path_voxel, gram, n_obs=n_obs, penalty=penalty, max_knots=max_knots)
    return jax.vmap(solve, in_axes=(1, 0), out_axes=(1, 0, 0))(xy, yy)


@jax.jit
def _debias_batch(gram, xy, support):
    """Least squares on the support of each voxel, by Cholesky with iterative refinement."""

    def one(b, s):
        matrix = jnp.where(s[:, None] & s[None, :], gram, 0.0) + jnp.diag(~s * jnp.max(gram))
        factor = jax.scipy.linalg.cho_factor(matrix, lower=True)
        beta = update = jnp.where(s, jax.scipy.linalg.cho_solve(factor, jnp.where(s, b, 0.0)), 0.0)
        for _ in range(3):
            residual = jnp.where(s, b - gram @ beta, 0.0)
            update = jax.scipy.linalg.cho_solve(factor, residual)
            beta = jnp.where(s, beta + update, 0.0)
        return beta, jnp.linalg.norm(update) <= 1e-8 * jnp.linalg.norm(beta)

    return jax.vmap(one, in_axes=(1, 1), out_axes=(1, 0))(xy, support)


def _batches(n_voxels, size):
    """Yield the voxels of each batch, repeating the last one so that all have equal size."""
    for start in range(0, n_voxels, size):
        yield np.minimum(np.arange(start, start + size), n_voxels - 1)


def solve_lars_batched(hrf, y, criterion="bic", device=None):
    """Solve the LASSO path of all voxels and select lambda with BIC or AIC.

    Voxels whose solution does not meet the optimality conditions of the LASSO are solved
    again with the voxel-by-voxel solver.

    Parameters
    ----------
    hrf : (E x T) ndarray
        HRF matrix. E stands for the number of volumes times the number of echo-times.
    y : (E x S) ndarray
        Data of S voxels.
    criterion : {"bic", "aic"}, optional
        Criterion to select lambda, by default "bic".
    device : jax.Device, optional
        Device to use, by default JAX's default device.

    Returns
    -------
    coefs : (T x S) ndarray
        Estimates for the selected lambda.
    lambdas : (S,) ndarray
        Selected lambda of each voxel.
    """
    device = device or jax.devices()[0]
    n_scans, n_voxels = hrf.shape[1], y.shape[1]
    n_obs, penalty = criterion_weights(hrf.shape[0], criterion)
    hrf = np.asarray(hrf, dtype=np.float64)
    gram = hrf.T @ hrf
    coefs = np.zeros((n_scans, n_voxels))
    lambdas = np.zeros(n_voxels)
    valid = np.zeros(n_voxels, dtype=bool)
    size = batch_size(device, 6 * 8 * n_scans**2, n_voxels)

    with enable_x64(), jax.default_device(device):
        gram_d = jax.device_put(gram, device)
        for voxels in _batches(n_voxels, size):
            data = np.asarray(y[:, voxels], dtype=np.float64)
            beta, lam, ok = _path_batch(
                gram_d,
                hrf.T @ data,
                np.sum(data**2, axis=0),
                float(n_obs),
                float(penalty),
                n_scans - 1,
            )
            coefs[:, voxels], lambdas[voxels], valid[voxels] = map(np.asarray, (beta, lam, ok))

    # scikit-learn divides lambda by the number of observations
    lambdas /= hrf.shape[0]

    failed = np.flatnonzero(~valid)
    if len(failed):
        LGR.info(f"Solving {len(failed)} of {n_voxels} voxels again on the CPU")
    for voxel in failed:
        coef, lambda_, _, _ = solve_regularization_path(hrf, y[:, voxel], n_scans, criterion)
        coefs[:, voxel], lambdas[voxel] = coef, lambda_
    return coefs, lambdas


def debiasing_spike_batched(hrf, y, estimates_matrix, device=None):
    """Perform debiasing with the spike model for all voxels at once.

    Voxels whose system is too ill-conditioned for the batched solver are solved with the
    voxel-by-voxel solver.

    Parameters
    ----------
    hrf : (E x T) ndarray
        HRF matrix. E stands for the number of volumes times the number of echo-times.
    y : (E x S) ndarray
        Data of S voxels.
    estimates_matrix : (T x S) ndarray
        Estimates whose non-zero coefficients define the support.
    device : jax.Device, optional
        Device to use, by default JAX's default device.

    Returns
    -------
    beta_out : (T x S) ndarray
        Debiased activity-inducing signal.
    """
    device = device or jax.devices()[0]
    support = np.abs(estimates_matrix) > 10 * np.finfo(float).eps
    beta_out = np.zeros(support.shape)
    used = np.flatnonzero(support.any(axis=0))
    if not len(used):
        return beta_out
    hrf = np.asarray(hrf, dtype=np.float64)
    gram = hrf.T @ hrf
    valid = np.zeros(support.shape[1], dtype=bool)
    size = batch_size(device, 4 * 8 * hrf.shape[1] ** 2, len(used))

    with enable_x64(), jax.default_device(device):
        gram_d = jax.device_put(gram, device)
        for batch in _batches(len(used), size):
            voxels = used[batch]
            xy = hrf.T @ np.asarray(y[:, voxels], dtype=np.float64)
            beta, ok = _debias_batch(gram_d, xy, support[:, voxels])
            beta_out[:, voxels], valid[voxels] = np.asarray(beta), np.asarray(ok)

    failed = used[~valid[used]]
    if len(failed):
        LGR.info(f"Debiasing {len(failed)} of {len(used)} voxels again on the CPU")
    for voxel in failed:
        beta_out[:, voxel] = do_debias_spike(hrf, y[:, voxel], estimates_matrix[:, voxel])[0]
    return beta_out

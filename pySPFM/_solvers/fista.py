"""FISTA solver for PFM."""

import logging

import jax
import jax.numpy as jnp
import numpy as np
import pylops
from pyproximal.optimization.primal import AcceleratedProximalGradient
from pyproximal.proximal import L1, L2, L21_plus_L1

from pySPFM._solvers.select_lambda import select_lambda

LGR = logging.getLogger("GENERAL")

# FISTA iterations between two updates of lambda with 'mad_update'. The residuals only say
# whether lambda is too high or too low once the estimates have adapted to it, so updating
# lambda at every iteration makes it overshoot and drift towards zero or infinity.
LAMBDA_UPDATE_INTERVAL = 10


class _VoxelwiseL21PlusL1(L21_plus_L1):
    """L2,1 + L1 mixed norm that accepts one regularization parameter per voxel.

    pyproximal applies the proximal operator with a vector ``sigma`` correctly, but it
    expects a scalar when it evaluates the norm, which it does at every iteration since
    version 0.13.
    """

    def __call__(self, x):
        l1 = np.sum(np.abs(x), axis=0)
        l21 = np.sqrt(np.sum(np.abs(x) ** 2, axis=0))
        return float(np.sum(self.sigma * (self.rho * l1 + (1 - self.rho) * l21)))


def proximal_operator_lasso(y, thr):
    """Perform soft-thresholding.

    Parameters
    ----------
    y : ndarray
        Input data to be soft-thresholded.
    thr : float
        Thresholding value.

    Returns
    -------
    x : ndarray
        Soft-thresholded data.
    """
    # Avoid 0 / 0, which is NaN, when both the data and the threshold are zero
    y_abs = jnp.maximum(jnp.abs(y), jnp.finfo(y.dtype).tiny)
    x = y * jnp.maximum(jnp.zeros(y.shape), 1 - (thr / y_abs))

    # Set values to zero if they are smaller than 1e-10
    x = jnp.where(jnp.abs(x) < 1e-10, jnp.zeros(x.shape), x)

    return x


def proximal_operator_mixed_norm(y, thr, rho_val=0.8, groups="space"):
    """Apply proximal operator for L2,1 + L1 mixed-norm.

    Parameters
    ----------
    y : ndarray
        Input data to be soft-thresholded.
    thr : float or ndarray
        Thresholding value. May be a per-voxel row vector of shape
        ``(1, n_voxels)`` to apply a different threshold to each voxel; it then
        scales both the L1 (sparsity) and L2,1 (grouping) terms of the mixed
        norm, broadcasting across time.
    rho_val : float, optional
        Weight for sparsity over grouping effect, by default 0.8
    groups : str, optional
        Dimension to apply grouping on, by default "space"

    Returns
    -------
    x : ndarray
        Data thresholded with L2,1 + L1 mixed-norm proximal operator.
    """
    # Division parameter of proximal operator
    div = jnp.nan_to_num(y / jnp.abs(y))

    # First parameter of proximal operator
    p_one = jnp.maximum(jnp.zeros(y.shape), (jnp.abs(y) - thr * rho_val))

    # Second parameter of proximal operator
    if groups == "space":
        foo = jnp.sum(jnp.maximum(jnp.zeros(y.shape), jnp.abs(y) - thr * rho_val) ** 2, axis=1)
        foo = foo.reshape(len(foo), 1)
        foo = jnp.dot(foo, jnp.ones((1, y.shape[1])))
    else:
        foo = jnp.sum(jnp.maximum(jnp.zeros(y.shape), jnp.abs(y) - thr * rho_val) ** 2, axis=0)
        foo = foo.reshape(1, len(foo))
        foo = jnp.dot(jnp.ones((y.shape[0], 1)), foo)

    p_two = jnp.maximum(
        jnp.zeros(y.shape),
        jnp.ones(y.shape) - jnp.nan_to_num(thr * (1 - rho_val) / jnp.sqrt(foo)),
    )

    return div * p_one * p_two


def _fista_forward(v, hrf_cov, y_ista_s, c_ist):
    """Forward step of FISTA.

    Parameters
    ----------
    v : ndarray
        Covariance matrix of the data and the HRF
    hrf_cov : ndarray
        Covariance matrix of the HRF
    y_ista_s : ndarray
        FISTA value of the current iteration
    c_ist : float
        ISTA parameter

    Returns
    -------
    ndarray
        Updated estimate of the activity-inducing (spike model) or innovation (block model) signal
    """
    s_fidelity = v - jnp.dot(hrf_cov, y_ista_s)

    return y_ista_s + c_ist * s_fidelity


def _fista_update(t_fista, s, s_old):
    """Update FISTA parameters.

    Parameters
    ----------
    t_fista : float
        Current FISTA parameter
    s : ndarray
        Current estimate of the activity-inducing (spike model) or innovation (block model) signal
    s_old : ndarray
        Previous estimate of the activity-inducing (spike model) or innovation (block model) signal

    Returns
    -------
    t_fista : float
        Current FISTA parameter
    y_fista_s : ndarray
        Current estimate of the activity-inducing (spike model) or innovation (block model) signal
    """
    t_fista_old = t_fista
    t_fista = 0.5 * (1 + jnp.sqrt(1 + 4 * (t_fista_old**2)))

    y_fista_s = s + (s - s_old) * (t_fista_old - 1) / t_fista

    return t_fista, y_fista_s


def _restart_momentum(y_fista_s, s, s_old, y_ista_s):
    """Drop the momentum of the voxels whose last step went against it.

    Momentum built up under a previous lambda makes the residuals oscillate, and lambda with
    them. This is the gradient scheme of O'Donoghue and Candes (2015), applied to each voxel.

    Parameters
    ----------
    y_fista_s : ndarray
        Next point of FISTA, with momentum
    s : ndarray
        Current estimate of the activity-inducing (spike model) or innovation (block model) signal
    s_old : ndarray
        Previous estimate of the activity-inducing (spike model) or innovation (block model) signal
    y_ista_s : ndarray
        Point from which the current estimate was computed

    Returns
    -------
    ndarray
        Next point of FISTA, without momentum in the restarted voxels
    """
    restart = jnp.sum((y_ista_s - s) * (s - s_old), axis=0) > 0
    return jnp.where(restart, s, y_fista_s)


def _has_converged(s, s_old, tol=1e-6):
    """Check if FISTA has converged.

    Parameters
    ----------
    s : ndarray
        Current estimate of the activity-inducing (spike model) or innovation (block model) signal
    s_old : ndarray
        Previous estimate of the activity-inducing (spike model) or innovation (block model) signal
    tol : float, optional
        Tolerance for residuals to find convergence of inverse problem, by default 1e-6

    Returns
    -------
    bool
        True if FISTA has converged, False otherwise
    """
    # Normalized change between iterates. Guard the denominator against the
    # zeros that sparsity produces: 0 -> 0 reads as converged, 0 -> nonzero as a
    # real change (a bare |s_old| denominator yields NaN/inf and blocks stopping).
    estimate_error = jnp.abs(s - s_old) / jnp.maximum(jnp.abs(s_old), 1e-10)

    # Check if the error is smaller than the tolerance for all voxels
    return jnp.all(estimate_error <= tol).astype(jnp.bool_)


def _update_lambda(lambda_, noise_estimate, residuals, lambda_max):
    """Scale lambda so that the residuals approach the level of the noise.

    Parameters
    ----------
    lambda_ : ndarray
        Current lambda of each voxel.
    noise_estimate : ndarray
        Estimate of the standard deviation of the noise of each voxel.
    residuals : ndarray of shape (n_scans, n_voxels)
        Residuals of the echo used to estimate the noise.
    lambda_max : float or ndarray
        Lambda above which all estimates are zero. Larger values change nothing.

    Returns
    -------
    ndarray
        Updated lambda. Voxels that reached the level of the noise keep their lambda.
    """
    nv = np.sqrt(np.mean(np.asarray(residuals) ** 2, axis=0))
    # Each voxel has its own lambda, so update only those still off the noise level
    update = np.abs(nv - noise_estimate) > noise_estimate / 100000
    scale = noise_estimate / np.where(update, nv, 1)
    return np.where(update, np.minimum(lambda_ * scale, lambda_max), lambda_)


def fista(
    hrf,
    y,
    criterion="ut",
    lambda_=None,
    max_iter=400,
    min_iter=10,
    tol=1e-6,
    group=0.2,
    pcg=0.5,
    factor=10,
    lambda_echo=-1,
    use_pylops=False,
    positive_only=False,
    regressors=None,
    weights=None,
    s_init=None,
    lambda_init=None,
):
    """FISTA solver for PFM.

    Parameters
    ----------
    hrf : ndarray
        HRF matrix.
    y : ndarray
        Data to be deconvolved.
    criterion : str, optional
        Criterion to select regularization parameter lambda, by default "ut"
    lambda_ : float, optional
        Regularization parameter, by default None
    max_iter : int, optional
        Maximum number of iterations for FISTA, by default 400
    min_iter : int, optional
        Minimum number of iterations for FISTA, by default 10
    tol : float, optional
        Tolerance for residuals to find convergence of inverse problem, by default 1e-6
    group : float, optional
        Grouping (l2,1-norm) regularization parameter, by default 0.2
    pcg : float, optional
        Percentage of the maximum lambda possible to use as lambda, by default 0.5
    factor : int, optional
        Factor of the estimate of the level of noise to use as lambda, by default 10
    lambda_echo : int, optional
        When using multi-echo data, the number of the echo to estimate the noise from. By default
        -1, which uses all the echoes, except with 'mad_update', which uses the last one.
    use_pylops : bool, optional
        Use pylops library to solve FISTA instead of using pySPFM's FISTA, by default False
    positive_only : bool, optional
        If True, the estimated signal will be forced to be positive, by default False
    regressors : ndarray, optional
        Matrix with regressors to be included in the deconvolution with shape
        (n_timepoints, n_regressors). Regressors are NOT included in the regularization step.
        By default None.
    weights : ndarray, optional
        Per-voxel weight map of shape (n_voxels,) modulating the multivariate
        (L2,1 + L1 mixed-norm) penalty in multivariate mode (``group > 0``),
        adaptive-LASSO style: the effective threshold for voxel ``j`` is
        ``lambda / w_j``, scaling both the sparsity and grouping terms. Higher
        weights mean less penalty (more activity retained); lower weights mean
        more penalty. Weights must be finite and strictly positive; ``w_j = 1``
        is neutral. Only supported for the multivariate FISTA path (not pylops).
        By default
        None (no weighting).
    s_init : ndarray of shape (n_scans, n_voxels), optional
        Estimates to start from, by default None (zeros). Not used with pylops.
    lambda_init : ndarray, optional
        Lambda to start updating from with the 'mad_update' criterion, by default None (the
        noise estimate). Ignored by the other criteria.

    Returns
    -------
    s : ndarray
        Estimates of the activity-inducing (spike model) or innovation (block model) signal
    lambda_ : float
        Selected regularization parameter lambda
    """
    if len(y.shape) == 1:
        n_voxels = 1
        y = y[:, np.newaxis]
    else:
        n_voxels = y.shape[1]
    n_scans = hrf.shape[1]

    # Validate per-voxel weights and build the threshold multiplier (1 / w).
    # Adaptive-LASSO style: higher weight -> smaller threshold -> less penalty.
    # The multiplier scales the whole per-voxel mixed-norm threshold (both the
    # L1 sparsity and L2,1 grouping terms). Left as None when no weights are
    # supplied so the threshold stays bit-identical to the unweighted solver.
    thr_weight = None
    if weights is not None:
        if group <= 0:
            raise ValueError("weights are only supported in multivariate mode (group > 0).")
        if use_pylops:
            raise ValueError("weights are not supported with the pylops backend.")
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if weights.shape != (n_voxels,):
            raise ValueError(f"weights must have shape ({n_voxels},), got {weights.shape}.")
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
            raise ValueError("weights must be finite and strictly positive.")
        thr_weight = (1.0 / weights).reshape(1, -1)

    # Select lambda
    if lambda_ is None:
        lambda_, update_lambda, noise_estimate = select_lambda(
            hrf, y, criterion, factor, pcg, lambda_echo
        )
        if update_lambda and lambda_init is not None:
            lambda_ = lambda_init
    else:
        update_lambda = False
        noise_estimate = 0

    c_ist = 1 / (jnp.linalg.norm(hrf) ** 2)

    if use_pylops and regressors is None:
        # Use pylops if lambda does not need to be updated
        hrf = pylops.MatrixMult(hrf)

        # Data fitting term
        l2 = L2(Op=hrf, b=y, densesolver="numpy")

        # Lambda and proximal operator
        if group == 0:
            prox = L1(sigma=lambda_)
        else:
            prox = _VoxelwiseL21PlusL1(sigma=lambda_, rho=(1 - group))

        LGR.info("Performing FISTA with pylops...")

        s = AcceleratedProximalGradient(
            l2,
            prox,
            tau=c_ist,
            x0=np.zeros((n_scans, n_voxels)),
            niter=max_iter,
            acceleration="fista",
            show=False,
        )

        if positive_only:
            s = np.sign(hrf[1, 0]) * jnp.maximum(np.sign(hrf[1, 0]) * s, 0)

    elif use_pylops and regressors is not None:
        raise ValueError("The regressors option is not available with pylops.")
    else:
        # Append the regressors matrix to the HRF matrix.
        n_regressors = 0
        if regressors is not None:
            if regressors.ndim == 1:
                regressors = regressors.reshape(-1, 1)
            if regressors.shape[0] != hrf.shape[0] and regressors.shape[1] == hrf.shape[0]:
                regressors = regressors.T
            elif regressors.shape[0] != hrf.shape[0] and regressors.shape[1] != hrf.shape[0]:
                raise ValueError("The regressors matrix doesn't have the right dimensions.")

            n_regressors = regressors.shape[1]
            hrf = np.hstack((hrf, regressors))

        # Recalculate c_ist after appending regressors to HRF
        c_ist = 1 / (jnp.linalg.norm(hrf) ** 2)

        # Use FISTA with updating lambda
        hrf_trans = hrf.T
        hrf_cov = jnp.dot(hrf_trans, hrf)
        v = jnp.dot(hrf_trans, y)

        # Initialize with correct dimensions (n_scans + n_regressors if regressors are used)
        y_fista_s = jnp.zeros((hrf.shape[1], n_voxels), dtype=jnp.float32)
        if s_init is not None:
            y_fista_s = y_fista_s.at[:n_scans].set(s_init)
        s = y_fista_s.copy()

        t_fista = 1

        if update_lambda:
            # Compare the residuals with the noise of the same echo
            if hrf.shape[0] == n_scans or lambda_echo == -1:
                echo = slice(hrf.shape[0] - n_scans, None)
            else:
                echo = slice((lambda_echo - 1) * n_scans, lambda_echo * n_scans)
            corr = np.abs(np.asarray(v[:n_scans]))
            if group > 0:
                lambda_max = np.max(np.linalg.norm(corr, axis=1))
            else:
                lambda_max = np.max(corr, axis=0)

        # Compile jit functions
        if group > 0:
            proximal_operator_mixed_norm_jit = jax.jit(proximal_operator_mixed_norm)
        else:
            proximal_operator_lasso_jit = jax.jit(proximal_operator_lasso)

        _fista_forward_jit = jax.jit(_fista_forward)
        _fista_update_jit = jax.jit(_fista_update)
        _restart_momentum_jit = jax.jit(_restart_momentum)
        _has_converged_jit = jax.jit(_has_converged)

        # Perform FISTA. The intermediate forward/prox/update steps are left
        # async -- JAX pipelines them and the convergence check below forces the
        # single sync per iteration that's actually needed. (Calling
        # ``block_until_ready`` after every op serialized the loop for no benefit.)
        for num_iter in range(max_iter):
            # Save results from previous iteration
            s_old = s.copy()
            y_ista_s = y_fista_s.copy()

            z_ista_s = _fista_forward_jit(v, hrf_cov, y_ista_s, c_ist)

            # Per-voxel weighted threshold for the mixed-norm prox. With no
            # weights this is exactly ``c_ist * lambda_`` (bit-identical to the
            # unweighted solver); the per-voxel multiplier is only applied when
            # weights are supplied.
            mixed_thr = c_ist * lambda_ if thr_weight is None else c_ist * lambda_ * thr_weight

            # Estimate s
            if n_regressors > 0:
                z_hrf = z_ista_s[:n_scans]
                z_regs = z_ista_s[n_scans:]

                if group > 0:
                    s_hrf = proximal_operator_mixed_norm_jit(z_hrf, mixed_thr, rho_val=(1 - group))
                else:
                    s_hrf = proximal_operator_lasso_jit(z_hrf, c_ist * lambda_)

                s = jnp.vstack((s_hrf, z_regs))
            else:
                if group > 0:
                    s = proximal_operator_mixed_norm_jit(z_ista_s, mixed_thr, rho_val=(1 - group))
                else:
                    s = proximal_operator_lasso_jit(z_ista_s, c_ist * lambda_)

            if positive_only:
                s = np.sign(hrf[1, 0]) * jnp.maximum(np.sign(hrf[1, 0]) * s, 0)

            t_fista, y_fista_s = _fista_update_jit(t_fista, s, s_old)
            if update_lambda:
                y_fista_s = _restart_momentum_jit(y_fista_s, s, s_old, y_ista_s)

            # Convergence: pass (current, previous) so _has_converged normalizes
            # by |s_old| as documented. This is also the single per-iteration sync
            # (the forward/prox/update steps above are left async).
            converged = num_iter >= min_iter and bool(_has_converged_jit(s, s_old, tol))

            # Update lambda, except after the last iteration: it has to match the estimates
            if (
                update_lambda
                and num_iter + 1 < max_iter
                and (converged or (num_iter + 1) % LAMBDA_UPDATE_INTERVAL == 0)
            ):
                lambda_old = lambda_
                residuals = y[echo] - np.dot(hrf[echo], s)
                lambda_ = _update_lambda(lambda_, noise_estimate, residuals, lambda_max)
                converged = converged and np.array_equal(lambda_, lambda_old)

            if converged:
                break

            LGR.debug(f"Iteration: {str(num_iter)} / {str(max_iter)}")

        # Extract only HRF estimates (exclude regressor coefficients)
        if n_regressors > 0:
            s = s[:n_scans, :]

    return s, lambda_

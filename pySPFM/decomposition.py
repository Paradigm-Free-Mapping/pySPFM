"""Sparse hemodynamic deconvolution estimators.

This module contains estimators for sparse deconvolution of fMRI data:

- `SparseDeconvolution`: Sparse Paradigm Free Mapping (SPFM) using LARS or FISTA.
- `LowRankPlusSparse`: Low-Rank plus Sparse decomposition (SPLORA).
- `StabilitySelection`: Stability selection for robust deconvolution.
"""

import logging
from abc import abstractmethod

import jax
import numpy as np
from dask import compute
from dask import delayed as delayed_dask

from pySPFM._solvers.batched_lars import debiasing_spike_batched, solve_lars_batched
from pySPFM._solvers.debiasing import debiasing_block, debiasing_spike
from pySPFM._solvers.device import batch_size, is_gpu, on_cpu, resolve_device
from pySPFM._solvers.fista import fista
from pySPFM._solvers.hrf_generator import HRFMatrix
from pySPFM._solvers.lars import solve_regularization_path
from pySPFM._solvers.stability_selection import stability_selection
from pySPFM.base import (
    BaseEstimator,
    DeconvolutionMixin,
    TransformerMixin,
    check_is_fitted,
)

LGR = logging.getLogger("GENERAL")

__all__ = [
    "SparseDeconvolution",
    "LowRankPlusSparse",
    "StabilitySelection",
]


_FISTA_CRITERIA = ["mad", "mad_update", "ut", "lut", "factor", "pcg", "eigval"]


class _BaseDeconvolution(DeconvolutionMixin, TransformerMixin, BaseEstimator):
    """Base class for hemodynamic deconvolution estimators.

    This class provides common functionality for all deconvolution estimators.

    Parameters
    ----------
    tr : float
        Repetition time (TR) of the fMRI acquisition in seconds.
    te : list of float, default=None
        Echo times in seconds for multi-echo data. If None or [0], assumes
        single-echo data.
    hrf_model : str, default='spm'
        HRF model to use. Options are 'spm', 'glover', or a path to a custom
        HRF file (.1D or .txt).
    block_model : bool, default=False
        If True, estimate innovation signals (block model).
        If False, estimate activity-inducing signals (spike model).
    n_jobs : int, default=1
        Number of parallel jobs for voxel-wise computation.
    """

    _parameter_constraints = {
        "tr": [float, int],
        "hrf_model": [str],
        "block_model": [bool],
        "n_jobs": [int],
    }

    @abstractmethod
    def __init__(
        self,
        *,
        tr,
        te=None,
        hrf_model="spm",
        block_model=False,
        n_jobs=1,
    ):
        self.tr = tr
        self.te = te if te is not None else [0]
        self.hrf_model = hrf_model
        self.block_model = block_model
        self.n_jobs = n_jobs

    def _generate_hrf_matrix(self, n_scans, block=None):
        """Generate the HRF convolution matrix.

        Parameters
        ----------
        n_scans : int
            Number of timepoints.
        block : bool, optional
            Whether to add the integrator of the block model. By default, ``block_model``.

        Returns
        -------
        hrf_matrix : ndarray of shape (n_scans * n_echoes, n_scans)
            The HRF convolution matrix.
        """
        # Convert TE from ms to s if needed
        te = self.te
        if te is not None and len(te) > 0:
            if all(t >= 1 for t in te if t > 0):
                te = [t / 1000 for t in te]

        hrf_obj = HRFMatrix(
            te=te, block=self.block_model if block is None else block, model=self.hrf_model
        )
        hrf_obj.generate_hrf(tr=self.tr, n_scans=n_scans)
        return hrf_obj.hrf_

    def _debias_block(self, X, n_scans):
        """Turn the innovation signal in ``coef_`` into the debiased activity-inducing signal.

        The activity-inducing signal is already integrated, so the fitted signal must use the
        HRF matrix without the integrator from here on.
        """
        self._coef_hrf_matrix = self._generate_hrf_matrix(n_scans, block=False)
        self.coef_ = debiasing_block(hrf=self._coef_hrf_matrix, y=X, estimates_matrix=self.coef_)

    def _dask_compute(self, futures):
        """Run dask compute with the scheduler selected by ``n_jobs``.

        Uses the synchronous scheduler when ``n_jobs=1`` (default, safe for
        all environments) and the threaded scheduler otherwise.  Because the
        per-voxel solvers (LARS, FISTA) call into numpy/scipy C extensions
        that release the GIL, threads provide real parallelism here.

        Parameters
        ----------
        futures : list of dask.delayed
            Delayed objects to compute.

        Returns
        -------
        results : list
            Computed results in the same order as ``futures``.
        """
        if self.n_jobs == 0 or self.n_jobs < -1:
            raise ValueError(
                f"n_jobs must be -1 (use all CPUs) or a positive integer >= 1, got {self.n_jobs!r}"
            )
        if self.n_jobs == 1:
            return compute(futures, scheduler="synchronous")[0]
        num_workers = None if self.n_jobs == -1 else self.n_jobs
        return compute(futures, scheduler="threads", num_workers=num_workers)[0]

    @abstractmethod
    def fit(self, X, y=None):
        """Fit the deconvolution model.

        Parameters
        ----------
        X : array-like of shape (n_timepoints, n_voxels)
            The fMRI timeseries data.
        y : None
            Not used, present for API consistency.

        Returns
        -------
        self : object
            Returns self.
        """
        pass

    def transform(self, X):
        """Apply deconvolution to the data.

        For most deconvolution methods, transform returns the stored
        coefficients from fit, as the deconvolution is data-specific.

        Parameters
        ----------
        X : array-like of shape (n_timepoints, n_voxels)
            The fMRI timeseries data.

        Returns
        -------
        coef : ndarray of shape (n_timepoints, n_voxels)
            The deconvolved activity-inducing or innovation signals.
        """
        check_is_fitted(self, ["coef_"])
        return self.coef_


class SparseDeconvolution(_BaseDeconvolution):
    """Sparse hemodynamic deconvolution using LARS or FISTA.

    This estimator implements Sparse Paradigm Free Mapping (SPFM) for
    deconvolution of fMRI data. It estimates activity-inducing signals
    (spike model) or innovation signals (block model) from BOLD timeseries.

    The estimator supports two solving modes:

    **Univariate mode** (``group=0.0``, default):
        Each voxel is solved independently using pure L1 (LASSO) regularization.
        This is efficient and suitable when spatial structure is not important.

    **Multivariate mode** (``group > 0.0``):
        All voxels are solved jointly using L2,1 mixed-norm regularization,
        which encourages spatial grouping of activity across voxels at the
        same timepoint. This leverages spatial structure in 4D fMRI data.
        Requires a FISTA-compatible criterion ('mad', 'factor', etc.).

    Parameters
    ----------
    tr : float
        Repetition time (TR) of the fMRI acquisition in seconds.
    te : list of float, default=None
        Echo times in milliseconds for multi-echo data. If None or [0],
        assumes single-echo data.
    hrf_model : str, default='spm'
        HRF model to use. Options are 'spm', 'glover', or a path to a custom
        HRF file (.1D or .txt).
    block_model : bool, default=False
        If True, estimate innovation signals (block model).
        If False, estimate activity-inducing signals (spike model).
    criterion : str, default='bic'
        Criterion for lambda selection:

        - 'bic', 'aic': Information criteria (LARS solver, univariate only).
        - 'mad', 'mad_update', 'ut', 'lut', 'factor', 'pcg', 'eigval':
          Noise-based criteria (FISTA solver, supports multivariate).

    debias : bool, default=True
        If True, perform debiasing step to recover true amplitude.
    group : float, default=0.0
        Weight for spatial grouping using L2,1 mixed-norm regularization.
        Range [0, 1] where:

        - ``group=0.0``: Pure L1/LASSO (univariate, voxel-wise independent).
        - ``group=1.0``: Pure L2,1 (multivariate, maximum spatial grouping).
        - ``0 < group < 1``: Elastic net-like mix of L1 and L2,1.

        When ``group > 0``, the solver operates on all voxels jointly
        (multivariate mode) and requires a FISTA-compatible criterion.
    pcg : float, default=0.5
        Fraction of the maximum lambda, above which all estimates of a voxel are zero, to
        use as lambda (for criterion='pcg').
    factor : float, default=1.0
        Factor to multiply noise estimate for lambda selection.
    max_iter : int, default=400
        Maximum number of iterations for the FISTA solver.
    tol : float, default=1e-6
        Convergence tolerance.
    n_jobs : int, default=1
        Number of parallel jobs for the per-voxel LARS criteria ('bic', 'aic').
        The FISTA criteria solve all voxels in a single batched call, so n_jobs
        has no effect on them.
        In multivariate mode, computation is inherently joint.
    positive : bool, default=False
        If True, keep only activations, i.e. increases of the BOLD signal. Their coefficients
        are positive with single-echo data, and negative with multi-echo data, where they are
        changes in R2*. The 'bic' and 'aic' criteria and the debiasing step of the block model
        don't apply this constraint.
    weights : ndarray of shape (n_voxels,), default=None
        Per-voxel weight map modulating the multivariate (L2,1 + L1 mixed-norm)
        penalty in multivariate mode (``group > 0``), adaptive-LASSO style: the
        effective threshold for voxel ``j`` is ``lambda / w_j``, scaling both the
        sparsity and grouping terms. Higher weights penalize less (retain more
        activity); lower weights penalize more. Must be finite and strictly
        positive (``w_j = 1`` is neutral). Only valid in multivariate mode; passing
        ``weights`` with ``group == 0`` (or a LARS criterion) raises ``ValueError``.
    device : {'auto', 'cpu', 'gpu'}, default='auto'
        Device to run the solvers on. 'auto' uses a GPU if JAX was installed with GPU
        support (``pip install 'pySPFM[cuda12]'``) and finds one, and the CPU otherwise.
        'gpu' raises an error if there is none. On a GPU, the LARS criteria and the
        debiasing step of the spike model are solved for many voxels at once.

    Attributes
    ----------
    coef_ : ndarray of shape (n_timepoints, n_voxels)
        Estimated activity-inducing (spike) or innovation (block) signals.
    lambda_ : ndarray of shape (n_voxels,) or float
        Selected regularization parameter. In multivariate mode, a single
        lambda is used for all voxels.
    hrf_matrix_ : ndarray of shape (n_timepoints * n_echoes, n_timepoints)
        The HRF convolution matrix used for deconvolution.
    n_features_in_ : int
        Number of voxels seen during fit.
    n_iter_ : int
        Number of iterations run.

    Examples
    --------
    Univariate deconvolution (each voxel independent):

    >>> from pySPFM import SparseDeconvolution
    >>> import numpy as np
    >>> X = np.random.randn(100, 50)  # 100 timepoints, 50 voxels
    >>> model = SparseDeconvolution(tr=2.0, criterion='bic', group=0.0)
    >>> model.fit(X)
    SparseDeconvolution(criterion='bic', group=0.0, tr=2.0)

    Multivariate deconvolution (joint spatial regularization):

    >>> model = SparseDeconvolution(tr=2.0, criterion='factor', group=0.5)
    >>> model.fit(X)  # All voxels solved jointly
    SparseDeconvolution(criterion='factor', group=0.5, tr=2.0)

    See Also
    --------
    LowRankPlusSparse : Low-rank plus sparse decomposition.
    StabilitySelection : Stability selection for robust feature selection.

    References
    ----------
    .. [1] Caballero-Gaudes, C., et al. (2013). "Paradigm Free Mapping with
       Sparse Regression Automatically Detects Single-Trial Functional
       Magnetic Resonance Imaging Blood Oxygenation Level Dependent
       Responses." Human Brain Mapping.
    """

    _lars_criteria = ["bic", "aic"]
    _fista_criteria = _FISTA_CRITERIA

    def __init__(
        self,
        *,
        tr,
        te=None,
        hrf_model="spm",
        block_model=False,
        criterion="bic",
        debias=True,
        group=0.0,
        pcg=0.5,
        factor=1.0,
        lambda_echo=-1,
        max_iter=400,
        min_iter=50,
        tol=1e-6,
        n_jobs=1,
        positive=False,
        weights=None,
        device="auto",
    ):
        super().__init__(
            tr=tr,
            te=te,
            hrf_model=hrf_model,
            block_model=block_model,
            n_jobs=n_jobs,
        )
        self.criterion = criterion
        self.debias = debias
        self.group = group
        self.pcg = pcg
        self.factor = factor
        self.lambda_echo = lambda_echo
        self.max_iter = max_iter
        self.min_iter = min_iter
        self.tol = tol
        self.positive = positive
        self.weights = weights
        self.device = device

    def fit(self, X, y=None):
        """Fit the sparse deconvolution model.

        Parameters
        ----------
        X : array-like of shape (n_timepoints, n_voxels) or \
                (n_timepoints * n_echoes, n_voxels)
            The fMRI timeseries data. For multi-echo data, timepoints from
            different echoes should be concatenated along the first axis.
        y : None
            Not used, present for API consistency.

        Returns
        -------
        self : object
            Fitted estimator.

        Raises
        ------
        ValueError
            If ``group > 0`` is used with a LARS criterion ('bic', 'aic'),
            since multivariate mode requires FISTA.
        """
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_te = len(self.te) if self.te[0] != 0 else 1
        n_total, n_voxels = X.shape
        n_scans = n_total // n_te

        self.n_features_in_ = n_voxels
        self.n_samples_ = n_total

        # Validate group parameter compatibility with criterion
        if self.group > 0 and self.criterion in self._lars_criteria:
            raise ValueError(
                f"Multivariate mode (group={self.group}) is not compatible with "
                f"LARS-based criterion '{self.criterion}'. Use a FISTA-compatible "
                f"criterion: {self._fista_criteria}."
            )

        # Validate weights: only meaningful in multivariate mode (group > 0 with FISTA),
        # otherwise they would be silently ignored by the univariate/LARS solvers.
        if self.weights is not None:
            if self.group <= 0 or self.criterion not in self._fista_criteria:
                raise ValueError(
                    "weights are only supported in multivariate mode (group > 0 with a "
                    f"FISTA-compatible criterion: {self._fista_criteria})."
                )
            weights_check = np.asarray(self.weights).reshape(-1)
            if weights_check.shape != (n_voxels,):
                raise ValueError(
                    f"weights must have shape ({n_voxels},), got {weights_check.shape}."
                )
            if not np.all(np.isfinite(weights_check)) or np.any(weights_check <= 0):
                raise ValueError("weights must be finite and strictly positive.")

        device = resolve_device(self.device)

        # Generate HRF matrix
        self.hrf_matrix_ = self._generate_hrf_matrix(n_scans)
        self._coef_hrf_matrix = self.hrf_matrix_

        # Initialize outputs
        self.coef_ = np.zeros((n_scans, n_voxels))
        self.lambda_ = np.zeros(n_voxels)

        # Solve using LARS or FISTA
        with jax.default_device(device):
            if self.criterion in self._lars_criteria:
                # Univariate mode only (group=0)
                self._fit_lars(X, n_scans, n_voxels, device)
            elif self.criterion in self._fista_criteria:
                if self.group > 0:
                    # Multivariate mode: solve all voxels jointly
                    self._fit_fista_multivariate(X, n_scans, n_voxels)
                else:
                    # Univariate mode: solve each voxel independently
                    self._fit_fista(X, n_scans, n_voxels, device)
            else:
                raise ValueError(
                    f"Invalid criterion '{self.criterion}'. Must be one of "
                    f"{self._lars_criteria + self._fista_criteria}."
                )

        # Perform debiasing
        if self.debias:
            self._debias(X, n_scans, device)

        return self

    def _fit_lars(self, X, n_scans, n_voxels, device):
        """Fit using LARS algorithm, for many voxels at once on a GPU."""
        if is_gpu(device):
            self.coef_, self.lambda_ = solve_lars_batched(
                self.hrf_matrix_, X, self.criterion, device
            )
            return

        n_lambdas = int(np.ceil(n_scans))

        futures = []
        for vox_idx in range(n_voxels):
            fut = delayed_dask(solve_regularization_path, pure=False)(
                self.hrf_matrix_,
                X[:, vox_idx],
                n_lambdas,
                self.criterion,
                False,  # use_fista
                None,  # regressors
            )
            futures.append(fut)

        results = self._dask_compute(futures)

        for vox_idx in range(n_voxels):
            self.coef_[:, vox_idx] = np.squeeze(results[vox_idx][0])
            self.lambda_[vox_idx] = np.squeeze(results[vox_idx][1])

    def _fit_fista(self, X, n_scans, n_voxels, device):
        """Fit using FISTA algorithm (univariate); all voxels in one batched call.

        With ``group=0`` the proximal operator is element-wise, so a single
        ``fista`` call over the full ``(n_scans, n_voxels)`` matrix is equivalent
        to solving each voxel independently -- but it replaces ``n_voxels``
        separate solves with one batched GEMM, which is ~50x faster on
        whole-brain data and avoids the per-voxel dispatch overhead. ``n_jobs``
        therefore has no effect here; it still applies to the LARS criteria.
        """
        # Split the voxels only if they do not fit in the memory of a GPU. 'eigval' uses all
        # voxels to select lambda, and 'mad_update' updates lambda until all voxels converge,
        # so they are never split.
        size = n_voxels
        if is_gpu(device) and self.criterion not in ("eigval", "mad_update"):
            n_bytes = 4 * (2 * X.shape[0] + 8 * n_scans)
            size = batch_size(device, n_bytes, n_voxels, max_bytes=float("inf"))

        for start in range(0, n_voxels, size):
            voxels = slice(start, start + size)
            coef, lambda_ = fista(
                self.hrf_matrix_,
                X[:, voxels],
                criterion=self.criterion,
                max_iter=self.max_iter,
                min_iter=self.min_iter,
                tol=self.tol,
                group=0.0,  # Univariate mode: element-wise (per-voxel) lasso prox
                pcg=self.pcg,
                factor=self.factor,
                lambda_echo=self.lambda_echo,
                positive_only=self.positive,
            )
            self.coef_[:, voxels] = np.asarray(coef).reshape(n_scans, -1)
            # select_lambda returns one lambda per voxel (or a scalar for 'eigval'),
            # which numpy broadcasts to the per-voxel vector the API promises.
            self.lambda_[voxels] = np.asarray(lambda_, dtype=float).ravel()

    def _fit_fista_multivariate(self, X, n_scans, n_voxels):
        """Fit using FISTA algorithm (multivariate, joint spatial regularization).

        When group > 0, all voxels are solved jointly using L2,1 mixed-norm
        regularization, which encourages spatial grouping of activity.
        """
        LGR.info(
            f"Multivariate mode: solving {n_voxels} voxels jointly with "
            f"L2,1 regularization (group={self.group})"
        )

        # Solve all voxels together - fista handles (n_timepoints, n_voxels) input
        coef, lambda_val = fista(
            self.hrf_matrix_,
            X,
            criterion=self.criterion,
            max_iter=self.max_iter,
            min_iter=self.min_iter,
            tol=self.tol,
            group=self.group,
            pcg=self.pcg,
            factor=self.factor,
            lambda_echo=self.lambda_echo,
            positive_only=self.positive,
            weights=self.weights,
        )

        self.coef_ = np.squeeze(coef)
        # In multivariate mode, a single lambda is used for all voxels
        self.lambda_ = np.full(n_voxels, lambda_val)

    def _debias(self, X, n_scans, device):
        """Perform debiasing step."""
        if self.block_model:
            self._debias_block(X, n_scans)
        elif is_gpu(device) and not self.positive:
            self.coef_ = debiasing_spike_batched(self.hrf_matrix_, X, self.coef_, device)
        else:
            self.coef_, _ = debiasing_spike(
                self.hrf_matrix_, X, self.coef_, non_negative=self.positive
            )


def _select_n_components(singular_values, threshold):
    """Select the number of low-rank components from the gaps between singular values.

    Components are kept up to the first singular value that exceeds the next one by at least
    ``threshold``, as a fraction of the next one (Uruñuela et al., 2021). At least one component
    is always kept.

    Parameters
    ----------
    singular_values : ndarray
        Singular values in descending order.
    threshold : float
        Minimum relative gap between consecutive singular values.

    Returns
    -------
    int
        Number of low-rank components.
    """
    if len(singular_values) == 1:
        return 1
    gaps = singular_values[:-1] - singular_values[1:]
    is_gap = (gaps > 0) & (gaps >= threshold * singular_values[1:])
    return int(np.argmax(is_gap)) + 1


class LowRankPlusSparse(_BaseDeconvolution):
    """Low-rank plus sparse deconvolution (SPLORA).

    This estimator implements the Sparse and Low-Rank Paradigm Free Mapping
    (SPLORA) algorithm, which separates fMRI data into low-rank (global/
    structured) and sparse (transient neuronal) components.

    With multi-echo data, the low-rank component is the same in every echo, while the sparse
    component scales with the echo time.

    Parameters
    ----------
    tr : float
        Repetition time (TR) of the fMRI acquisition in seconds.
    te : list of float, default=None
        Echo times in seconds for multi-echo data. If None or [0], assumes
        single-echo data.
    hrf_model : str, default='spm'
        HRF model to use. Options are 'spm', 'glover', or a path to a custom
        HRF file (.1D or .txt).
    block_model : bool, default=False
        If True, estimate innovation signals (block model).
        If False, estimate activity-inducing signals (spike model).
    criterion : str, default='mad_update'
        Criterion for lambda selection. Options: 'mad', 'mad_update', 'ut',
        'lut', 'factor', 'pcg', 'eigval'.
    eigval_threshold : float, default=0.1
        Minimum relative gap between consecutive singular values of the data, used to
        select the number of low-rank components: components are kept up to the first
        singular value that is at least this fraction larger than the next one. With the
        default, that is a 10% difference. At least one component is always kept.
    debias : bool, default=True
        If True, perform debiasing step to recover true amplitude.
    group : float, default=0.0
        Weight for spatial grouping (L2,1-norm). Range [0, 1].
    pcg : float, default=0.5
        Fraction of the maximum lambda, above which all estimates of a voxel are zero, to
        use as lambda (for criterion='pcg').
    factor : float, default=1.0
        Factor to multiply noise estimate for lambda selection.
    max_iter : int, default=100
        Maximum number of FISTA iterations.
    n_jobs : int, default=1
        Not used: all voxels are solved in a single batched call.

    Attributes
    ----------
    coef_ : ndarray of shape (n_timepoints, n_voxels)
        Estimated sparse (neuronal) activity-inducing signals.
    low_rank_ : ndarray of shape (n_timepoints, n_voxels)
        Estimated low-rank (global/structured) component. With multi-echo data, this same
        component is part of every echo.
    lambda_ : ndarray of shape (n_voxels,)
        Selected regularization parameter for each voxel.
    hrf_matrix_ : ndarray of shape (n_timepoints * n_echoes, n_timepoints)
        The HRF convolution matrix used for deconvolution.
    n_features_in_ : int
        Number of voxels seen during fit.

    Examples
    --------
    >>> from pySPFM import LowRankPlusSparse
    >>> import numpy as np
    >>> X = np.random.randn(100, 50)  # 100 timepoints, 50 voxels
    >>> model = LowRankPlusSparse(tr=2.0)
    >>> model.fit(X)
    LowRankPlusSparse(tr=2.0)
    >>> sparse_signal = model.coef_
    >>> global_signal = model.low_rank_

    See Also
    --------
    SparseDeconvolution : Standard sparse deconvolution without low-rank.

    References
    ----------
    .. [1] Uruñuela, E., et al. (2021). "A low rank and sparse paradigm free
       mapping algorithm for EEG-informed fMRI." IEEE ISBI.
    """

    _fista_criteria = _FISTA_CRITERIA

    def __init__(
        self,
        *,
        tr,
        te=None,
        hrf_model="spm",
        block_model=False,
        criterion="mad_update",
        eigval_threshold=0.1,
        debias=True,
        group=0.0,
        factor=1.0,
        max_iter=100,
        min_iter=10,
        tol=1e-6,
        n_jobs=1,
        pcg=0.5,
    ):
        super().__init__(
            tr=tr,
            te=te,
            hrf_model=hrf_model,
            block_model=block_model,
            n_jobs=n_jobs,
        )
        self.criterion = criterion
        self.eigval_threshold = eigval_threshold
        self.debias = debias
        self.group = group
        self.pcg = pcg
        self.factor = factor
        self.max_iter = max_iter
        self.min_iter = min_iter
        self.tol = tol

    def fit(self, X, y=None):
        """Fit the low-rank plus sparse deconvolution model.

        Parameters
        ----------
        X : array-like of shape (n_timepoints, n_voxels) or \
                (n_timepoints * n_echoes, n_voxels)
            The fMRI timeseries data.
        y : None
            Not used, present for API consistency.

        Returns
        -------
        self : object
            Fitted estimator.

        Raises
        ------
        ValueError
            If ``criterion`` is not one of the FISTA criteria.
        """
        from scipy.linalg import svd

        if self.criterion not in self._fista_criteria:
            raise ValueError(
                f"Invalid criterion '{self.criterion}'. Must be one of {self._fista_criteria}."
            )

        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_te = len(self.te) if self.te[0] != 0 else 1
        n_total, n_voxels = X.shape
        n_scans = n_total // n_te

        self.n_features_in_ = n_voxels
        self.n_samples_ = n_total

        # Generate HRF matrix
        self.hrf_matrix_ = self._generate_hrf_matrix(n_scans)
        self._coef_hrf_matrix = self.hrf_matrix_

        # Initialize components
        self.coef_ = np.zeros((n_scans, n_voxels))
        self.lambda_ = None
        n_components = None
        residual = X

        # Iterative low-rank + sparse decomposition
        for iter_idx in range(self.max_iter):
            coef_old = self.coef_

            # Step 1: Estimate the low-rank component from the residual. It is the same in every
            # echo, so its least-squares estimate comes from the average across echoes.
            residual_mean = residual.reshape(n_te, n_scans, n_voxels).mean(axis=0)
            U, s, Vt = svd(residual_mean, full_matrices=False)

            # The number of components is selected once, on the data
            if n_components is None:
                n_components = _select_n_components(s, self.eigval_threshold)
                LGR.info(f"{n_components} low-rank component(s) found")

            self.low_rank_ = (U[:, :n_components] * s[:n_components]) @ Vt[:n_components]

            # Step 2: Estimate the sparse component from (X - low_rank), for all voxels at once.
            # Start from the previous estimates, so that the solver converges across iterations.
            coef, lambda_ = on_cpu(fista)(
                self.hrf_matrix_,
                X - np.tile(self.low_rank_, (n_te, 1)),
                criterion=self.criterion,
                max_iter=50,
                min_iter=self.min_iter,
                tol=self.tol,
                group=self.group,
                pcg=self.pcg,
                factor=self.factor,
                s_init=self.coef_,
                lambda_init=self.lambda_,
            )
            self.coef_ = np.asarray(coef, dtype=float)
            self.lambda_ = np.array(np.broadcast_to(lambda_, n_voxels), dtype=float)

            # Update residual for next iteration
            residual = X - np.dot(self.hrf_matrix_, self.coef_)

            # Check convergence (simplified)
            if iter_idx > 0:
                change = np.linalg.norm(self.coef_ - coef_old) / (np.linalg.norm(coef_old) + 1e-10)
                if change < self.tol:
                    break

        self.n_iter_ = iter_idx + 1

        # Perform debiasing
        if self.debias:
            X_sparse = X - np.tile(self.low_rank_, (n_te, 1))
            if self.block_model:
                self._debias_block(X_sparse, n_scans)
            else:
                self.coef_, _ = debiasing_spike(self.hrf_matrix_, X_sparse, self.coef_)

        return self

    def get_fitted_signal(self):
        """Get the full fitted signal (low-rank + HRF*sparse).

        Returns
        -------
        fitted : ndarray of shape (n_timepoints * n_echoes, n_voxels)
            The full reconstructed signal.
        """
        check_is_fitted(self, ["coef_", "low_rank_", "hrf_matrix_"])
        n_te = self.hrf_matrix_.shape[0] // self.hrf_matrix_.shape[1]
        return np.tile(self.low_rank_, (n_te, 1)) + super().get_fitted_signal()


class StabilitySelection(_BaseDeconvolution):
    """Stability selection for robust sparse deconvolution.

    This estimator uses stability selection to identify robust features
    in the sparse deconvolution problem. It runs multiple deconvolutions
    on subsampled data and returns the selection frequency (AUC) for each
    timepoint.

    Parameters
    ----------
    tr : float
        Repetition time (TR) of the fMRI acquisition in seconds.
    te : list of float, default=None
        Echo times in seconds for multi-echo data.
    hrf_model : str, default='spm'
        HRF model to use.
    block_model : bool, default=False
        If True, estimate innovation signals (block model).
    n_surrogates : int, default=50
        Number of bootstrap surrogates.
    n_lambdas : int, default=None
        Number of lambda values in the regularization path.
        If None, uses n_scans.
    threshold : float, default=0.6
        Selection threshold for considering a feature as selected.
    n_jobs : int, default=1
        Number of parallel jobs.

    Attributes
    ----------
    selection_frequency_ : ndarray of shape (n_timepoints, n_voxels)
        Selection frequency (AUC) for each timepoint and voxel.
    coef_ : ndarray of shape (n_timepoints, n_voxels)
        Binary selection indicators based on threshold.
    hrf_matrix_ : ndarray
        The HRF convolution matrix.
    n_features_in_ : int
        Number of voxels.

    Examples
    --------
    >>> from pySPFM import StabilitySelection
    >>> import numpy as np
    >>> X = np.random.randn(100, 50)
    >>> model = StabilitySelection(tr=2.0, n_surrogates=20)
    >>> model.fit(X)
    StabilitySelection(n_surrogates=20, tr=2.0)
    >>> selection_freq = model.selection_frequency_

    See Also
    --------
    SparseDeconvolution : Standard sparse deconvolution.

    References
    ----------
    .. [1] Meinshausen, N. and Bühlmann, P. (2010). "Stability selection."
       Journal of the Royal Statistical Society: Series B.
    """

    def __init__(
        self,
        *,
        tr,
        te=None,
        hrf_model="spm",
        block_model=False,
        n_surrogates=50,
        n_lambdas=None,
        threshold=0.6,
        n_jobs=1,
    ):
        super().__init__(
            tr=tr,
            te=te,
            hrf_model=hrf_model,
            block_model=block_model,
            n_jobs=n_jobs,
        )
        self.n_surrogates = n_surrogates
        self.n_lambdas = n_lambdas
        self.threshold = threshold

    def fit(self, X, y=None):
        """Fit the stability selection model.

        Parameters
        ----------
        X : array-like of shape (n_timepoints, n_voxels)
            The fMRI timeseries data.
        y : None
            Not used, present for API consistency.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_te = len(self.te) if self.te[0] != 0 else 1
        n_total, n_voxels = X.shape
        n_scans = n_total // n_te

        self.n_features_in_ = n_voxels
        self.n_samples_ = n_total

        # Generate HRF matrix
        self.hrf_matrix_ = self._generate_hrf_matrix(n_scans)
        self._coef_hrf_matrix = self.hrf_matrix_

        n_lambdas = self.n_lambdas if self.n_lambdas is not None else n_scans

        # Initialize selection frequencies
        self.selection_frequency_ = np.zeros((n_scans, n_voxels))

        # Run stability selection for each voxel
        futures = []
        for vox_idx in range(n_voxels):
            fut = delayed_dask(on_cpu(stability_selection))(
                self.hrf_matrix_,
                X[:, vox_idx],
                n_lambdas,
                self.n_surrogates,
            )
            futures.append(fut)

        results = self._dask_compute(futures)

        for vox_idx in range(n_voxels):
            self.selection_frequency_[:, vox_idx] = np.squeeze(results[vox_idx])

        # Threshold to get binary selections
        self.coef_ = (self.selection_frequency_ >= self.threshold).astype(float)

        return self

    def transform(self, X):
        """Return selection frequencies.

        Parameters
        ----------
        X : array-like of shape (n_timepoints, n_voxels)
            The fMRI timeseries data (not used, returns stored frequencies).

        Returns
        -------
        selection_frequency : ndarray of shape (n_timepoints, n_voxels)
            Selection frequency (AUC) for each timepoint.
        """
        check_is_fitted(self, ["selection_frequency_"])
        return self.selection_frequency_

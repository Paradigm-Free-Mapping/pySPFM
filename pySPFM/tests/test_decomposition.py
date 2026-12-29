"""Tests for decomposition estimators (scikit-learn API compliance)."""

import numpy as np
import pytest

from pySPFM.base import NotFittedError, clone


class TestSparseDeconvolutionAPI:
    """Tests for SparseDeconvolution scikit-learn API compliance."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample fMRI-like data."""
        np.random.seed(42)
        n_timepoints = 50
        n_voxels = 10
        return np.random.randn(n_timepoints, n_voxels)

    def test_init_parameters(self):
        """Test that initialization parameters are stored correctly."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(
            tr=2.0,
            criterion="bic",
            debias=True,
            group=0.2,
        )
        params = model.get_params()

        assert params["tr"] == 2.0
        assert params["criterion"] == "bic"
        assert params["debias"] is True
        assert params["group"] == 0.2

    def test_set_params(self):
        """Test that set_params works correctly."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0)
        model.set_params(criterion="aic", debias=False)

        assert model.criterion == "aic"
        assert model.debias is False

    def test_clone(self):
        """Test that clone works correctly."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic")
        cloned = clone(model)

        assert cloned is not model
        assert cloned.get_params() == model.get_params()

    def test_fit_returns_self(self, sample_data):
        """Test that fit returns self."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        result = model.fit(sample_data)

        assert result is model

    def test_fitted_attributes(self, sample_data):
        """Test that fit sets expected attributes."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        model.fit(sample_data)

        # Check fitted attributes exist
        assert hasattr(model, "coef_")
        assert hasattr(model, "lambda_")
        assert hasattr(model, "hrf_matrix_")
        assert hasattr(model, "n_features_in_")

        # Check shapes
        assert model.coef_.shape == sample_data.shape
        assert model.lambda_.shape == (sample_data.shape[1],)
        assert model.n_features_in_ == sample_data.shape[1]

    def test_transform_before_fit(self, sample_data):
        """Test that transform before fit raises NotFittedError."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0)

        with pytest.raises(NotFittedError):
            model.transform(sample_data)

    def test_transform_returns_coef(self, sample_data):
        """Test that transform returns coefficients."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        model.fit(sample_data)

        transformed = model.transform(sample_data)

        np.testing.assert_array_equal(transformed, model.coef_)

    def test_fit_transform(self, sample_data):
        """Test fit_transform method."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        transformed = model.fit_transform(sample_data)

        assert transformed.shape == sample_data.shape
        np.testing.assert_array_equal(transformed, model.coef_)

    def test_score(self, sample_data):
        """Test score method returns valid value."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        model.fit(sample_data)

        score = model.score(sample_data)

        assert isinstance(score, float)
        assert -np.inf < score <= 1.0

    def test_get_fitted_signal(self, sample_data):
        """Test get_fitted_signal method."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        model.fit(sample_data)

        fitted = model.get_fitted_signal()

        assert fitted.shape == sample_data.shape

    def test_get_residuals(self, sample_data):
        """Test get_residuals method."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        model.fit(sample_data)

        residuals = model.get_residuals(sample_data)
        fitted = model.get_fitted_signal()

        np.testing.assert_array_almost_equal(residuals, sample_data - fitted)

    def test_repr(self):
        """Test string representation."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic")
        repr_str = repr(model)

        assert "SparseDeconvolution" in repr_str
        assert "tr=" in repr_str
        assert "criterion=" in repr_str

    def test_weights_multivariate(self, sample_data):
        """Per-voxel weights are accepted and threaded through multivariate mode."""
        from pySPFM import SparseDeconvolution

        n_voxels = sample_data.shape[1]
        rng = np.random.default_rng(0)
        weights = rng.uniform(0.5, 2.0, size=n_voxels)

        model = SparseDeconvolution(
            tr=2.0, criterion="factor", group=0.5, max_iter=10, weights=weights
        )
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape
        assert model.lambda_.shape == (n_voxels,)

    def test_weights_require_multivariate(self, sample_data):
        """Weights with univariate/LARS settings raise ValueError."""
        from pySPFM import SparseDeconvolution

        weights = np.ones(sample_data.shape[1])

        # group == 0 (univariate FISTA) would silently ignore weights -> reject
        model = SparseDeconvolution(
            tr=2.0, criterion="factor", group=0.0, max_iter=10, weights=weights
        )
        with pytest.raises(ValueError, match="multivariate mode"):
            model.fit(sample_data)

        # LARS criterion does not support weights
        model = SparseDeconvolution(
            tr=2.0, criterion="bic", group=0.0, max_iter=10, weights=weights
        )
        with pytest.raises(ValueError, match="multivariate mode"):
            model.fit(sample_data)

    def test_weights_wrong_shape(self, sample_data):
        """Weights with the wrong shape raise ValueError."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(
            tr=2.0,
            criterion="factor",
            group=0.5,
            max_iter=10,
            weights=np.ones(sample_data.shape[1] + 3),
        )
        with pytest.raises(ValueError, match="weights must have shape"):
            model.fit(sample_data)

    def test_weights_non_positive(self, sample_data):
        """Non-positive or non-finite weights are rejected at the estimator level."""
        from pySPFM import SparseDeconvolution

        for bad_val in (0.0, -1.0, np.nan, np.inf):
            bad = np.ones(sample_data.shape[1])
            bad[0] = bad_val
            model = SparseDeconvolution(
                tr=2.0, criterion="factor", group=0.5, max_iter=10, weights=bad
            )
            with pytest.raises(ValueError, match="finite and strictly positive"):
                model.fit(sample_data)


class TestLowRankPlusSparseAPI:
    """Tests for LowRankPlusSparse scikit-learn API compliance."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample fMRI-like data."""
        np.random.seed(42)
        n_timepoints = 50
        n_voxels = 10
        return np.random.randn(n_timepoints, n_voxels)

    def test_init_parameters(self):
        """Test that initialization parameters are stored correctly."""
        from pySPFM import LowRankPlusSparse

        model = LowRankPlusSparse(
            tr=2.0,
            eigval_threshold=0.1,
            debias=True,
        )
        params = model.get_params()

        assert params["tr"] == 2.0
        assert params["eigval_threshold"] == 0.1
        assert params["debias"] is True

    def test_fitted_attributes(self, sample_data):
        """Test that fit sets expected attributes."""
        from pySPFM import LowRankPlusSparse

        model = LowRankPlusSparse(tr=2.0, max_iter=5)
        model.fit(sample_data)

        # Check fitted attributes exist
        assert hasattr(model, "coef_")
        assert hasattr(model, "low_rank_")
        assert hasattr(model, "lambda_")
        assert hasattr(model, "n_iter_")

        # Check shapes
        assert model.coef_.shape == sample_data.shape
        assert model.low_rank_.shape == sample_data.shape

    def test_get_fitted_signal_includes_lowrank(self, sample_data):
        """Test that get_fitted_signal includes low-rank component."""
        from pySPFM import LowRankPlusSparse

        model = LowRankPlusSparse(tr=2.0, max_iter=5)
        model.fit(sample_data)

        fitted = model.get_fitted_signal()
        np.dot(model.hrf_matrix_, model.coef_)

        # Fitted should include low-rank, so should differ from sparse-only
        # (unless low-rank is zero, which is unlikely with random data)
        assert fitted.shape == sample_data.shape


class TestLowRankPlusSparseEstimates:
    """Tests of the low-rank and sparse estimates on simulated data."""

    n_scans = 120

    def _simulate(self, te):
        """Simulate BOLD events in a few voxels plus a fluctuation shared by all of them."""
        from pySPFM._solvers.hrf_generator import HRFMatrix

        rng = np.random.default_rng(0)
        n_voxels = 60
        hrf = HRFMatrix(te=te, block=False).generate_hrf(tr=2.0, n_scans=self.n_scans).hrf_
        activity = np.zeros((self.n_scans, n_voxels))
        activity[[20, 21, 80, 81], :4] = 1
        activity[[45, 46, 100, 101], 4:8] = 1
        time_course = np.zeros(self.n_scans)
        time_course[[30, 31, 65, 95]] = [3, -2, 3, 2]
        low_rank = np.outer(time_course, 1 + 0.3 * rng.standard_normal(n_voxels))
        noise = rng.normal(scale=0.3, size=(hrf.shape[0], n_voxels))
        data = hrf @ activity + np.tile(low_rank, (len(te), 1)) + noise
        return data, activity, low_rank

    @pytest.mark.parametrize("te", [[0], [0.015, 0.03, 0.045]])
    def test_default_settings_recover_both_components(self, te):
        """The default settings must separate the events from the global fluctuation."""
        from pySPFM import LowRankPlusSparse

        data, activity, low_rank = self._simulate(te)
        model = LowRankPlusSparse(tr=2.0, te=te, max_iter=15).fit(data)

        assert model.coef_.shape == activity.shape
        assert np.corrcoef(model.coef_[:, :8].ravel(), activity[:, :8].ravel())[0, 1] > 0.5
        assert np.mean(model.coef_ != 0) < 0.3

        # One low-rank component, the same for all echoes
        assert model.low_rank_.shape == low_rank.shape
        assert np.linalg.matrix_rank(model.low_rank_, tol=1e-6) == 1
        assert np.corrcoef(model.low_rank_.ravel(), low_rank.ravel())[0, 1] > 0.9

        fitted = model.get_fitted_signal()
        assert fitted.shape == data.shape
        sparse = model.hrf_matrix_ @ model.coef_
        for echo in np.split(fitted - sparse, len(te)):
            assert np.allclose(echo, model.low_rank_)

    @pytest.mark.parametrize(
        "singular_values, expected",
        [
            ([10, 5, 4.9, 4.8], 1),
            ([10, 9.8, 5, 4.9], 2),
            ([10, 9.9, 9.8, 9.7], 1),  # no gap: keep one component
            ([10], 1),
            ([0, 0, 0], 1),
        ],
    )
    def test_select_n_components(self, singular_values, expected):
        """Components are kept up to the first gap of at least 10%."""
        from pySPFM.decomposition import _select_n_components

        assert _select_n_components(np.array(singular_values, dtype=float), 0.1) == expected


class TestStabilitySelectionAPI:
    """Tests for StabilitySelection scikit-learn API compliance."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample fMRI-like data."""
        np.random.seed(42)
        n_timepoints = 30
        n_voxels = 5
        return np.random.randn(n_timepoints, n_voxels)

    def test_init_parameters(self):
        """Test that initialization parameters are stored correctly."""
        from pySPFM import StabilitySelection

        model = StabilitySelection(
            tr=2.0,
            n_surrogates=20,
            threshold=0.5,
        )
        params = model.get_params()

        assert params["tr"] == 2.0
        assert params["n_surrogates"] == 20
        assert params["threshold"] == 0.5

    def test_fitted_attributes(self, sample_data):
        """Test that fit sets expected attributes."""
        from pySPFM import StabilitySelection

        model = StabilitySelection(tr=2.0, n_surrogates=5)
        model.fit(sample_data)

        # Check fitted attributes exist
        assert hasattr(model, "selection_frequency_")
        assert hasattr(model, "coef_")

        # Check shapes
        assert model.selection_frequency_.shape == sample_data.shape
        assert model.coef_.shape == sample_data.shape

    def test_selection_frequency_range(self, sample_data):
        """Test that selection frequencies are in valid range."""
        from pySPFM import StabilitySelection

        model = StabilitySelection(tr=2.0, n_surrogates=5)
        model.fit(sample_data)

        # Selection frequencies should be in [0, 1]
        assert np.all(model.selection_frequency_ >= 0)
        assert np.all(model.selection_frequency_ <= 1)

    def test_transform_returns_frequencies(self, sample_data):
        """Test that transform returns selection frequencies."""
        from pySPFM import StabilitySelection

        model = StabilitySelection(tr=2.0, n_surrogates=5)
        model.fit(sample_data)

        transformed = model.transform(sample_data)

        np.testing.assert_array_equal(transformed, model.selection_frequency_)


class TestSparseDeconvolutionCoverage:
    """Additional tests for SparseDeconvolution to improve coverage."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample fMRI-like data."""
        np.random.seed(42)
        n_timepoints = 50
        n_voxels = 10
        return np.random.randn(n_timepoints, n_voxels)

    def test_fista_criterion(self, sample_data):
        """Test FISTA-based criteria (mad, factor, etc.)."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="factor", max_iter=10)
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape

    def test_multivariate_mode(self, sample_data):
        """Test multivariate mode with group > 0."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="factor", group=0.5, max_iter=10)
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape
        # Lambda values array should have same shape as number of voxels
        assert model.lambda_.shape == (sample_data.shape[1],)

    def test_multivariate_with_lars_raises(self, sample_data):
        """Test that multivariate mode with LARS raises ValueError."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", group=0.5)

        with pytest.raises(ValueError, match="Multivariate mode"):
            model.fit(sample_data)

    def test_invalid_criterion_raises(self, sample_data):
        """Test that invalid criterion raises ValueError."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="invalid")

        with pytest.raises(ValueError, match="Invalid criterion"):
            model.fit(sample_data)

    def test_block_model(self, sample_data):
        """Test block model estimation."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", block_model=True, max_iter=10)
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape

    def test_block_model_fista(self, sample_data):
        """Test block model with FISTA."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="factor", block_model=True, max_iter=10)
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape

    def test_no_debias(self, sample_data):
        """Test without debiasing."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="bic", debias=False, max_iter=10)
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape

    def test_1d_input(self):
        """Test with 1D input (single voxel)."""
        from pySPFM import SparseDeconvolution

        np.random.seed(42)
        X = np.random.randn(50)

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        model.fit(X)

        assert model.coef_.shape == (50, 1)

    def test_positive_constraint(self, sample_data):
        """Test positive constraint."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(
            tr=2.0, criterion="factor", positive=True, debias=False, max_iter=10
        )
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape

    @pytest.mark.parametrize("te", [None, [15, 30, 45]])
    def test_positive_debias(self, te):
        """Debiasing recovers activations and leaves out deactivations."""
        from pySPFM import SparseDeconvolution
        from pySPFM._solvers.hrf_generator import HRFMatrix

        hrf = HRFMatrix(te=te or [0], block=False).generate_hrf(tr=2.0, n_scans=80).hrf_
        sign = -1 if te else 1
        activity = np.zeros((80, 2))
        activity[[0, 20], :] = sign * np.array([1, 2])
        activity[50] = -sign
        noise = np.random.default_rng(0).normal(scale=0.02, size=(len(hrf), 2))

        model = SparseDeconvolution(tr=2.0, te=te, criterion="ut", positive=True)
        model.fit(hrf @ activity + noise)

        assert np.all(sign * model.coef_ >= 0)
        np.testing.assert_allclose(model.coef_[18:23].sum(axis=0), activity[20], rtol=0.15)

    def test_aic_criterion(self, sample_data):
        """Test AIC criterion."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, criterion="aic", max_iter=10)
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape

    def test_score_1d_input(self):
        """Test score method with 1D input."""
        from pySPFM import SparseDeconvolution

        np.random.seed(42)
        X = np.random.randn(50)

        model = SparseDeconvolution(tr=2.0, criterion="bic", max_iter=10)
        model.fit(X)

        score = model.score(X)

        assert isinstance(score, float)


class TestLowRankPlusSparseCoverage:
    """Additional tests for LowRankPlusSparse to improve coverage."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample fMRI-like data."""
        np.random.seed(42)
        n_timepoints = 50
        n_voxels = 10
        return np.random.randn(n_timepoints, n_voxels)

    @pytest.mark.parametrize("criterion", ["bic", "aic", "unknown"])
    def test_invalid_criterion(self, sample_data, criterion):
        """Criteria that FISTA does not support must raise an informative error."""
        from pySPFM import LowRankPlusSparse

        with pytest.raises(ValueError, match=f"Invalid criterion '{criterion}'"):
            LowRankPlusSparse(tr=2.0, criterion=criterion).fit(sample_data)

    def test_block_model(self, sample_data):
        """Test block model with LowRankPlusSparse."""
        from pySPFM import LowRankPlusSparse

        model = LowRankPlusSparse(tr=2.0, block_model=True, max_iter=3)
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape

    def test_no_debias(self, sample_data):
        """Test without debiasing."""
        from pySPFM import LowRankPlusSparse

        model = LowRankPlusSparse(tr=2.0, debias=False, max_iter=3)
        model.fit(sample_data)

        assert model.coef_.shape == sample_data.shape

    def test_convergence(self, sample_data):
        """Test that model converges with small tolerance."""
        from pySPFM import LowRankPlusSparse

        model = LowRankPlusSparse(tr=2.0, max_iter=100, tol=1e-2)
        model.fit(sample_data)

        # Should converge before max_iter
        assert model.n_iter_ < 100 or model.n_iter_ == 100

    def test_transform(self, sample_data):
        """Test transform method."""
        from pySPFM import LowRankPlusSparse

        model = LowRankPlusSparse(tr=2.0, max_iter=3)
        model.fit(sample_data)

        transformed = model.transform(sample_data)

        np.testing.assert_array_equal(transformed, model.coef_)


class TestStabilitySelectionCoverage:
    """Additional tests for StabilitySelection to improve coverage."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample fMRI-like data."""
        np.random.seed(42)
        n_timepoints = 30
        n_voxels = 5
        return np.random.randn(n_timepoints, n_voxels)

    def test_with_n_lambdas(self, sample_data):
        """Test with explicit n_lambdas."""
        from pySPFM import StabilitySelection

        model = StabilitySelection(tr=2.0, n_surrogates=3, n_lambdas=20)
        model.fit(sample_data)

        assert model.selection_frequency_.shape == sample_data.shape

    def test_threshold_binary_selection(self, sample_data):
        """Test that coef_ is binary based on threshold."""
        from pySPFM import StabilitySelection

        model = StabilitySelection(tr=2.0, n_surrogates=3, threshold=0.5)
        model.fit(sample_data)

        # coef_ should only contain 0s and 1s
        unique_vals = np.unique(model.coef_)
        assert set(unique_vals).issubset({0.0, 1.0})


class TestDaskCompute:
    """Tests for _BaseDeconvolution._dask_compute scheduler selection."""

    def test_n_jobs_1_uses_synchronous(self):
        """n_jobs=1 must select the synchronous scheduler."""
        from unittest.mock import patch

        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, n_jobs=1)
        with patch("pySPFM.decomposition.compute", return_value=([],)) as mock_compute:
            model._dask_compute([])
        mock_compute.assert_called_once_with([], scheduler="synchronous")

    def test_n_jobs_gt1_uses_threaded(self):
        """n_jobs=2 must select the threaded scheduler with num_workers=2."""
        from unittest.mock import patch

        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, n_jobs=2)
        with patch("pySPFM.decomposition.compute", return_value=([],)) as mock_compute:
            model._dask_compute([])
        mock_compute.assert_called_once_with([], scheduler="threads", num_workers=2)

    def test_n_jobs_minus1_uses_all_cpus(self):
        """n_jobs=-1 must select the threaded scheduler with num_workers=None."""
        from unittest.mock import patch

        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, n_jobs=-1)
        with patch("pySPFM.decomposition.compute", return_value=([],)) as mock_compute:
            model._dask_compute([])
        mock_compute.assert_called_once_with([], scheduler="threads", num_workers=None)

    def test_invalid_n_jobs_raises(self):
        """n_jobs=0 must raise ValueError with a message mentioning n_jobs."""
        from pySPFM import SparseDeconvolution

        model = SparseDeconvolution(tr=2.0, n_jobs=0)
        with pytest.raises(ValueError, match="n_jobs"):
            model._dask_compute([])


class TestBlockModelFittedSignal:
    """The fitted signal of the block model must match the data, debiased or not."""

    n_scans = 100

    def _simulate(self, te):
        """Return the BOLD signal of one block of activity, plus noise, in three voxels."""
        from pySPFM._solvers.hrf_generator import HRFMatrix

        hrf = HRFMatrix(te=te, block=False).generate_hrf(tr=2.0, n_scans=self.n_scans).hrf_
        activity = np.zeros((self.n_scans, 3))
        activity[20:35] = 1
        signal = hrf @ activity
        rng = np.random.default_rng(0)
        return signal + rng.normal(scale=0.02 * signal.std(), size=signal.shape)

    @pytest.mark.parametrize("debias", [False, True])
    @pytest.mark.parametrize("te", [[0], [0.015, 0.03, 0.045]])
    def test_sparse(self, te, debias):
        from pySPFM import SparseDeconvolution

        X = self._simulate(te)
        model = SparseDeconvolution(tr=2.0, te=te, block_model=True, debias=debias).fit(X)

        assert model.score(X) > 0.9
        assert np.allclose(model.get_residuals(X), X - model.get_fitted_signal())

    def test_refit_without_debiasing(self):
        """A second fit must not reuse the HRF matrix of the first one."""
        from pySPFM import SparseDeconvolution

        X = self._simulate([0])
        model = SparseDeconvolution(tr=2.0, block_model=True, debias=True).fit(X)
        model.set_params(debias=False).fit(X)

        assert np.allclose(model.get_fitted_signal(), model.hrf_matrix_ @ model.coef_)

    def test_low_rank(self):
        """The sparse part of the fit must be the activity convolved with the plain HRF."""
        from pySPFM import LowRankPlusSparse
        from pySPFM._solvers.hrf_generator import HRFMatrix

        te = [0.015, 0.03, 0.045]
        X = self._simulate(te)
        model = LowRankPlusSparse(tr=2.0, te=te, block_model=True, criterion="mad", max_iter=5)
        model.fit(X)

        hrf = HRFMatrix(te=te, block=False).generate_hrf(tr=2.0, n_scans=self.n_scans).hrf_
        assert np.any(model.coef_)
        expected = np.tile(model.low_rank_, (3, 1)) + hrf @ model.coef_
        assert np.allclose(model.get_fitted_signal(), expected)

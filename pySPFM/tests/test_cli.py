"""Tests for pySPFM CLI to improve coverage."""

import os
import tempfile

import nibabel as nib
import numpy as np
import pytest


class TestCLIParser:
    """Tests for CLI argument parser."""

    def test_get_parser(self):
        """Test that parser is created correctly."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()

        assert parser is not None
        assert parser.prog == "pySPFM"

    def test_parser_version(self, capsys):
        """Test version argument."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()

        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--version"])

        assert exc_info.value.code == 0

    def test_sparse_subcommand_args(self):
        """Test sparse subcommand argument parsing."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()
        args = parser.parse_args(
            [
                "sparse",
                "-i",
                "data.nii.gz",
                "-m",
                "mask.nii.gz",
                "-o",
                "output",
                "--tr",
                "2.0",
                "--criterion",
                "bic",
            ]
        )

        assert args.command == "sparse"
        assert args.data == ["data.nii.gz"]
        assert args.mask == "mask.nii.gz"
        assert args.out_prefix == "output"
        assert args.tr == 2.0
        assert args.criterion == "bic"

    def test_stability_subcommand_args(self):
        """Test stability subcommand argument parsing."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()
        args = parser.parse_args(
            [
                "stability",
                "-i",
                "data.nii.gz",
                "-m",
                "mask.nii.gz",
                "-o",
                "output",
                "--tr",
                "2.0",
                "--n-surrogates",
                "30",
            ]
        )

        assert args.command == "stability"
        assert args.n_surrogates == 30

    def test_lowrank_subcommand_args(self):
        """Test lowrank subcommand argument parsing."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()
        args = parser.parse_args(
            [
                "lowrank",
                "-i",
                "data.nii.gz",
                "-m",
                "mask.nii.gz",
                "-o",
                "output",
                "--tr",
                "2.0",
                "--eigval-threshold",
                "0.2",
            ]
        )

        assert args.command == "lowrank"
        assert args.eigval_threshold == 0.2

    def test_optional_args_defaults(self):
        """Test default values for optional arguments."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()
        args = parser.parse_args(
            [
                "sparse",
                "-i",
                "data.nii.gz",
                "-m",
                "mask.nii.gz",
                "-o",
                "output",
                "--tr",
                "2.0",
            ]
        )

        assert args.out_dir == "."
        assert args.n_jobs == 1
        assert args.criterion == "bic"
        assert args.max_iter == 400
        assert args.tol == 1e-6
        assert args.group == 0.0


class TestCLIHelpers:
    """Tests for CLI helper functions."""

    def test_save_call_script(self):
        """Test _save_call_script function."""
        from pySPFM.cli.run import _save_call_script

        with tempfile.TemporaryDirectory() as tmpdir:
            argv = ["pySPFM", "sparse", "-i", "data.nii.gz"]
            _save_call_script(tmpdir, argv)

            call_file = os.path.join(tmpdir, "call.sh")
            assert os.path.exists(call_file)

            with open(call_file) as f:
                content = f.read()
                assert "#!/bin/bash" in content
                assert "pySPFM sparse -i data.nii.gz" in content

    def test_compute_mad(self):
        """Test _compute_mad function."""
        from pySPFM.cli.run import _compute_mad

        np.random.seed(42)
        n_timepoints = 50
        n_voxels = 10

        # Create simple test data
        hrf_matrix = np.eye(n_timepoints)
        coef = np.random.randn(n_timepoints, n_voxels)
        y = np.dot(hrf_matrix, coef) + np.random.randn(n_timepoints, n_voxels) * 0.1

        mad = _compute_mad(y, np.dot(hrf_matrix, coef))

        assert mad.shape == (n_voxels,)
        assert np.all(mad >= 0)


class TestCLIWorkflows:
    """Run the workflows on small synthetic images."""

    n_scans = 40
    shape = (2, 2, 1)
    te = [15.0, 30.0, 45.0]

    @pytest.fixture
    def echo_files(self, tmp_path):
        """Write one image per echo, plus a mask, and return the data they contain."""
        from pySPFM._solvers.hrf_generator import HRFMatrix

        hrf = HRFMatrix(te=[te / 1000 for te in self.te])
        hrf.generate_hrf(tr=2.0, n_scans=self.n_scans)
        activity = np.zeros((self.n_scans, 4))
        activity[10:13] = 1
        signal = hrf.hrf_ @ activity
        noise = np.random.default_rng(0).normal(scale=0.1 * signal.std(), size=signal.shape)
        data = (signal + noise).astype(np.float32)

        data_files = []
        for echo, echo_data in enumerate(np.split(data, len(self.te))):
            data_files.append(str(tmp_path / f"echo-{echo + 1}.nii.gz"))
            img = nib.Nifti1Image(echo_data.T.reshape(*self.shape, -1), np.eye(4))
            img.to_filename(data_files[-1])
        mask_file = str(tmp_path / "mask.nii.gz")
        nib.Nifti1Image(np.ones(self.shape, dtype=np.uint8), np.eye(4)).to_filename(mask_file)

        return data_files, mask_file, data

    def _load(self, path):
        return nib.load(path).get_fdata().reshape(4, -1).T

    def test_sparse_bids_multi_echo(self, echo_files, tmp_path):
        """The BIDS outputs of multi-echo data must use the HRF of each echo."""
        from pySPFM.cli.run import main

        data_files, mask_file, data = echo_files
        out_dir = tmp_path / "out"
        argv = ["pySPFM", "sparse", "-i", *data_files, "-m", mask_file, "-o", "sub-01"]
        argv += ["-d", str(out_dir), "--tr", "2.0", "-te", *map(str, self.te), "--bids"]
        main(argv)

        for echo, echo_data in enumerate(np.split(data, len(self.te)), start=1):
            denoised = self._load(out_dir / f"sub-01_echo-{echo}_desc-denoised_bold.nii.gz")
            mad = self._load(out_dir / f"sub-01_desc-echo-{echo}_MAD.nii.gz")
            residuals = echo_data - denoised
            expected = 1.4826 * np.median(np.abs(residuals - np.median(residuals, axis=0)), axis=0)

            assert denoised.shape == (self.n_scans, 4)
            assert np.allclose(mad, expected, rtol=1e-3)
        assert (out_dir / "dataset_description.json").exists()

    @pytest.mark.parametrize("debias", [False, True])
    def test_sparse_block_denoised(self, echo_files, tmp_path, debias):
        """The denoised BOLD of the block model must match the data, debiased or not."""
        from pySPFM.cli.run import main

        data_files, mask_file, data = echo_files
        argv = ["pySPFM", "sparse", "-i", data_files[0], "-m", mask_file, "-o", "sub-01"]
        argv += ["-d", str(tmp_path), "--tr", "2.0", "--block"]
        main([*argv, "--debias"] if debias else argv)

        residuals = data[: self.n_scans] - self._load(
            tmp_path / "sub-01_pySPFM_denoised_bold.nii.gz"
        )
        assert np.sum(residuals**2) < 0.1 * np.sum(data[: self.n_scans] ** 2)

        expected = 1.4826 * np.median(np.abs(residuals - np.median(residuals, axis=0)), axis=0)
        mad = self._load(tmp_path / "sub-01_pySPFM_MAD.nii.gz")
        assert np.allclose(mad, expected, rtol=1e-3)

    def test_auc_to_estimates_block(self, echo_files, tmp_path):
        """The block model of auc_to_estimates must recover the activity-inducing signal."""
        from pySPFM._solvers.hrf_generator import HRFMatrix
        from pySPFM.cli.auc_to_estimates import auc_to_estimates

        _, mask_file, _ = echo_files
        activity = np.zeros((self.n_scans, 4))
        activity[10:13] = 1
        hrf = HRFMatrix(te=[0], block=False).generate_hrf(tr=2.0, n_scans=self.n_scans).hrf_
        data = (hrf @ activity).astype(np.float32)
        data_file = str(tmp_path / "data.nii.gz")
        nib.Nifti1Image(data.T.reshape(*self.shape, -1), np.eye(4)).to_filename(data_file)
        auc = np.zeros((self.n_scans, 4), dtype=np.float32)
        auc[[10, 13]] = 1  # Start and end of the simulated block
        auc_file = str(tmp_path / "auc.nii.gz")
        nib.Nifti1Image(auc.T.reshape(*self.shape, -1), np.eye(4)).to_filename(auc_file)

        auc_to_estimates(
            data_fn=[data_file],
            auc_fn=auc_file,
            mask_fn=[mask_file],
            output_filename="sub-01",
            tr=2.0,
            thr=0,
            out_dir=str(tmp_path),
            te=[0],
            block_model=True,
            n_jobs=1,
            quiet=True,
        )

        for output, expected in (("activityInducing", activity), ("denoised_bold", data)):
            values = self._load(tmp_path / f"sub-01_pySPFM_{output}.nii.gz")
            assert np.allclose(values, expected, atol=1e-3)

    def test_lowrank_default_criterion(self, echo_files, tmp_path):
        """The lowrank command must run without choosing a criterion."""
        from pySPFM.cli.run import main

        data_files, mask_file, _ = echo_files
        out_dir = tmp_path / "out"
        argv = ["pySPFM", "lowrank", "-i", data_files[0], "-m", mask_file, "-o", "sub-01"]
        argv += ["-d", str(out_dir), "--tr", "2.0", "--max-iter", "3"]
        main(argv)

        for output in ("sparse", "lowrank"):
            values = self._load(out_dir / f"sub-01_pySPFM_{output}.nii.gz")
            assert values.shape == (self.n_scans, 4)
            assert np.all(np.isfinite(values))

    @pytest.mark.parametrize("bids", [False, True])
    @pytest.mark.parametrize("debias", [False, True])
    @pytest.mark.parametrize("n_echoes", [1, 3])
    def test_sparse_block_outputs(self, echo_files, tmp_path, n_echoes, debias, bids):
        """The activity-inducing file must hold blocks, and the innovation file their edges."""
        from pySPFM._solvers.hrf_generator import HRFMatrix
        from pySPFM.cli.run import main

        te = [te / 1000 for te in self.te] if n_echoes == 3 else [0]
        activity = np.zeros((self.n_scans, 4))
        activity[10:20] = 1
        hrf = HRFMatrix(te=te, block=False).generate_hrf(tr=2.0, n_scans=self.n_scans).hrf_
        data = (hrf @ activity).astype(np.float32)

        _, mask_file, _ = echo_files
        data_files = []
        for echo, echo_data in enumerate(np.split(data, n_echoes)):
            data_files.append(str(tmp_path / f"block-{echo + 1}.nii.gz"))
            img = nib.Nifti1Image(echo_data.T.reshape(*self.shape, -1), np.eye(4))
            img.to_filename(data_files[-1])

        argv = ["pySPFM", "sparse", "-i", *data_files, "-m", mask_file, "-o", "sub-01"]
        argv += ["-d", str(tmp_path), "--tr", "2.0", "--block"]
        argv += ["-te", *map(str, self.te)] if n_echoes == 3 else []
        argv += ["--debias"] if debias else []
        argv += ["--bids"] if bids else []
        main(argv)

        stem = "sub-01_desc-" if bids else "sub-01_pySPFM_"
        estimate = self._load(tmp_path / f"{stem}activityInducing.nii.gz")
        innovation = self._load(tmp_path / f"{stem}innovation.nii.gz")
        assert np.allclose(estimate, activity, atol=0.1)
        assert np.allclose(innovation, np.diff(estimate, axis=0, prepend=0), atol=1e-5)

    @pytest.mark.parametrize("bids", [False, True])
    @pytest.mark.parametrize("debias", [False, True])
    def test_lowrank_block_outputs(self, echo_files, tmp_path, debias, bids):
        """The sparse file must explain the data that the low-rank component leaves."""
        from pySPFM import LowRankPlusSparse
        from pySPFM._solvers.hrf_generator import HRFMatrix
        from pySPFM.cli.run import main

        data_files, mask_file, data = echo_files
        te = [str(te) for te in self.te]
        argv = ["pySPFM", "lowrank", "-i", *data_files, "-m", mask_file, "-o", "sub-01"]
        argv += ["-d", str(tmp_path), "--tr", "2.0", "--max-iter", "3", "--block", "-te", *te]
        argv += ["--debias"] if debias else []
        argv += ["--bids"] if bids else []
        main(argv)

        stem = "sub-01_desc-" if bids else "sub-01_pySPFM_"
        sparse = self._load(tmp_path / f"{stem}sparse.nii.gz")
        innovation = self._load(tmp_path / f"{stem}innovation.nii.gz")
        assert np.any(sparse)
        assert np.allclose(
            innovation, np.diff(sparse, axis=0, prepend=0), atol=1e-4 * np.abs(sparse).max()
        )

        model = LowRankPlusSparse(
            tr=2.0, te=self.te, max_iter=3, min_iter=50, block_model=True, debias=debias
        ).fit(data)
        if debias:
            expected = model.coef_
            actual = sparse
        else:
            hrf = HRFMatrix(te=[te / 1000 for te in self.te], block=False)
            actual = hrf.generate_hrf(tr=2.0, n_scans=self.n_scans).hrf_ @ sparse
            expected = model.hrf_matrix_ @ model.coef_
        assert np.allclose(actual, expected, atol=1e-3 * np.abs(expected).max())

    def test_lowrank_multi_echo(self, echo_files, tmp_path):
        """The lowrank command must read all echoes and write one low-rank file for them."""
        from pySPFM import LowRankPlusSparse
        from pySPFM.cli.run import main

        data_files, mask_file, data = echo_files
        out_dir = tmp_path / "out"
        te = [str(te) for te in self.te]
        argv = ["pySPFM", "lowrank", "-i", *data_files, "-m", mask_file, "-o", "sub-01"]
        argv += ["-d", str(out_dir), "--tr", "2.0", "--max-iter", "3", "--bids"]
        main([*argv, "-te", *te])

        model = LowRankPlusSparse(tr=2.0, te=self.te, max_iter=3, min_iter=50, debias=False)
        model.fit(data)
        for output, expected in (("sparse", model.coef_), ("lowrank", model.low_rank_)):
            values = self._load(out_dir / f"sub-01_desc-{output}.nii.gz")
            assert values.shape == (self.n_scans, 4)
            assert np.allclose(values, expected, rtol=1e-3, atol=1e-3 * np.abs(expected).max())

        with pytest.raises(ValueError, match="one echo time per input file"):
            main([*argv, "-te", *te[:2]])

    def test_lowrank_criteria(self, capsys):
        """The lowrank command must match the estimator and reject the LARS criteria."""
        from pySPFM import LowRankPlusSparse
        from pySPFM.cli.run import _get_parser

        argv = ["lowrank", "-i", "data.nii.gz", "-m", "mask.nii.gz", "-o", "out", "--tr", "2.0"]
        args = _get_parser().parse_args(argv)
        assert args.criterion == LowRankPlusSparse(tr=2.0).criterion

        with pytest.raises(SystemExit):
            _get_parser().parse_args([*argv, "--criterion", "bic"])
        assert "invalid choice: 'bic'" in capsys.readouterr().err


class TestSparseOutputsPerEcho:
    """Each echo has its own denoised BOLD and MAD files, with and without --bids."""

    n_scans = 30

    @pytest.mark.parametrize("bids", [False, True])
    def test_files_per_echo(self, tmp_path, bids):
        from pySPFM import SparseDeconvolution
        from pySPFM.cli.run import _compute_mad, main

        data = np.random.default_rng(0).normal(size=(3, self.n_scans, 4)).astype(np.float32)
        files = [str(tmp_path / f"echo{i + 1}.nii.gz") for i in range(3)]
        for echo, path in zip(data, files, strict=True):
            nib.Nifti1Image(echo.T.reshape(2, 2, 1, -1), np.eye(4)).to_filename(path)
        mask = str(tmp_path / "mask.nii.gz")
        nib.Nifti1Image(np.ones((2, 2, 1), np.uint8), np.eye(4)).to_filename(mask)

        out = tmp_path / "out"
        argv = ["pySPFM", "sparse", "-i", *files, "-m", mask, "-o", "x", "-d", str(out)]
        argv += ["--tr", "2", "-te", "15", "30", "45", "--criterion", "mad", "--debias"]
        main(argv + (["--bids"] if bids else []))

        stacked = np.vstack(data)
        model = SparseDeconvolution(tr=2.0, te=[15, 30, 45], criterion="mad").fit(stacked)
        fitted = np.split(model.get_fitted_signal(), 3)
        for i in range(3):
            if bids:
                names = f"x_echo-{i + 1}_desc-denoised_bold", f"x_desc-echo-{i + 1}_MAD"
            else:
                names = f"x_echo-{i + 1}_pySPFM_denoised_bold", f"x_echo-{i + 1}_pySPFM_MAD"
            denoised, mad = (
                nib.load(out / f"{name}.nii.gz").get_fdata().reshape(4, -1).T for name in names
            )
            np.testing.assert_allclose(denoised, fitted[i], atol=1e-3)
            np.testing.assert_allclose(mad[0], _compute_mad(data[i], fitted[i]), atol=1e-3)
        assert len(list(out.glob("*denoised_bold*"))) == len(list(out.glob("*MAD*"))) == 3


class TestSilentErrors:
    """Options and inputs that used to be ignored without an error."""

    n_scans = 40

    @pytest.fixture
    def files(self, tmp_path):
        """Write three echoes, a mask, a second mask and an AUC map of four voxels."""
        rng = np.random.default_rng(0)
        paths = {"echoes": [str(tmp_path / f"echo{i}.nii.gz") for i in range(3)]}
        data = rng.normal(size=(4, 1, 1, self.n_scans)).astype(np.float32)
        for path in paths["echoes"]:
            nib.Nifti1Image(data, np.eye(4)).to_filename(path)
        for name in ("mask", "roi"):
            paths[name] = str(tmp_path / f"{name}.nii.gz")
            nib.Nifti1Image(np.ones((4, 1, 1), np.uint8), np.eye(4)).to_filename(paths[name])
        auc = rng.uniform(0.05, 0.2, size=data.shape).astype(np.float32)
        auc[..., [10, 11, 12, 25]] = 0.6
        paths["auc"] = str(tmp_path / "auc.nii.gz")
        nib.Nifti1Image(auc, np.eye(4)).to_filename(paths["auc"])
        return paths

    def _estimates(self, files, out_dir, **kwargs):
        from pySPFM.cli import auc_to_estimates as module

        args = {"data_fn": files["echoes"][:1], "mask_fn": [files["mask"]], "thr": 0.3}
        module.auc_to_estimates(
            auc_fn=files["auc"],
            output_filename="out",
            tr=2.0,
            out_dir=str(out_dir),
            use_bids=True,
            **{**args, **kwargs},
        )
        return [
            nib.load(out_dir / f"out_desc-{name}.nii.gz").get_fdata()[:, 0, 0].T
            for name in ("aucThresholded", "activityInducing", "denoised_bold")
        ]

    def test_threshold_value_ignores_second_mask(self, files, tmp_path):
        one, *_ = self._estimates(files, tmp_path / "one")
        two, *_ = self._estimates(files, tmp_path / "two", mask_fn=[files["mask"], files["roi"]])
        assert np.count_nonzero(one) == 16
        np.testing.assert_array_equal(one, two)

    def test_group_denoised_matches_estimates(self, files, tmp_path):
        from pySPFM._solvers.hrf_generator import HRFMatrix

        _, activity, denoised = self._estimates(files, tmp_path / "out", group=True)
        hrf = HRFMatrix(te=[0], block=False).generate_hrf(tr=2.0, n_scans=self.n_scans).hrf_
        np.testing.assert_allclose(denoised, hrf @ activity, atol=1e-5)

    def test_auc_to_estimates_needs_echo_times(self, files, tmp_path):
        with pytest.raises(ValueError, match="one echo time per input file"):
            self._estimates(files, tmp_path / "out", data_fn=files["echoes"])

    def _run(self, command, inputs, files, out_dir, *extra):
        from pySPFM.cli.run import main

        argv = ["pySPFM", command, "-i", *inputs, "-m", files["mask"], "-o", "out"]
        main([*argv, "-d", str(out_dir), "--tr", "2.0", "--criterion", "mad", *extra])

    def test_sparse_needs_echo_times(self, files, tmp_path):
        with pytest.raises(ValueError, match="one echo time per input file"):
            self._run("sparse", files["echoes"], files, tmp_path / "out")

    def test_lowrank_pcg(self, files, tmp_path):
        from pySPFM import LowRankPlusSparse

        inputs = files["echoes"][:1]
        data = nib.load(inputs[0]).get_fdata()[:, 0, 0].T
        lambdas = []
        for pcg in (0.2, 0.6):
            out = tmp_path / str(pcg)
            extra = ("--criterion", "pcg", "--pcg", str(pcg), "--bids")
            self._run("lowrank", inputs, files, out, *extra)
            lambdas.append(nib.load(out / "out_desc-stat-lambda_statmap.nii.gz").get_fdata())
            model = LowRankPlusSparse(
                tr=2.0, criterion="pcg", pcg=pcg, debias=False, max_iter=400, min_iter=50
            ).fit(data)
            np.testing.assert_allclose(lambdas[-1].ravel(), model.lambda_, rtol=1e-3)
        assert not np.allclose(*lambdas)

    def test_lowrank_regressors(self, files, tmp_path):
        from pySPFM import LowRankPlusSparse
        from pySPFM.cli._preprocessing import remove_regressors

        regressors = np.random.default_rng(1).normal(size=(self.n_scans, 2))
        path = str(tmp_path / "regressors.txt")
        np.savetxt(path, regressors)
        inputs = files["echoes"][:1]
        self._run("lowrank", inputs, files, tmp_path / "out", "--regressors", path, "--bids")

        data = nib.load(inputs[0]).get_fdata()[:, 0, 0].T
        model = LowRankPlusSparse(
            tr=2.0, criterion="mad", debias=False, max_iter=400, min_iter=50
        ).fit(remove_regressors(data, regressors, self.n_scans))
        low_rank = nib.load(tmp_path / "out" / "out_desc-lowrank.nii.gz").get_fdata()[:, 0, 0].T
        np.testing.assert_allclose(low_rank, model.low_rank_, atol=1e-3)


class TestMainNoCommand:
    """Test main function without command."""

    def test_main_no_command(self, capsys):
        """Test that main prints help when no command given."""
        from pySPFM.cli.run import main

        with pytest.raises(SystemExit) as exc_info:
            main(["pySPFM"])

        assert exc_info.value.code == 0

    def test_main_help(self, capsys):
        """Test that main prints help with --help."""
        from pySPFM.cli.run import main

        with pytest.raises(SystemExit) as exc_info:
            main(["pySPFM", "--help"])

        assert exc_info.value.code == 0


class TestCLIMultiEchoArgs:
    """Tests for multi-echo CLI arguments."""

    def test_multi_echo_data_args(self):
        """Test parsing multiple input files for multi-echo."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()
        args = parser.parse_args(
            [
                "sparse",
                "-i",
                "echo1.nii.gz",
                "echo2.nii.gz",
                "echo3.nii.gz",
                "-m",
                "mask.nii.gz",
                "-o",
                "output",
                "--tr",
                "2.0",
                "-te",
                "14.5",
                "29.0",
                "43.5",
            ]
        )

        assert len(args.data) == 3
        assert args.te == [14.5, 29.0, 43.5]

    def test_regressors_arg(self):
        """Test regressors argument parsing."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()
        args = parser.parse_args(
            [
                "sparse",
                "-i",
                "data.nii.gz",
                "-m",
                "mask.nii.gz",
                "-o",
                "output",
                "--tr",
                "2.0",
                "--regressors",
                "confounds.txt",
            ]
        )

        assert args.regressors == "confounds.txt"

    def test_bids_flag(self):
        """Test BIDS naming flag."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()
        args = parser.parse_args(
            [
                "sparse",
                "-i",
                "data.nii.gz",
                "-m",
                "mask.nii.gz",
                "-o",
                "output",
                "--tr",
                "2.0",
                "--bids",
            ]
        )

        assert args.use_bids is True

    def test_block_model_flag(self):
        """Test block model flag."""
        from pySPFM.cli.run import _get_parser

        parser = _get_parser()
        args = parser.parse_args(
            [
                "sparse",
                "-i",
                "data.nii.gz",
                "-m",
                "mask.nii.gz",
                "-o",
                "output",
                "--tr",
                "2.0",
                "--block",
            ]
        )

        assert args.block_model is True


class TestCLIMultiEchoInput:
    """The stability command reads every input file."""

    n_scans = 30
    te = ["14.5", "38.5", "62.5"]

    def _write_echoes(self, path, data):
        """Write a mask and one file per echo from (n_echoes, n_scans) data of one voxel."""
        mask = str(path / "mask.nii.gz")
        nib.Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)).to_filename(mask)
        files = []
        for echo_idx, echo in enumerate(data):
            files.append(str(path / f"echo{echo_idx + 1}.nii.gz"))
            img = nib.Nifti1Image(echo.reshape(1, 1, 1, -1).astype(np.float32), np.eye(4))
            img.to_filename(files[-1])
        return files, mask

    def _run(self, path, data, te):
        from pySPFM.cli.run import main

        path.mkdir()
        files, mask = self._write_echoes(path, data)
        argv = ["pySPFM", "stability", "-i", *files, "-m", mask, "-o", "out", "-d", str(path)]
        argv += ["--tr", "2.0", "-te", *te, "--n-surrogates", "5", "--bids"]
        np.random.seed(0)
        main(argv)
        return path

    def test_later_echoes_change_the_auc(self, tmp_path):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(3, self.n_scans))
        changed = data.copy()
        changed[1:] = rng.normal(scale=5, size=(2, self.n_scans))

        aucs = []
        for name, echoes in (("a", data), ("b", changed)):
            out_dir = self._run(tmp_path / name, echoes, te=self.te)
            aucs.append(nib.load(out_dir / "out_desc-AUC.nii.gz").get_fdata())

        assert aucs[0].shape == (1, 1, 1, self.n_scans)
        assert not np.allclose(aucs[0], aucs[1])

    def test_one_echo_time_per_file(self, tmp_path):
        data = np.zeros((3, self.n_scans))
        with pytest.raises(ValueError, match="one echo time per input file"):
            self._run(tmp_path / "a", data, te=self.te[:2])

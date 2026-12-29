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

        mad = _compute_mad(y, hrf_matrix, coef)

        assert mad.shape == (n_voxels,)
        assert np.all(mad >= 0)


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
    """The stability and lowrank commands read every input file."""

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

    def _run(self, path, command, data, extra, te=None, bids=True):
        from pySPFM.cli.run import main

        path.mkdir()
        files, mask = self._write_echoes(path, data)
        argv = ["pySPFM", command, "-i", *files, "-m", mask, "-o", "out", "-d", str(path)]
        argv += ["--tr", "2.0", *extra]
        if te is not None:
            argv += ["-te", *te]
        if bids:
            argv.append("--bids")
        np.random.seed(0)
        main(argv)
        return path

    @pytest.mark.parametrize(
        "command, extra, output",
        [
            ("stability", ["--n-surrogates", "5"], "out_desc-AUC.nii.gz"),
            ("lowrank", ["--criterion", "mad"], "out_desc-sparse.nii.gz"),
        ],
    )
    def test_later_echoes_change_the_output(self, tmp_path, command, extra, output):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(3, self.n_scans))
        changed = data.copy()
        changed[1:] = rng.normal(scale=5, size=(2, self.n_scans))

        results = []
        for name, echoes in (("a", data), ("b", changed)):
            out_dir = self._run(tmp_path / name, command, echoes, extra, te=self.te)
            results.append(nib.load(out_dir / output).get_fdata())

        assert results[0].shape == (1, 1, 1, self.n_scans)
        assert not np.allclose(results[0], results[1])

    @pytest.mark.parametrize(
        "bids, pattern",
        [(True, "out{}_desc-lowrank.nii.gz"), (False, "out_pySPFM{}_lowrank.nii.gz")],
    )
    def test_lowrank_saves_one_low_rank_file_per_echo(self, tmp_path, bids, pattern):
        data = np.random.default_rng(0).normal(size=(3, self.n_scans))
        extra = ["--criterion", "mad"]

        out_dir = self._run(tmp_path / "me", "lowrank", data, extra, te=self.te, bids=bids)
        for echo in ("_echo-1", "_echo-2", "_echo-3"):
            img = nib.load(out_dir / pattern.format(echo))
            assert img.shape == (1, 1, 1, self.n_scans)

        out_dir = self._run(tmp_path / "se", "lowrank", data[:1], extra, bids=bids)
        assert nib.load(out_dir / pattern.format("")).shape == (1, 1, 1, self.n_scans)

    @pytest.mark.parametrize("command", ["stability", "lowrank"])
    def test_one_echo_time_per_file(self, tmp_path, command):
        data = np.zeros((3, self.n_scans))
        with pytest.raises(ValueError, match="one echo time per input file"):
            self._run(tmp_path / "a", command, data, [], te=self.te[:2])

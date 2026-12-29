import json
import os.path as op

import nibabel as nib
import numpy as np
import pytest
from nilearn.maskers import NiftiMasker

from pySPFM import io


def test_read_data(nih_five_echo_1, mask_five_echo):
    data, masker = io.read_data(nih_five_echo_1, mask_five_echo)
    assert data.shape == (75, 4)
    assert masker.mask_img.shape == (41, 52, 28)


def test_write_data(nih_five_echo_1, mask_five_echo, testpath):
    orig_img = nib.load(nih_five_echo_1)
    dummy_data = np.ones((75, 4))
    out_name = op.join(testpath, "test_write_data.nii.gz")

    masker = NiftiMasker(mask_img=mask_five_echo, standardize=False)
    masker.fit()

    io.write_data(dummy_data, out_name, masker, orig_img, "test_write_data")

    # Check that the file was created
    assert op.exists(out_name)


def test_write_data_with_bids(nih_five_echo_1, mask_five_echo, testpath):
    """Test write_data with BIDS format (skips AFNI header update)."""
    orig_img = nib.load(nih_five_echo_1)
    dummy_data = np.ones((75, 4))
    out_name = op.join(testpath, "test_write_data_bids.nii.gz")

    masker = NiftiMasker(mask_img=mask_five_echo, standardize=False)
    masker.fit()

    io.write_data(dummy_data, out_name, masker, orig_img, "test_command", use_bids=True)

    assert op.exists(out_name)


def test_write_data_with_string_path(nih_five_echo_1, mask_five_echo, testpath):
    """Test write_data when orig_img is a string path."""
    dummy_data = np.ones((75, 4))
    out_name = op.join(testpath, "test_write_data_str.nii.gz")

    masker = NiftiMasker(mask_img=mask_five_echo, standardize=False)
    masker.fit()

    # Pass string path instead of nibabel image
    io.write_data(dummy_data, out_name, masker, nih_five_echo_1, "test_command", use_bids=True)

    assert op.exists(out_name)


def test_write_data_with_txt_string_path(testpath):
    """Test write_data when orig_img is a txt file path."""
    # Create a txt data file
    txt_path = op.join(testpath, "orig_data.txt")
    data = np.random.randn(50, 10)
    np.savetxt(txt_path, data)

    # Load the txt file to create masker
    data_img, mask_img = io.txt_to_nifti(txt_path)

    masker = NiftiMasker(mask_img=mask_img, standardize=False)
    masker.fit()

    dummy_data = np.ones((50, 10))
    out_name = op.join(testpath, "test_write_data_txt_orig.nii.gz")

    # Pass txt file path as orig_img
    io.write_data(dummy_data, out_name, masker, txt_path, "test_command", use_bids=True)

    assert op.exists(out_name)


def test_txt_to_nifti_txt(testpath):
    """Test txt_to_nifti with .txt file."""
    # Create a simple txt file with space delimiter
    txt_path = op.join(testpath, "test_data.txt")
    data = np.random.randn(50, 10)  # 50 timepoints, 10 voxels
    np.savetxt(txt_path, data, delimiter=" ")

    data_img, mask_img = io.txt_to_nifti(txt_path)

    # Data should be 4D
    assert data_img.ndim == 4
    # Shape should be (1, 1, n_voxels, n_timepoints)
    assert data_img.shape[-1] == 50  # timepoints last dimension


def test_txt_to_nifti_csv(testpath):
    """Test txt_to_nifti with .csv file."""
    csv_path = op.join(testpath, "test_data.csv")
    data = np.random.randn(50, 10)
    np.savetxt(csv_path, data, delimiter=",")

    data_img, mask_img = io.txt_to_nifti(csv_path)
    assert data_img.ndim == 4


def test_txt_to_nifti_tsv(testpath):
    """Test txt_to_nifti with .tsv file."""
    tsv_path = op.join(testpath, "test_data.tsv")
    data = np.random.randn(50, 10)
    np.savetxt(tsv_path, data, delimiter="\t")

    data_img, mask_img = io.txt_to_nifti(tsv_path)
    assert data_img.ndim == 4


def test_txt_to_nifti_unknown_extension(testpath):
    """Test txt_to_nifti with unknown file extension (uses None delimiter)."""
    # Create a file with unknown extension but space-separated data
    unknown_path = op.join(testpath, "test_data.dat")
    data = np.random.randn(50, 10)
    np.savetxt(unknown_path, data)  # Default is space separator

    data_img, mask_img = io.txt_to_nifti(unknown_path)
    assert data_img.ndim == 4


def test_read_data_with_txt(testpath):
    """Test read_data with txt file input."""
    # Create txt file
    txt_path = op.join(testpath, "test_read.txt")
    data = np.random.randn(50, 10)
    np.savetxt(txt_path, data, delimiter=" ")

    # For txt files, mask_fn is not used (created internally)
    data_masked, masker = io.read_data(txt_path, None)

    assert data_masked.shape[0] == 50  # n_timepoints


def test_read_data_with_atlas(testpath):
    """Test read_data with atlas mask (max value > 1)."""
    # Create a simple 4D data file
    data_4d = np.random.randn(10, 10, 10, 50).astype(np.float32)
    data_img = nib.Nifti1Image(data_4d, np.eye(4))
    data_path = op.join(testpath, "test_atlas_data.nii.gz")
    nib.save(data_img, data_path)

    # Create atlas mask with 3 regions
    atlas_data = np.zeros((10, 10, 10), dtype=np.int32)
    atlas_data[2:4, 2:4, 2:4] = 1
    atlas_data[5:7, 5:7, 5:7] = 2
    atlas_data[7:9, 7:9, 7:9] = 3
    atlas_img = nib.Nifti1Image(atlas_data, np.eye(4))
    atlas_path = op.join(testpath, "test_atlas.nii.gz")
    nib.save(atlas_img, atlas_path)

    data_masked, masker = io.read_data(data_path, atlas_path)

    # Should have 3 columns (one per region)
    assert data_masked.shape[1] == 3


def test_read_data_invalid_mask(testpath):
    """Test read_data with invalid mask (all zeros)."""
    # Create data file
    data_4d = np.random.randn(10, 10, 10, 50).astype(np.float32)
    data_img = nib.Nifti1Image(data_4d, np.eye(4))
    data_path = op.join(testpath, "test_invalid_mask_data.nii.gz")
    nib.save(data_img, data_path)

    # Create mask with all zeros
    mask_data = np.zeros((10, 10, 10), dtype=np.int32)
    mask_img = nib.Nifti1Image(mask_data, np.eye(4))
    mask_path = op.join(testpath, "test_invalid_mask.nii.gz")
    nib.save(mask_img, mask_path)

    with pytest.raises(ValueError, match="Mask is not binary or an atlas"):
        io.read_data(data_path, mask_path)


def test_read_spatial_map(testpath):
    """Test read_spatial_map extracts per-voxel values in the masker's order."""
    # 4D data + binary mask -> fitted masker
    data_4d = np.random.randn(4, 4, 4, 20).astype(np.float32)
    data_path = op.join(testpath, "test_smap_data.nii.gz")
    nib.save(nib.Nifti1Image(data_4d, np.eye(4)), data_path)

    mask_data = np.zeros((4, 4, 4), dtype=np.int32)
    mask_data[1:3, 1:3, 1:3] = 1  # 8 voxels
    mask_path = op.join(testpath, "test_smap_mask.nii.gz")
    nib.save(nib.Nifti1Image(mask_data, np.eye(4)), mask_path)

    data_masked, masker = io.read_data(data_path, mask_path)
    n_voxels = data_masked.shape[1]

    # 3D weight map with a known constant inside the mask
    weight_data = np.zeros((4, 4, 4), dtype=np.float32)
    weight_data[1:3, 1:3, 1:3] = 2.0
    weight_path = op.join(testpath, "test_smap_weights.nii.gz")
    nib.save(nib.Nifti1Image(weight_data, np.eye(4)), weight_path)

    weights = io.read_spatial_map(weight_path, masker)

    assert weights.shape == (n_voxels,)
    assert np.allclose(weights, 2.0)


def test_read_spatial_map_rejects_4d_multivolume(testpath):
    """read_spatial_map rejects 4D maps with more than one volume."""
    data_4d = np.random.randn(4, 4, 4, 20).astype(np.float32)
    data_path = op.join(testpath, "test_smap4d_data.nii.gz")
    nib.save(nib.Nifti1Image(data_4d, np.eye(4)), data_path)

    mask_data = np.zeros((4, 4, 4), dtype=np.int16)
    mask_data[1:3, 1:3, 1:3] = 1
    mask_path = op.join(testpath, "test_smap4d_mask.nii.gz")
    nib.save(nib.Nifti1Image(mask_data, np.eye(4)), mask_path)

    _, masker = io.read_data(data_path, mask_path)

    # 4D map with 3 volumes -> rejected
    bad_map = np.random.randn(4, 4, 4, 3).astype(np.float32)
    bad_path = op.join(testpath, "test_smap4d_weights.nii.gz")
    nib.save(nib.Nifti1Image(bad_map, np.eye(4)), bad_path)

    with pytest.raises(ValueError, match="single 3D spatial map"):
        io.read_spatial_map(bad_path, masker)


def test_write_json(testpath):
    """Test write_json function."""
    keywords = ["bold", "activityInducing", "innovation", "lambda", "MAD", "beta"]

    io.write_json(keywords, testpath)

    json_path = op.join(testpath, "dataset_description.json")
    assert op.exists(json_path)

    # Read and verify content
    with open(json_path) as f:
        content = json.load(f)

    assert "bold" in content
    assert "activityInducing" in content
    assert content["bold"]["units"] == "percent"


def test_write_json_multi_bold(testpath):
    """Test write_json with multiple bold outputs."""
    keywords = ["bold_echo1", "bold_echo2", "activityInducing"]

    io.write_json(keywords, testpath)

    json_path = op.join(testpath, "dataset_description.json")
    assert op.exists(json_path)

    with open(json_path) as f:
        content = json.load(f)

    # The HRF is normalized in the first echo, so the estimates have the units of the data
    assert content["activityInducing"]["units"] == "percent"


@pytest.mark.parametrize("use_bids", [True, False])
def test_write_data_keeps_tr_and_zeros(tmp_path, use_bids):
    """The TR is kept, and integer inputs do not turn zeros into small values."""
    shape = (2, 2, 1, 20)
    img = nib.Nifti1Image(np.arange(80, dtype=np.int16).reshape(shape), np.eye(4))
    img.header.set_zooms((1, 1, 1, 1.5))
    img.header.set_xyzt_units("mm", "sec")
    data_fn, mask_fn = str(tmp_path / "data.nii.gz"), str(tmp_path / "mask.nii.gz")
    img.to_filename(data_fn)
    nib.Nifti1Image(np.ones(shape[:3], dtype=np.uint8), np.eye(4)).to_filename(mask_fn)
    _, masker = io.read_data(data_fn, mask_fn)

    estimates = np.zeros((20, 4))
    estimates[5], estimates[9] = 1.234, -0.1
    out_fn = str(tmp_path / "out.nii.gz")
    io.write_data(estimates, out_fn, masker, data_fn, "command", use_bids=use_bids)

    out = nib.load(out_fn)
    assert out.header.get_zooms()[3] == 1.5
    assert out.header.get_xyzt_units() == ("mm", "sec")
    assert np.count_nonzero(out.get_fdata()) == 8

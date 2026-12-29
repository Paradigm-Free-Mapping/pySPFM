"""Map the activity of the whole brain at single moments, without using the timings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nilearn.datasets import fetch_haxby
from nilearn.glm.first_level import FirstLevelModel
from nilearn.image import index_img, resample_img, resample_to_img
from nilearn.maskers import NiftiMasker
from nilearn.masking import apply_mask
from nilearn.plotting import find_xyz_cut_coords, plot_stat_map

from pySPFM import SparseDeconvolution

tr = 2.5
shift = 2

# The first run of one person
haxby = fetch_haxby()
labels = pd.read_csv(haxby.session_target[0], sep=" ")
first_run = (labels["chunks"] == 0).to_numpy()
viewing = (labels["labels"][first_run] != "rest").to_numpy().astype(int)
bold = index_img(haxby.func[0], first_run)

masker = NiftiMasker(
    mask_strategy="epi", smoothing_fwhm=6, standardize="psc", high_pass=1 / 128, t_r=tr
)
signals = np.nan_to_num(masker.fit_transform(bold))
signals -= signals.mean(axis=0)

# Deconvolve every voxel. The model doesn't get the timings of the pictures
model = SparseDeconvolution(tr=tr, criterion="mad", block_model=True, debias=False)
model.fit(signals)

# Activity over time, relative to its mean, in units of the SD of each voxel's residuals
activity = np.cumsum(model.coef_, axis=0)
residual_sd = (signals - model.get_fitted_signal()).std(axis=0)
activity = (activity - activity.mean(axis=0)) / np.where(residual_sd > 0, residual_sd, np.inf)

# For comparison, a general linear model (GLM) that uses the timings. Both parts below move
# the labels 2 volumes earlier, the shift found in the previous example
starts = np.flatnonzero(np.diff(viewing, prepend=0) == 1) - shift
stops = np.flatnonzero(np.diff(viewing, append=0) == -1) + 1 - shift
events = pd.DataFrame(
    {"onset": starts * tr, "duration": (stops - starts) * tr, "trial_type": "pictures"}
)
glm = FirstLevelModel(t_r=tr, mask_img=masker.mask_img_, smoothing_fwhm=6, high_pass=1 / 128)
glm_run = glm.fit(bold, events=events).compute_contrast("pictures")

# The same GLM with one regressor per block gives a map of each block
block_names = [f"block_{number}" for number in range(1, len(starts) + 1)]
glm.fit(bold, events=events.assign(trial_type=block_names))
glm_blocks = [glm.compute_contrast(name) for name in block_names]

# One map in the middle of each block of pictures, and their average
middles = (starts + stops) // 2
moments = activity[middles]
average = moments.mean(axis=0)


def similarity(values, glm_map):
    """Correlate a map with a GLM map over all the voxels of the brain."""
    return np.corrcoef(values, apply_mask(glm_map, masker.mask_img_))[0, 1]


same_block = [similarity(*pair) for pair in zip(moments, glm_blocks, strict=True)]
whole_run = [similarity(moment, glm_run) for moment in moments]
print("Single moments, correlation with the GLM of the same block:", np.round(same_block, 2))
print("Single moments, correlation with the GLM of the whole run: ", np.round(whole_run, 2))
print(f"Average, correlation with the GLM of the whole run: {similarity(average, glm_run):.2f}")

# Plot the first block (top) and all the blocks (bottom), with pySPFM (left) and the GLM (right)
plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))
unit = "Activity / residual SD"
panels = [
    (f"pySPFM, one moment ({middles[0] * tr:.0f} s)", moments[0], 2, 6, unit),
    ("GLM, first block", glm_blocks[0], 3, 9, "Pictures vs. rest (z)"),
    (f"pySPFM, average of {len(starts)} moments", average, 1, 3, unit),
    (f"GLM, all {len(starts)} blocks", glm_run, 4, 12, "Pictures vs. rest (z)"),
]
x, y, z = find_xyz_cut_coords(haxby.mask_vt[0])
anatomy = resample_img(haxby.anat[0], target_affine=np.eye(3), interpolation="linear")
fig = plt.figure(figsize=(9, 8), facecolor="black", layout="none")
for number, (title, stat_map, threshold, vmax, label) in enumerate(panels):
    left, bottom = 0.5 * (number % 2), 0.5 * (1 - number // 2)
    fig.text(left + 0.25, bottom + 0.46, title, color="white", fontsize=12, ha="center")
    if isinstance(stat_map, np.ndarray):
        stat_map = masker.inverse_transform(stat_map)
    # A finer grid only makes the edges of the map look smoother
    fine_map = resample_to_img(stat_map, anatomy, interpolation="linear")
    for column, (direction, cut) in enumerate((("z", z), ("y", y))):
        plot_stat_map(
            fine_map,
            bg_img=anatomy,
            display_mode=direction,
            cut_coords=[cut],
            threshold=threshold,
            vmax=vmax,
            cmap="cold_hot",
            colorbar=False,
            annotate=False,
            black_bg=True,
            dim=-0.3,
            axes=(left + 0.01 + 0.24 * column, bottom + 0.09, 0.24, 0.35),
            figure=fig,
        )
    colors = plt.cm.ScalarMappable(plt.Normalize(-vmax, vmax), "cold_hot")
    bar_axes = fig.add_axes((left + 0.15, bottom + 0.07, 0.2, 0.012))
    bar = fig.colorbar(colors, cax=bar_axes, orientation="horizontal", ticks=[-vmax, 0, vmax])
    bar.set_label(label, color="white", fontsize=10, labelpad=0)
    bar.outline.set_visible(False)
    bar_axes.tick_params(colors="white", length=0)
fig.savefig("activation_maps.png")

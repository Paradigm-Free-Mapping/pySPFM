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
glm_map = glm.fit(bold, events=events).compute_contrast("pictures")

# One map in the middle of each block, and one in the middle of the rest after it
rest_stops = np.append(starts[1:], viewing.size)
moments = {"Pictures": (starts + stops) // 2, "Rest": (stops + rest_stops) // 2}

glm_values = apply_mask(glm_map, masker.mask_img_)
for name, volumes in moments.items():
    similarity = [np.corrcoef(activity[volume], glm_values)[0, 1] for volume in volumes]
    print(f"{name}: correlation of each map with the GLM map =", np.round(similarity, 2))

# The average of the maps in the middle of every block of pictures
average = activity[moments["Pictures"]].mean(axis=0)
similarity = np.corrcoef(average, glm_values)[0, 1]
print(f"Average of the pictures maps: correlation with the GLM map = {similarity:.2f}")

# Plot the first block, the rest after it, the average of the blocks, and the GLM
plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))
pictures, rest = moments["Pictures"][0], moments["Rest"][0]
unit = "Activity / residual SD"
panels = [
    (
        f"Pictures, at {pictures * tr:.0f} s",
        masker.inverse_transform(activity[pictures]),
        2,
        6,
        unit,
    ),
    (f"Rest, at {rest * tr:.0f} s", masker.inverse_transform(activity[rest]), 2, 6, unit),
    (
        f"Pictures, average of {len(starts)} blocks",
        masker.inverse_transform(average),
        1,
        3,
        unit,
    ),
    ("GLM with timings, whole run", glm_map, 4, 12, "Pictures vs. rest (z)"),
]
x, y, z = find_xyz_cut_coords(haxby.mask_vt[0])
anatomy = resample_img(haxby.anat[0], target_affine=np.eye(3), interpolation="linear")
fig = plt.figure(figsize=(12, 6), facecolor="black", layout="none")
for column, (title, stat_map, threshold, vmax, label) in enumerate(panels):
    left = column / len(panels)
    fig.text(left + 0.125, 0.95, title, color="white", fontsize=12, ha="center")
    # A finer grid only makes the edges of the map look smoother
    fine_map = resample_to_img(stat_map, anatomy, interpolation="linear")
    for direction, cut, bottom in (("z", z, 0.52), ("y", y, 0.13)):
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
            axes=(left, bottom, 0.25, 0.41),
            figure=fig,
        )
    colors = plt.cm.ScalarMappable(plt.Normalize(-vmax, vmax), "cold_hot")
    bar_axes = fig.add_axes((left + 0.0525, 0.1, 0.145, 0.015))
    bar = fig.colorbar(colors, cax=bar_axes, orientation="horizontal", ticks=[-vmax, 0, vmax])
    bar.set_label(label, color="white", fontsize=10, labelpad=0)
    bar.outline.set_visible(False)
    bar_axes.tick_params(colors="white", length=0)
fig.savefig("activation_maps.png")

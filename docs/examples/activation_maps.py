"""Map the activity of the whole brain at single moments, without using the timings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nilearn.datasets import fetch_haxby
from nilearn.glm.first_level import FirstLevelModel
from nilearn.image import coord_transform, index_img, mean_img, reorder_img
from nilearn.maskers import NiftiMasker
from nilearn.masking import apply_mask
from nilearn.plotting import find_xyz_cut_coords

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
    mask_strategy="epi", smoothing_fwhm=5, standardize="psc", high_pass=1 / 128, t_r=tr
)
signals = np.nan_to_num(masker.fit_transform(bold))
signals -= signals.mean(axis=0)

# Deconvolve every voxel. The model doesn't get the timings of the pictures
model = SparseDeconvolution(tr=tr, criterion="mad", block_model=True, debias=False)
model.fit(signals)

# Activity over time, relative to its mean and to the noise of each voxel
activity = np.cumsum(model.coef_, axis=0)
noise = (signals - model.get_fitted_signal()).std(axis=0)
activity = (activity - activity.mean(axis=0)) / np.where(noise > 0, noise, np.inf)

# For comparison, a standard analysis that uses the timings. Both parts below move the labels
# 2 volumes earlier, the shift found in the previous example
starts = np.flatnonzero(np.diff(viewing, prepend=0) == 1) - shift
stops = np.flatnonzero(np.diff(viewing, append=0) == -1) + 1 - shift
events = pd.DataFrame(
    {"onset": starts * tr, "duration": (stops - starts) * tr, "trial_type": "pictures"}
)
glm = FirstLevelModel(t_r=tr, mask_img=masker.mask_img_, smoothing_fwhm=5, high_pass=1 / 128)
glm_map = glm.fit(bold, events=events).compute_contrast("pictures")

# One map in the middle of each block, and one in the middle of the rest after it
rest_stops = np.append(starts[1:], viewing.size)
moments = {"Pictures": (starts + stops) // 2, "Rest": (stops + rest_stops) // 2}
maps = {name: masker.inverse_transform(activity[volumes]) for name, volumes in moments.items()}

glm_values = apply_mask(glm_map, masker.mask_img_)
for name, volumes in moments.items():
    similarity = [np.corrcoef(activity[volume], glm_values)[0, 1] for volume in volumes]
    print(f"{name}: correlation of each map with the standard analysis =", np.round(similarity, 2))

# Plot one slice through the ventral temporal cortex
plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))
mask = reorder_img(masker.mask_img_)
z = find_xyz_cut_coords(haxby.mask_vt[0])[2]
z = int(round(coord_transform(0, 0, z, np.linalg.inv(mask.affine))[2]))
brain = mask.get_fdata()[:, :, z] > 0
box = np.ix_(np.any(brain, axis=1), np.any(brain, axis=0))
background = reorder_img(mean_img(bold)).get_fdata()[:, :, z]


def draw(ax, values, threshold, vmax):
    """Draw the values above the threshold over the mean image."""
    ax.imshow(np.where(brain, background, np.nan)[box].T, cmap="gray", origin="lower")
    values = np.where(brain & (np.abs(values) > threshold), values, np.nan)
    ax.set_axis_off()
    return ax.imshow(values[box].T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")


fig = plt.figure(figsize=(9, 3.6))
left, right = fig.subfigures(1, 2, width_ratios=[3.6, 1])
axes = left.subplots(2, 8, gridspec_kw={"wspace": 0.02, "hspace": 0.02})
for row, (name, volumes) in zip(axes, moments.items(), strict=True):
    slices = reorder_img(maps[name]).get_fdata()[:, :, z]
    for ax, volume, values in zip(row, volumes, slices.transpose(2, 0, 1), strict=True):
        image = draw(ax, values, threshold=1.5, vmax=4)
        ax.set_title(f"{volume * tr:.0f} s", loc="center", fontsize=10, pad=3)
    row[0].text(-0.1, 0.5, name, rotation=90, ha="right", va="center", transform=row[0].transAxes)
left.suptitle("Single moments, without timings", x=0.02, ha="left", fontsize=12)
bar = {"orientation": "horizontal", "aspect": 25, "pad": 0.03}
left.colorbar(image, ax=axes, label="Estimated activity (SD of the noise)", shrink=0.4, **bar)
ax = right.subplots()
image = draw(ax, reorder_img(glm_map).get_fdata()[:, :, z], threshold=3.1, vmax=8)
right.suptitle("Run, with timings", x=0.02, ha="left", fontsize=12)
right.colorbar(image, ax=ax, label="Pictures vs. rest (z)", shrink=0.8, **bar)
fig.savefig("activation_maps.png")

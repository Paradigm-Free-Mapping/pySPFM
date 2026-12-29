"""Run stability selection on a small simulated image, from the data to the activity."""

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn.glm.first_level import spm_hrf
from nilearn.maskers import NiftiMasker

from pySPFM import StabilitySelection
from pySPFM.cli.auc_to_estimates import auc_to_estimates

tr = 2.0
n_scans = 200
oversampling = 50
out_dir = Path("stability_selection")
out_dir.mkdir(exist_ok=True)

# Simulate 100 voxels: 50 of gray matter with eight brief events, 50 of white matter with noise
event_scans = np.array([12, 35, 52, 80, 104, 121, 150, 176])
events = np.zeros(n_scans)
events[event_scans] = 1
hrf = spm_hrf(tr, oversampling=oversampling)
events_fine = np.zeros(n_scans * oversampling)
events_fine[::oversampling] = events
bold = np.convolve(events_fine, hrf)[: n_scans * oversampling : oversampling]
bold /= hrf[::oversampling].max()

rng = np.random.default_rng(42)
data = rng.normal(scale=0.3, size=(10, 10, 1, n_scans))
white_matter = np.ones((10, 10, 1))
white_matter[:5] = 0
data[white_matter == 0] += bold


def save(values, name):
    """Save an array as a NIfTI file."""
    image = nib.Nifti1Image(values.astype(np.float32), np.diag([3, 3, 3, 1]))
    if values.ndim == 4:
        image.header.set_zooms((3, 3, 3, tr))
    image.to_filename(out_dir / name)


save(data, "bold.nii.gz")
save(np.ones_like(white_matter), "brain_mask.nii.gz")
save(white_matter, "white_matter_mask.nii.gz")

# Step 1: calculate the AUC of every voxel and volume
masker = NiftiMasker(mask_img=out_dir / "brain_mask.nii.gz").fit()
model = StabilitySelection(tr=tr, n_surrogates=50, n_lambdas=50)
model.fit(masker.transform(out_dir / "bold.nii.gz"))
auc = model.selection_frequency_
masker.inverse_transform(auc).to_filename(out_dir / "auc.nii.gz")

# Step 2: keep the volumes with an AUC over the 95th percentile of white matter, and estimate
# the activity of those volumes with least squares
auc_to_estimates(
    data_fn=[str(out_dir / "bold.nii.gz")],
    auc_fn=str(out_dir / "auc.nii.gz"),
    mask_fn=[str(out_dir / "brain_mask.nii.gz"), str(out_dir / "white_matter_mask.nii.gz")],
    output_filename="simulation",
    tr=tr,
    thr=95,
    out_dir=str(out_dir),
    use_bids=True,
)

# Step 3: load the activity and compare it with the true events
activity = masker.transform(out_dir / "simulation_desc-activityInducing.nii.gz")
in_white_matter = masker.transform(out_dir / "white_matter_mask.nii.gz").ravel() > 0.5
threshold = np.percentile(auc[:, in_white_matter], 95)
near_event = np.convolve(events, [1, 1, 1], mode="same") > 0
for percentile in (90, 95, 99):
    selected = auc > np.percentile(auc[:, in_white_matter], percentile)
    gray, white = selected[:, ~in_white_matter], selected[:, in_white_matter]
    found = sum(gray[scan - 1 : scan + 2].any(axis=0) for scan in event_scans).mean()
    print(
        f"Percentile {percentile}: {found:.1f} of 8 events, "
        f"{gray[~near_event].sum(axis=0).mean():.1f} false volumes per gray matter voxel, "
        f"{white.sum(axis=0).mean():.1f} per white matter voxel"
    )

# Plot
plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))
time = np.arange(n_scans) * tr
voxel = np.flatnonzero(~in_white_matter)[0]
truth_color, estimate_color, threshold_color = "#d3cbe8", "#5e409d", "#bc5215"
fig, axes = plt.subplots(3, 2, figsize=(9, 7.5), width_ratios=(4, 1), sharex="col", sharey="row")

ax, histogram = axes[0]
ax.bar(time, events * auc[:, voxel].max(), width=7, color=truth_color, label="True events")
ax.plot(time, auc[:, voxel], color=estimate_color)
ax.set(title="1. AUC of one gray matter voxel", ylabel="AUC")
white_auc = auc[:, in_white_matter].ravel()
histogram.hist(white_auc, bins=30, orientation="horizontal", log=True, color="#b7b5ac")
histogram.set(title="White matter", xlabel="Volumes")
histogram.tick_params(labelbottom=True)
for panel in (ax, histogram):
    panel.axhline(threshold, color=threshold_color, linestyle="--", linewidth=1.2)

ax = axes[1, 0]
volumes = np.flatnonzero(activity[:, voxel])
ax.bar(time, events, width=7, color=truth_color)
ax.axhline(0, color="#888888", linewidth=0.8)
ax.vlines(time[volumes], 0, activity[volumes, voxel], color=estimate_color, linewidth=2)
ax.set(title="2. Activity of the same voxel", ylabel="Activity (a.u.)")

ax = axes[2, 0]
order = np.argsort(in_white_matter, kind="stable")
image = ax.pcolormesh(
    time,
    np.arange(order.size),
    activity[:, order].T,
    cmap="PuOr",
    vmin=-1,
    vmax=1,
    rasterized=True,
)
ax.axhline((~in_white_matter).sum() - 0.5, color="#333333", linewidth=0.8)
ax.set(title="3. Activity of all the voxels", xlabel="Time (s)", ylabel="Voxel")
ax.set_yticks([25, 75], ["Gray\nmatter", "White\nmatter"])
ax.invert_yaxis()
for panel in axes[1:, 1]:
    panel.set_axis_off()
fig.colorbar(image, ax=axes[2, 1], location="left", fraction=0.3, label="Activity (a.u.)")
handles = [
    plt.Rectangle((0, 0), 1, 1, color=truth_color),
    plt.Line2D([], [], color=estimate_color),
    plt.Line2D([], [], color=threshold_color, linestyle="--", linewidth=1.2),
]
labels = ["True events", "AUC or\nactivity", "Threshold"]
axes[1, 1].legend(handles, labels, loc="center left")
fig.savefig("stability_selection_steps.png")

"""Find when a person was looking at pictures, without using the timings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nilearn.datasets import fetch_haxby
from nilearn.glm.first_level import compute_regressor
from nilearn.maskers import NiftiMasker

from pySPFM import SparseDeconvolution

tr = 2.5
n_voxels = 100
shifts = np.arange(4)

# One person, 12 runs. In each run, 8 blocks of pictures alternate with rest
haxby = fetch_haxby()
labels = pd.read_csv(haxby.session_target[0], sep=" ")
runs = labels["chunks"].to_numpy()
viewing = (labels["labels"] != "rest").to_numpy().astype(float)

# Visual voxels of the ventral temporal cortex, in percent signal change, cleaned run by run
masker = NiftiMasker(haxby.mask_vt[0], standardize="psc", high_pass=1 / 128, t_r=tr, runs=runs)
bold = masker.fit_transform(haxby.func[0])


def zscore(x):
    """Give every column zero mean and unit variance."""
    return (x - x.mean(axis=0)) / x.std(axis=0)


def task_correlation(run):
    """Correlate every voxel with the task in one run."""
    scans = runs == run
    times = np.arange(scans.sum()) * tr
    boxcar = np.vstack([times, np.full_like(times, tr), viewing[scans]])
    regressor = compute_regressor(boxcar, "spm", times)[0]
    return (zscore(bold[scans]) * zscore(regressor)).mean(axis=0)


correlations = {run: task_correlation(run) for run in np.unique(runs)}

results = {}
scores = {}
for run in correlations:
    # Choose the voxels with the other 11 runs, so this run's timings are never used
    others = np.mean([correlations[other] for other in correlations if other != run], axis=0)
    signal = bold[runs == run][:, np.argsort(others)[-n_voxels:]].mean(axis=1)

    model = SparseDeconvolution(tr=tr, criterion="mad", block_model=True, debias=False)
    model.fit((signal - signal.mean())[:, np.newaxis])

    # The block model estimates changes in activity. Their running sum is the activity
    activity = np.cumsum(model.coef_[:, 0])
    results[run] = signal - signal.mean(), model.get_fitted_signal()[:, 0], activity
    # Compare with the pictures, also when the estimate starts up to 3 volumes before them
    shown = viewing[runs == run]
    scores[run] = np.array([np.corrcoef(activity, np.roll(shown, -k))[0, 1] for k in shifts])

for run in scores:
    # Learn the shift from the other runs too
    best = np.argmax(np.mean([scores[other] for other in scores if other != run], axis=0))
    print(
        f"Run {run:.0f}: correlation with the pictures = {scores[run][0]:.2f}, "
        f"or {scores[run][best]:.2f} with a shift of {shifts[best]} volumes"
    )

# Plot the first run
plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))
signal, fitted, activity = results[runs[0]]
shown = viewing[runs == runs[0]]
time = np.arange(signal.size) * tr
fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
axes[0].plot(time, signal, color="#8a8a8a", linewidth=1, label="Measured BOLD")
axes[0].plot(time, fitted, color="#24837b", label="Fit")
axes[0].set(title="What the model sees", ylabel="BOLD (% change)")
axes[1].fill_between(
    time,
    0,
    shown,
    step="mid",
    color="#d3cbe8",
    linewidth=0,
    transform=axes[1].get_xaxis_transform(),
    label="Pictures on screen",
)
axes[1].step(time, activity, where="mid", color="#5e409d", label="Estimated activity")
axes[1].set(title="What it recovers", xlabel="Time (s)", ylabel="Activity (a.u.)")
for ax in axes:
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, borderaxespad=0)
fig.savefig("hidden_timings.png")

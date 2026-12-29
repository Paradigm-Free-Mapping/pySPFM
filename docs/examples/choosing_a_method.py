"""Compare models and ways of selecting volumes on signals with known activity."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from nilearn.glm.first_level import spm_hrf

from pySPFM import SparseDeconvolution, StabilitySelection

tr = 2.0
n_scans = 200
n_repeats = 50
noise_level = 0.3
oversampling = 50
rng = np.random.default_rng(42)

# Two kinds of activity: brief events, and blocks that last from 20 to 50 seconds
event_scans = np.array([12, 35, 52, 80, 104, 121, 150, 176])
events = np.zeros(n_scans)
events[event_scans] = 1
blocks = np.zeros(n_scans)
for start, stop in [(20, 35), (65, 75), (105, 130), (160, 172)]:
    blocks[start:stop] = 1


def simulate(activity, brief):
    """Convolve the activity with the HRF on a fine time grid, and repeat it with new noise."""
    hrf = spm_hrf(tr, oversampling=oversampling)
    if brief:
        fine = np.zeros(n_scans * oversampling)
        fine[::oversampling] = activity
    else:
        fine = np.repeat(activity, oversampling) / oversampling
    bold = np.convolve(fine, hrf)[: n_scans * oversampling : oversampling]
    scale = 1 / bold.max()
    noise = rng.normal(scale=noise_level, size=(n_scans, n_repeats))
    return activity * scale * hrf[::oversampling].max(), bold[:, np.newaxis] * scale + noise


signals = {
    "Brief events": simulate(events, brief=True),
    "Long blocks": simulate(blocks, brief=False),
}

# Part 1: fit the spike and the block model to both kinds of activity
estimates = {}
for name, (truth, bold) in signals.items():
    for block_model in (False, True):
        model = SparseDeconvolution(tr=tr, criterion="bic", block_model=block_model)
        estimate = model.fit(bold).coef_
        estimates[name, block_model] = estimate
        # An estimate without any activity counts as a correlation of zero
        similarity = [np.corrcoef(truth, e)[0, 1] if e.std() > 0 else 0 for e in estimate.T]
        label = "block" if block_model else "spike"
        print(f"{name}, {label} model: correlation with the truth = {np.mean(similarity):.2f}")

# Part 2: select the volumes of the brief events with BIC, MAD and stability selection
truth, bold = signals["Brief events"]
selected = {}
for criterion in ("bic", "mad"):
    estimates[criterion] = SparseDeconvolution(tr=tr, criterion=criterion).fit(bold).coef_
    selected[criterion] = estimates[criterion] != 0

# Stability selection needs a threshold. This one comes from signals that are only noise
noise_only = rng.normal(scale=noise_level, size=(n_scans, n_repeats))
stability = StabilitySelection(tr=tr, n_surrogates=50, n_lambdas=50)
auc = stability.fit(np.hstack([bold, noise_only])).selection_frequency_
auc, noise_auc = auc[:, :n_repeats], auc[:, n_repeats:]
threshold = np.percentile(noise_auc, 95)
selected["stability"] = auc > threshold

# An event is found if its volume or one of its two neighbors is selected
near_event = np.convolve(events, [1, 1, 1], mode="same") > 0
for name, volumes in selected.items():
    found = sum(volumes[scan - 1 : scan + 2].any(axis=0) for scan in event_scans)
    false = volumes[~near_event].sum(axis=0)
    print(f"{name}: {found.mean():.1f} of 8 events, {false.mean():.1f} false volumes")

# Plot the first repeat of each simulation
plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))
time = np.arange(n_scans) * tr
truth_color, estimate_color = "#d3cbe8", "#5e409d"

fig, axes = plt.subplots(2, 2, figsize=(9, 5), sharex=True, sharey="col")
for column, (name, (truth, _)) in enumerate(signals.items()):
    for row, model_name in enumerate(("Spike model", "Block model")):
        ax = axes[row, column]
        estimate = estimates[name, bool(row)][:, 0]
        if column == 0:
            ax.bar(time, truth, width=7, color=truth_color, label="True activity")
        else:
            ax.fill_between(time, truth, step="mid", color=truth_color, label="True activity")
        ax.axhline(0, color="#888888", linewidth=0.8)
        if row == 0:
            volumes = np.flatnonzero(estimate)
            ax.vlines(time[volumes], 0, estimate[volumes], color=estimate_color, linewidth=2)
        else:
            ax.step(time, estimate, where="mid", color=estimate_color)
        ax.set_title(f"{name}, {model_name.lower()}")
    axes[1, column].set_xlabel("Time (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("Activity (a.u.)")
handles = [
    plt.Rectangle((0, 0), 1, 1, color=truth_color),
    plt.Line2D([], [], color=estimate_color),
]
fig.legend(handles, ["True activity", "Estimated activity"], loc="outside lower center", ncols=2)
fig.savefig("choosing_a_model.png")

fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
truth = signals["Brief events"][0]
for ax, criterion in zip(axes[:2], ("bic", "mad"), strict=True):
    estimate = estimates[criterion][:, 0]
    volumes = np.flatnonzero(estimate)
    ax.bar(time, truth, width=7, color=truth_color)
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.vlines(time[volumes], 0, estimate[volumes], color=estimate_color, linewidth=2)
    ax.set(title=f"Estimated activity, {criterion.upper()}", ylabel="Activity (a.u.)")
axes[2].bar(time, events * auc[:, 0].max(), width=7, color=truth_color)
axes[2].plot(time, auc[:, 0], color=estimate_color)
axes[2].axhline(threshold, color="#bc5215", linestyle="--", linewidth=1.2)
axes[2].set(title="Stability selection", xlabel="Time (s)", ylabel="AUC")
handles = [
    plt.Rectangle((0, 0), 1, 1, color=truth_color),
    plt.Line2D([], [], color=estimate_color),
    plt.Line2D([], [], color="#bc5215", linestyle="--", linewidth=1.2),
]
labels = ["True events", "Estimate or AUC", "Threshold from noise"]
fig.legend(handles, labels, loc="outside lower center", ncols=3)
fig.savefig("choosing_a_criterion.png")

"""Compare one echo, the combination of three echoes and the multi-echo model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from nilearn.glm.first_level import spm_hrf

from pySPFM import SparseDeconvolution

tr = 2.0
n_scans = 200
n_voxels = 100
oversampling = 50
te = np.array([14.5, 38.5, 62.5])  # Echo times in ms
t2star = 40.0  # T2* in ms

# Simulate eight events that change the signal by 1% at the second echo
event_scans = np.array([12, 35, 52, 80, 104, 121, 150, 176])
events = np.zeros(n_scans)
events[event_scans] = 1
hrf = spm_hrf(tr, oversampling=oversampling)
events_fine = np.zeros(n_scans * oversampling)
events_fine[::oversampling] = events
bold = np.convolve(events_fine, hrf)[: n_scans * oversampling : oversampling]
bold /= hrf[::oversampling].max()

# In percent signal change, BOLD grows with the echo time. The noise of the scanner grows too,
# because the signal that it is divided by decays with T2*
rng = np.random.default_rng(42)
echoes = []
for echo_time in te:
    noise = rng.normal(scale=0.5 * np.exp((echo_time - te[1]) / t2star), size=(n_scans, n_voxels))
    echoes.append((bold * echo_time / te[1])[:, np.newaxis] + noise)

# Option 1: use the second echo only
single = SparseDeconvolution(tr=tr, criterion="bic").fit(echoes[1])

# Option 2: average the echoes with T2* weights, which is known as optimal combination
weights = te * np.exp(-te / t2star)
combined_data = np.average(echoes, axis=0, weights=weights)
combined = SparseDeconvolution(tr=tr, criterion="bic").fit(combined_data)

# Option 3: give all the echoes to the model, one after the other in time
multi = SparseDeconvolution(tr=tr, te=te.tolist(), criterion="bic").fit(np.vstack(echoes))

# The multi-echo estimates are changes in R2*. With data in percent signal change and echo times
# in ms, this converts them to 1/s
delta_r2star = multi.coef_ / 100 / (te[0] / 1000)
true_delta_r2star = -1 / 100 / (te[1] / 1000)

near_event = np.convolve(events, [1, 1, 1], mode="same") > 0
estimates = {"Second echo": single.coef_, "Combined": combined.coef_, "Multi-echo": delta_r2star}
for name, estimate in estimates.items():
    selected = estimate != 0
    found = sum(selected[scan - 1 : scan + 2].any(axis=0) for scan in event_scans).mean()
    false = selected[~near_event].sum(axis=0).mean()
    size = estimate[event_scans].mean()
    print(f"{name}: {found:.1f} of 8 events, {false:.1f} false volumes, mean at events {size:.2f}")

# Plot
plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))
time = np.arange(n_scans) * tr
truth_color, estimate_color = "#d3cbe8", "#5e409d"
panels = [
    ("Second echo only", single.coef_, 1, "Activity (%)"),
    ("Optimal combination of the three echoes", combined.coef_, 1, "Activity (%)"),
    ("Multi-echo model", delta_r2star, true_delta_r2star, "ΔR2* (1/s)"),
]
fig, axes = plt.subplots(3, 2, figsize=(9, 7.5), width_ratios=(2.2, 1), sharex="col")
for (ax, image_ax), (title, estimate, size, label) in zip(axes, panels, strict=True):
    volumes = np.flatnonzero(estimate[:, 0])
    ax.bar(time, events * size, width=7, color=truth_color, label="True events")
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.vlines(
        time[volumes],
        0,
        estimate[volumes, 0],
        color=estimate_color,
        linewidth=2,
        label="Estimate",
    )
    limits = sorted((-0.35 * size, 1.45 * size))
    ax.set(title=title, ylabel=label, ylim=limits if size > 0 else limits[::-1])
    # Divide by the true size, so that events have the same color in the three panels
    image_ax.pcolormesh(
        time,
        np.arange(n_voxels),
        (estimate / size).T,
        cmap="PuOr",
        vmin=-1,
        vmax=1,
        rasterized=True,
    )
    image_ax.set(ylabel="Voxel")
axes[0, 1].set_title("All the voxels")
for ax in axes[-1]:
    ax.set_xlabel("Time (s)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2)
fig.savefig("multi_echo.png")

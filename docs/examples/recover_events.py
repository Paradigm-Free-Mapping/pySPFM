"""Recover known events from a simulated BOLD signal."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from nilearn.glm.first_level import spm_hrf

from pySPFM import SparseDeconvolution

tr = 2.0
n_scans = 200
oversampling = 50

# Eight brief events, given as volume number and amplitude
event_scans = np.array([12, 35, 52, 80, 104, 121, 150, 176])
event_amplitudes = np.array([1.0, 0.8, 1.2, 1.0, 0.7, 1.1, 0.9, 1.0])

# Convolve the events with the HRF on a fine time grid, then keep one sample per TR
hrf_fine = spm_hrf(tr, oversampling=oversampling)
events_fine = np.zeros(n_scans * oversampling)
events_fine[event_scans * oversampling] = event_amplitudes
bold_clean = np.convolve(events_fine, hrf_fine)[: n_scans * oversampling : oversampling]
bold_clean /= hrf_fine[::oversampling].max()

rng = np.random.default_rng(42)
bold = bold_clean + rng.normal(scale=0.15, size=n_scans)

# Deconvolve. The model gets the BOLD signal, but not the event times
model = SparseDeconvolution(tr=tr, hrf_model="spm", criterion="bic")
model.fit(bold[:, np.newaxis])
estimate = model.coef_[:, 0]
fitted = model.get_fitted_signal()[:, 0]

print("True event volumes:     ", event_scans)
print("Estimated event volumes:", np.flatnonzero(np.abs(estimate) > 0.3))

# Plot
plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))
time = np.arange(n_scans) * tr
fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
axes[0].plot(time, bold, color="#8a8a8a", linewidth=1, label="Simulated BOLD")
axes[0].plot(time, fitted, color="#24837b", label="Fit")
axes[0].set(title="What the model sees", ylabel="BOLD (a.u.)")
axes[1].bar(time[event_scans], event_amplitudes, width=7, color="#d3cbe8", label="True events")
axes[1].axhline(0, color="#888888", linewidth=0.8)
found = np.flatnonzero(estimate)
axes[1].vlines(
    time[found], 0, estimate[found], color="#5e409d", linewidth=2.2, label="Estimated activity"
)
axes[1].set(title="What it recovers", xlabel="Time (s)", ylabel="Activity (a.u.)")
for ax in axes:
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, borderaxespad=0)
fig.savefig("recover_events.png")

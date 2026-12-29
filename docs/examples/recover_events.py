"""Recover known events from a simulated BOLD signal."""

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

# Save the HRF sampled at the TR, padded with zeros to one value per volume
hrf_tr = hrf_fine[::oversampling]
np.savetxt("hrf.1D", np.pad(hrf_tr, (0, n_scans - hrf_tr.size)))

# Deconvolve. The model gets the BOLD signal and the HRF, but not the event times
model = SparseDeconvolution(tr=tr, hrf_model="hrf.1D", criterion="bic")
model.fit(bold[:, np.newaxis])
estimate = model.coef_[:, 0]
fitted = model.get_fitted_signal()[:, 0]

print("True event volumes:     ", event_scans)
print("Estimated event volumes:", np.flatnonzero(np.abs(estimate) > 0.3))

time = np.arange(n_scans) * tr
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
axes[0].plot(time, bold, color="0.6", linewidth=1, label="Simulated BOLD")
axes[0].plot(time, fitted, color="tab:blue", label="Fitted BOLD")
axes[0].set_ylabel("BOLD (a.u.)")
axes[0].legend(loc="upper right", ncols=2)
axes[1].vlines(
    time[event_scans], 0, event_amplitudes, color="0.7", linewidth=6, label="True events"
)
axes[1].plot(time, estimate, color="tab:red", linewidth=1.2, label="Estimated activity")
axes[1].set(xlabel="Time (s)", ylabel="Activity (a.u.)")
axes[1].legend(loc="upper right", ncols=2)
for ax in axes:
    ax.set_ylim(top=ax.get_ylim()[1] * 1.25)
fig.savefig("recover_events.png", dpi=150)

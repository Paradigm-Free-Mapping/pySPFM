"""Make the regularization path and stability selection figures of the Examples page.

Run it from any folder. The figures are saved in ``docs/charts`` and ``docs/_static``.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pySPFM import StabilitySelection
from pySPFM._solvers.hrf_generator import HRFMatrix
from pySPFM._solvers.lars import solve_regularization_path

DOCS = Path(__file__).resolve().parents[1]
GRAY, TEAL, PURPLE, LAVENDER, ORANGE = "#8a8a8a", "#24837b", "#5e409d", "#d3cbe8", "#bc5215"
N_SLIDER_STEPS = 50
THRESHOLD = 0.15

n_scans = 760
tr = 1
noise_level = 1.5
blocks = [
    (20, 24), (50, 64), (67, 72), (101, 124), (133, 140), (311, 324), (372, 374), (420, 424),
    (450, 464), (467, 472), (501, 524), (550, 564), (567, 572), (601, 624), (660, 664),
    (701, 714), (730, 744),
]  # fmt: skip

onsets = np.zeros(n_scans)
for start, stop in blocks:
    onsets[start:stop] = 1


def hrf_matrix(block):
    """Return the HRF matrix of the spike or the block model."""
    return HRFMatrix(te=[0], block=block).generate_hrf(tr=tr, n_scans=n_scans).hrf_


rng = np.random.default_rng(42)
data_clean = hrf_matrix(block=False) @ onsets
data = data_clean + rng.normal(0, noise_level, n_scans)
scale = np.sqrt(np.sum((data - data.mean()) ** 2))
data = (data - data.mean()) / scale
data_clean = (data_clean - data_clean.mean()) / scale
time = np.arange(n_scans) * tr


def shade_blocks(ax):
    """Shade the simulated periods of activity."""
    for i, (start, stop) in enumerate(blocks):
        label = "True activity" if i == 0 else None
        ax.axvspan(start - 0.5, stop - 0.5, color=LAVENDER, linewidth=0, label=label)


def finish(fig, ax, name):
    """Add the legend above the axes and save the figure."""
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, borderaxespad=0)
    fig.savefig(DOCS / "charts" / name)
    plt.close(fig)


def slider_figure(block, path):
    """Save an interactive figure with one step for each value of lambda."""
    _, lambda_opt, coefs, lambdas = solve_regularization_path(hrf_matrix(block), data, n_scans)
    best = int(np.flatnonzero(lambdas == lambda_opt)[0])
    # A few hundred steps look the same, so keep some of them, and always the BIC choice
    keep = np.unique(np.r_[np.linspace(0, len(lambdas) - 1, N_SLIDER_STEPS).astype(int), best])

    estimates = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Estimated innovation" if block else "Estimated activity",
            "x": time.tolist(),
            "y": [float(f"{value:.3g}") for value in coefs[:, i]],
            "yaxis": "y2",
            "line": {"color": PURPLE, "width": 1.5},
            "visible": bool(i == best),
        }
        for i in keep
    ]
    clean = {
        "type": "scatter",
        "mode": "lines",
        "name": "Noiseless BOLD",
        "x": time.tolist(),
        "y": [float(f"{value:.3g}") for value in data_clean],
        "line": {"color": GRAY, "width": 1.5},
    }
    steps = [
        {
            "method": "restyle",
            "args": [{"visible": [j == step for j in range(len(keep))] + [True]}],
            "label": f"{lambdas[i]:.1e}" + (" (BIC)" if i == best else ""),
        }
        for step, i in enumerate(keep)
    ]
    axis = {"showline": True, "linecolor": "#888888", "ticks": "outside", "zeroline": False}
    layout = {
        "font": {"family": "Inter, Helvetica Neue, Arial, sans-serif", "color": "#333333"},
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "hovermode": "x unified",
        "margin": {"l": 70, "r": 20, "t": 50, "b": 40},
        "legend": {"orientation": "h", "x": 1, "xanchor": "right", "y": 1.02, "yanchor": "bottom"},
        "shapes": [
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "layer": "below",
                "x0": start - 0.5,
                "x1": stop - 0.5,
                "y0": 0,
                "y1": 1,
                "fillcolor": LAVENDER,
                "opacity": 0.6,
                "line": {"width": 0},
            }
            for start, stop in blocks
        ],  # fmt: skip
        "xaxis": {**axis, "title": {"text": "Time (s)"}, "anchor": "y2", "range": [-5, n_scans]},
        "yaxis": {**axis, "title": {"text": "BOLD (a.u.)"}, "domain": [0.56, 1]},
        "yaxis2": {**axis, "title": {"text": "Estimate (a.u.)"}, "domain": [0, 0.48]},
        "sliders": [
            {
                "active": int(np.flatnonzero(keep == best)[0]),
                "currentvalue": {"prefix": "λ = "},
                "pad": {"t": 60},
                "activebgcolor": PURPLE,
                "bgcolor": LAVENDER,
                "bordercolor": LAVENDER,
                "ticklen": 0,
                "minorticklen": 0,
                "font": {"color": "rgba(0,0,0,0)"},
                "steps": steps,
            }
        ],
    }
    layout["sliders"][0]["currentvalue"]["font"] = {"color": "#333333", "size": 14}
    name = path.stem
    figure = json.dumps({"data": [*estimates, clean], "layout": layout}, separators=(",", ":"))
    # A script instead of a JSON file, so that the page also works when opened from disk
    path.write_text(
        f"window.pyspfmFigures=window.pyspfmFigures||{{}};\nwindow.pyspfmFigures.{name}={figure};\n"
    )
    print(f"{name}: {len(keep)} steps, BIC lambda {lambda_opt:.2e}")


if __name__ == "__main__":
    plt.style.use(Path(__file__).with_name("pyspfm.mplstyle"))

    fig, ax = plt.subplots(figsize=(9, 3))
    shade_blocks(ax)
    ax.plot(time, data, color=GRAY, linewidth=0.8, label="Simulated BOLD")
    ax.plot(time, data_clean, color=TEAL, label="Without noise")
    ax.set(xlabel="Time (s)", ylabel="BOLD (a.u.)")
    finish(fig, ax, "simulation.png")

    slider_figure(False, DOCS / "_static" / "regularization_spike.js")
    slider_figure(True, DOCS / "_static" / "regularization_block.js")

    model = StabilitySelection(tr=tr, n_lambdas=100, n_surrogates=100, n_jobs=-1)
    model.fit(data[:, np.newaxis])
    auc = model.selection_frequency_[:, 0]

    for thresholded in (False, True):
        fig, ax = plt.subplots(figsize=(9, 3))
        shade_blocks(ax)
        shown = np.where(auc >= THRESHOLD, auc, 0) if thresholded else auc
        ax.vlines(time, 0, shown, color=PURPLE, linewidth=1.3, label="AUC")
        ax.axhline(THRESHOLD, color=ORANGE, linestyle="--", linewidth=1.2, label="Threshold")
        ax.set(xlabel="Time (s)", ylabel="AUC", ylim=(0, auc.max() * 1.05))
        finish(fig, ax, "auc_thresholded.png" if thresholded else "auc.png")
    inside = onsets[auc >= THRESHOLD].mean()
    print(f"{(auc >= THRESHOLD).sum()} scans above {THRESHOLD}, {inside:.0%} inside a true block")

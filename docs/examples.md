# Examples

## Recovering known events

The simplest way to check a deconvolution is to simulate a signal in which you know when every event happened. This example places eight brief events in a 400-second run, convolves them with the SPM hemodynamic response function (HRF) and adds noise. `SparseDeconvolution` gets the BOLD signal, but not the timing of the events.

The simulated signal is built on a fine time grid instead of with the matrix that the model uses, so that the test does not assume its own answer.

```{image} charts/recover_events.png
:alt: Simulated BOLD signal with the fitted signal, and the true events with the estimated activity
```

```{literalinclude} examples/recover_events.py
:language: python
:end-before: "# Plot"
```

````{dropdown} Plotting code
```{literalinclude} examples/recover_events.py
:language: python
:start-at: "# Plot"
```
````

All eight events are found at the right volume. Three things are worth noticing:

- **There are small false positives.** The estimates near 275 s follow a noise peak that looks like a hemodynamic response. A higher noise level gives more of them.
- **Amplitudes are approximate.** An event is sometimes split over two neighboring volumes, which lowers its peak.
- **Negative estimates are possible.** Use `positive=True` with one of the FISTA criteria if you only expect positive events.

Change `scale` in the simulation to see how the estimates get worse as noise increases.

(finding-pictures)=
## Finding when a person saw pictures

This example uses real data and hides the timings from the model. In the Haxby dataset, which nilearn downloads for you (about 300 MB), a person looked at blocks of pictures of faces, houses and objects, with rest in between. Can `SparseDeconvolution` tell when the pictures were on the screen?

Two choices matter here:

- **The block model.** Each block lasts more than 20 seconds, so the activity is sustained rather than brief. With `block_model=True` and `debias=False`, the model estimates the changes in activity, and their running sum is the activity.
- **Voxels chosen with other runs.** The signal is the mean of the 100 voxels that respond most to pictures in the other 11 runs. The timings of the run that is deconvolved are only used to check the result.

```{image} charts/hidden_timings.png
:alt: Measured BOLD signal with the fit, and the estimated activity rising during each block of pictures
```

```{literalinclude} examples/hidden_timings.py
:language: python
:end-before: "# Plot"
```

````{dropdown} Plotting code
```{literalinclude} examples/hidden_timings.py
:language: python
:start-at: "# Plot"
```
````

The estimated activity rises and falls with the pictures. Keep in mind that:

- **The estimate starts early.** It begins about two volumes before the pictures in the dataset's labels. Part of the reason is that the labels give one value per volume, and mark most blocks a little later than the event times of the same study on OpenNeuro. The model also assumes the same HRF for everyone, and a person's own response can be faster. The script prints the correlation with the pictures as it is, and with the shift that works best in the other runs.
- **It doesn't work equally well in every run.** With that shift, the correlation is above 0.7 in most of the 12 runs, but only 0.56 in run 9 and 0.36 in run 8. Without it, the correlation is about 0.4 in most runs.
- **The height has no absolute zero.** The mean of the signal was removed, so rest appears below zero.

### Mapping the activity of the whole brain

The same model can run on every voxel, which gives an activation map for each volume. This script deconvolves the whole brain in the first run, without the timings. The timings are only used after the deconvolution, to choose which volumes to show and average.

For comparison, the maps on the right come from a general linear model (GLM). The GLM is told when the pictures were on the screen, and maps the voxels whose signal was higher during pictures than during rest. Each row compares similar amounts of data:

- **Top:** one volume in the middle of the first block of pictures, next to a GLM that has a separate regressor for each block and shows the first one.
- **Bottom:** the average of the volumes in the middle of all eight blocks, next to a GLM of all the blocks together.

```{image} charts/activation_maps.png
:alt: Brain maps of the activity estimated by pySPFM at one moment and on average over eight blocks, next to the GLM maps of the first block and of all the blocks
```

The activity of each voxel is shown relative to its mean over the run and divided by the standard deviation (SD) of its residuals, which are the BOLD signal minus the fitted signal. This stops noisy voxels from dominating the map. The values are not z-scores, so they can't be compared directly with the z values of the GLM. Each map has its own color scale and cutoff, which were chosen for display: ±2 for the single moment, ±1 for the average because averaging lowers the peaks, ±3 for the GLM of one block and ±4 for the GLM of all the blocks.

```{literalinclude} examples/activation_maps.py
:language: python
:end-before: "# Plot the first block"
```

````{dropdown} Plotting code
```{literalinclude} examples/activation_maps.py
:language: python
:start-at: "# Plot the first block"
```
````

Two things help to read the maps:

- **Single moments are noisy.** Some blocks give clearer maps than others. The script prints how similar the map of every moment is to the GLM of the same block and to the GLM of the whole run.
- **The average is closer to the GLM of the whole run.** Both combine all eight blocks. Their correlation over the voxels of the brain is 0.91.

## Choosing a method

Two choices matter most: the model of the activity, and the way to select volumes. This example compares the options on simulated signals, in which the true activity is known. Each simulation is repeated 50 times with new noise. The figures show the first repeat, and the numbers are averages over all of them.

| Your question | Try |
|---|---|
| Is the activity brief, such as single events? | Spike model, `block_model=False` (default) |
| Does the activity last for many volumes? | Block model, `block_model=True` |
| Do you want few false detections and a fast result? | `criterion="bic"` (default) |
| Does BIC miss activity that you expect? | `criterion="mad"` |
| Do you want to avoid choosing a single $\lambda$? | `StabilitySelection` |

### Spike or block model

Both models are fitted to a signal with brief events and to a signal with long blocks, using BIC.

```{image} charts/choosing_a_model.png
:alt: True and estimated activity for brief events and long blocks, with the spike model and the block model
```

| Correlation with the true activity | Spike model | Block model |
|---|---|---|
| Brief events | **0.85** | 0.05 |
| Long blocks | 0.53 | **0.92** |

Each model works best on the activity that it was made for:

- **The spike model breaks blocks into pieces.** It finds roughly when the blocks happen, but not their shape or height.
- **The block model misses brief events.** It needs two changes, an onset and an offset, to describe each event. At this noise level, BIC prefers an almost flat estimate.

### BIC, MAD or stability selection

The spike model is fitted to the signal with brief events in three ways. Stability selection gives an area under the curve (AUC) for every volume instead of an estimate, so it needs a threshold. Here, the threshold is the 95th percentile of the AUC in simulated signals that contain only noise.

```{image} charts/choosing_a_criterion.png
:alt: Activity estimated with BIC and with MAD, and the AUC of stability selection with its threshold, for the same signal with eight brief events
```

| | Events found (of 8) | False volumes (of 176) |
|---|---|---|
| BIC | 7.9 | 2.3 |
| MAD | 8.0 | 46.9 |
| Stability selection | 7.6 | 0.7 |

An event counts as found if its volume or one of its neighbors is selected. The 176 volumes that are not next to an event should not be selected, so any selected there are false.

- **BIC is a good start.** It finds nearly all the events with few false volumes.
- **MAD selects many more volumes.** Most of the false ones are small, so look at the size of the estimates and not only at which volumes are selected.
- **Stability selection is the strictest here.** It is also the slowest, and the result depends on the threshold. Its results change slightly between runs, because it subsamples the data at random.

These numbers are for one noise level and for noise without any structure. Real data can behave differently. In {ref}`the example with pictures <finding-pictures>`, MAD is used because BIC selected nothing in many voxels.

```{literalinclude} examples/choosing_a_method.py
:language: python
:end-before: "# Plot the first repeat"
```

````{dropdown} Plotting code
```{literalinclude} examples/choosing_a_method.py
:language: python
:start-at: "# Plot the first repeat"
```
````

## Understanding the Impact of Regularization Parameter Selection

The following example shows the effects of the selection of the regularization parameter on the estimated coefficients. A simulated signal was generated using a variety of block and spike activation patterns, and adding gaussian noise. The regularization path was solved using the LARS algorithm for both the spike and block models.

```{note}
This example uses functions from `pySPFM._solvers` to get the whole regularization path. They are internal and can change between versions. To analyze your data, use the estimators described in {doc}`usage`.
```

```python
import numpy as np
from pySPFM._solvers.hrf_generator import HRFMatrix

n_scans = 760
tr = 1

noise_level = 1.5

onsets = np.zeros(n_scans)

hrf_generator = HRFMatrix(te=[0], block=False)
hrf = hrf_generator.generate_hrf(tr=tr, n_scans=n_scans).hrf_

onsets = np.zeros(n_scans)
onsets[20:24] = 1
onsets[50:64] = 1
onsets[67:72] = 1
onsets[101:124] = 1
onsets[133:140] = 1
onsets[311:324] = 1
onsets[372:374] = 1
onsets[420:424] = 1
onsets[450:464] = 1
onsets[467:472] = 1
onsets[501:524] = 1
onsets[550:564] = 1
onsets[567:572] = 1
onsets[601:624] = 1
onsets[660:664] = 1
onsets[701:714] = 1
onsets[730:744] = 1

rng = np.random.default_rng(42)
data_clean = np.dot(hrf, onsets)
data = data_clean + rng.normal(0, noise_level, data_clean.shape)
data = data - np.mean(data)
data = data/np.sqrt(np.sum(data**2, axis=0))
```

Here is a look at the simulated signal:

```{image} charts/simulation.png
:alt: Simulated signal
```

### Spike model

The following code snippet shows how to solve the regularization path using the spike model:

```python
from pySPFM._solvers.hrf_generator import HRFMatrix
from pySPFM._solvers.lars import solve_regularization_path

n_scans = 760
tr = 1
hrf_generator = HRFMatrix(te=[0], block=False)
hrf = hrf_generator.generate_hrf(tr=tr, n_scans=n_scans).hrf_

_, lambda_opt, coef_path, lambdas = solve_regularization_path(hrf, data, n_scans)
```

The estimates of activity-inducing signal for each value of $\lambda$ in the regularization path are shown on the plot below[^1]. Move the slider to see the effect of the regularization parameter on the estimated coefficients.

<div class="iframe-container">
    <div id="plotly-figure-spike" style="width:100%;height:600px;"></div>
</div>

<script src="_static/regularization_spike.js"></script>
<script>
window.addEventListener('load', function() {
    var figure = window.pyspfmFigures.regularization_spike;
    Plotly.newPlot('plotly-figure-spike', figure.data, figure.layout, {responsive: true, displaylogo: false});
});
</script>

You can see how the maximum value of $\lambda$ returns no estimates, while the lowest value overfits the data. The estimated spikes capture the moment the BOLD response starts. Remember that the value of $\lambda$ has to be selected carefully to obtain a good balance between bias and variance. You can do so by selecting the estimates that minimize the Bayesian Information Criterion (BIC) or the Akaike Information Criterion (AIC) for example.

### Block model

The same can be done for the block model:

```python
from pySPFM._solvers.hrf_generator import HRFMatrix
from pySPFM._solvers.lars import solve_regularization_path

n_scans = 760
tr = 1
hrf_generator = HRFMatrix(te=[0], block=True)
hrf = hrf_generator.generate_hrf(tr=tr, n_scans=n_scans).hrf_

_, lambda_opt, coef_path, lambdas = solve_regularization_path(hrf, data, n_scans)
```

Remember that with the block model, the sparsity constraint is applied to the derivative of the activity-inducing signal, which allows us to obtain the innovation signal. These estimates of the innovation signal are visible on the plot below. Move the slider to see the effect of the regularization parameter on the estimated coefficients.

<div class="iframe-container">
    <div id="plotly-figure-block" style="width:100%;height:600px;"></div>
</div>

<script src="_static/regularization_block.js"></script>
<script>
window.addEventListener('load', function() {
    var figure = window.pyspfmFigures.regularization_block;
    Plotly.newPlot('plotly-figure-block', figure.data, figure.layout, {responsive: true, displaylogo: false});
});
</script>

You can see that the innovation signal captures the instances where the BOLD response starts and ends. Once again, the value of $\lambda$ has to be selected carefully to obtain a good balance between bias and variance.

## What do AUC time series look like?

To avoid having to select the regularization parameter manually, we can use the Stability Selection method. This method works by subsampling the data multiple times and solving the regularization path for each subsample. You can think of it as a cross-validation approach. This process provides a snapshot of which time points are selected more frequently. For each value of lambda, the method calculates the probability that every time point has a non-zero coefficient, based on how often it is selected across all runs. These probability curves (one per time point) are then used to calculate the area under the curve (AUC). The AUC serves as a proxy for how likely a time point is to have a non-zero coefficient across all possible lambdas, and therefore to be truly non-zero. The following code snippet shows how to use the Stability Selection method:

```python
from pySPFM import StabilitySelection

model = StabilitySelection(tr=tr, n_lambdas=100, n_surrogates=100)
model.fit(data[:, np.newaxis])

auc = model.selection_frequency_[:, 0]
```

The AUC time series for the spike model is shown below:

```{image} charts/auc.png
:alt: Stability Selection results
```

By definition, the AUC time series cannot have zero values. However, that will only happen if the entire space of the regularization path is explored; i.e., if all the regularization parameters are considered. This means that we still have to apply a threshold to the AUC time series to obtain the final estimates. One way to do this is to select a region of the brain where you do not expect to see any activity, like the deep white matter. Assuming you have run stability selection throughout the brain, you can calculate the histogram of AUC values in the deep white matter (you can just erode the white matter mask to make it deep enough). You can then use the 95th percentile (or 99th, depending on how strict or sparse you want your estimates to be) of this histogram as a threshold throughout the brain.

Here is what the thresholded AUC time series would look like if we thresholded the AUC time series above with a 0.15 threshold:

```{image} charts/auc_thresholded.png
:alt: Thresholded Stability Selection results
```

## Stability selection from start to finish

This example goes through all the steps with image files, as you would do with your own data. The simulated image has 50 gray matter voxels with the same eight brief events, and 50 white matter voxels that contain only noise.

1. **Calculate the AUC** of every voxel and volume with `StabilitySelection`.
2. **Set the threshold** from the white matter, where no activity is expected. The volumes with an AUC over its 95th percentile are kept.
3. **Estimate the activity** of the volumes that were kept, with least squares.

`auc_to_estimates` does steps 2 and 3. It needs two masks: one of the brain, and one of the region that sets the threshold.

```{image} charts/stability_selection_steps.png
:alt: AUC of one voxel with the threshold from the white matter, the activity estimated for that voxel, and the activity of all the voxels
```

```{literalinclude} examples/stability_selection.py
:language: python
:end-before: "# Plot"
```

````{dropdown} Plotting code
```{literalinclude} examples/stability_selection.py
:language: python
:start-at: "# Plot"
```
````

The percentile sets the balance between missing events and keeping noise:

| Percentile | Events found (of 8) | False volumes per gray matter voxel | Volumes kept per white matter voxel |
|---|---|---|---|
| 90 | 8.0 | 3.8 | 20 |
| 95 | 7.7 | 0.5 | 10 |
| 99 | 4.6 | 0.0 | 2 |

Three things to keep in mind:

- **Voxels without activity are never empty.** With the 95th percentile, 5% of the volumes in the white matter are kept by definition, which is 10 of 200. In the figure, they are scattered over time and mostly small, while the true events line up across voxels.
- **Look for activity that agrees across voxels.** A single volume in a single voxel can be noise, such as the isolated points between the events in the bottom panel.
- **Choose the region with care.** The threshold is only as good as the region it comes from. If the region contains activity, the threshold will be too high.

The numbers change slightly between runs, because stability selection subsamples the data at random. With real data, erode the white matter mask so that it doesn't include voxels next to gray matter.

(multi-echo-example)=
## Multi-echo or single-echo data

If you acquired several echoes, there are three ways to use them. This example simulates 100 voxels with the same eight brief events at three echo times, and compares:

1. **One echo.** Only the second echo (38.5 ms) goes into the model, as if the data were single-echo.
2. **The optimal combination.** The three echoes are averaged with weights that depend on T2*, and the average goes into the single-echo model.
3. **The multi-echo model.** The three echoes go into the model one after the other in time, with their echo times in `te`. The model expects the BOLD signal to grow with the echo time.

The data are in percent signal change. The events change the signal by 1% at the second echo, and the noise of that echo has a standard deviation of 0.5%.

```{image} charts/multi_echo.png
:alt: Estimated activity with the second echo, the optimal combination and the multi-echo model, for one voxel and for all the voxels
```

```{literalinclude} examples/multi_echo.py
:language: python
:end-before: "# Plot"
```

````{dropdown} Plotting code
```{literalinclude} examples/multi_echo.py
:language: python
:start-at: "# Plot"
```
````

The panels on the left show one voxel. The panels on the right show all of them: purple is activity in the direction of the events, and orange is activity in the opposite direction.

| Data | Events found (of 8) | False volumes per voxel |
|---|---|---|
| Second echo | 2.9 | 0.4 |
| Optimal combination | 7.0 | 1.9 |
| Multi-echo model | 7.4 | 4.2 |

- **Using all the echoes finds many more events.** Both ways of using the three echoes find more than twice as many events as the second echo alone.
- **The multi-echo model finds slightly more events than the optimal combination, but also more false ones.** Its advantage is the unit of the estimates.
- **The multi-echo model estimates changes in R2\*.** They don't depend on the echo times, so you can compare them between acquisitions. The code converts `coef_` to 1/s, which is only valid if the data are in percent signal change.
- **Activations are negative.** R2* goes down when the BOLD signal goes up, so the vertical axis of the bottom panel is flipped.
- **Neither option replaces denoising.** An artifact that changes all the echoes by the same percentage, such as one caused by motion, can still appear as activity. Clean the data before the deconvolution, for example with [tedana](https://tedana.readthedocs.io).

The simulation has only noise from the scanner, which is independent between echoes. In real data, part of the noise is physiological and shared by all the echoes, so expect a smaller gain.

[^1]: The sliders show the noiseless BOLD signal above the estimates. The shaded areas are the simulated periods of activity. The slider starts at the value of $\lambda$ that minimizes the BIC. The figures of this section and the next one are made with [regularization_path.py](https://github.com/Paradigm-Free-Mapping/pySPFM/blob/main/docs/examples/regularization_path.py).

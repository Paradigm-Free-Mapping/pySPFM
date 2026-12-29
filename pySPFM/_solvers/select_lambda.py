"""Selection of the regularization parameter lambda for the deconvolution."""

import numpy as np
from pywt import wavedec
from scipy.stats import median_abs_deviation


def _estimate_noise(y):
    """Estimate the standard deviation of the noise of each voxel from wavelet coefficients."""
    _, cd1 = wavedec(y, "db3", level=1, axis=0)
    # scale="normal" already divides the MAD by 0.6745, so no further scaling is needed
    return median_abs_deviation(cd1, scale="normal")


def _sum_echoes(hrf, y):
    """Sum the echoes with the weights that they have in the product of the HRF and the data."""
    nt = hrf.shape[1]
    norms = np.linalg.norm(np.reshape(hrf, (-1, nt, nt)), axis=(1, 2))
    return np.tensordot(norms / norms[0], np.reshape(y, (-1, nt, *y.shape[1:])), axes=1)


def select_lambda(hrf, y, criterion="ut", factor=1, pcg=0.7, lambda_echo=-1):
    r"""Criteria to select regularization parameter lambda.

    Parameters
    ----------
    hrf : (E x T) ndarray
        Matrix containing shifted HRFs in its columns. E stands for the number of volumes times
        the number of echo-times.
    y : (T x S) ndarray
        Matrix with fMRI data provided to pySPFM.
    criterion : str, optional
        Criteria to select regularization parameter lambda, by default "ut".
    factor : int, optional
        Factor by which to multiply the value of lambda, by default 1
        Only used when 'factor' criterion is selected.
    pcg : str, optional
        Percentage of maximum lambda possible to use, by default '0.7'
        Only used when 'pcg' criterion is selected.
    lambda_echo : int, optional
        Echo to estimate the noise from, counted from 1. By default -1, which calculates lambda
        from the noise of all the echoes. The estimate that 'mad_update' compares with the
        residuals is always from a single echo, the last one by default.

    Returns
    -------
    lambda_selection : ndarray
        Value of the regularization parameter lambda for each voxel.
    update_lambda : bool
        Whether to update lambda after each iteration until it converges to the MAD estimate
        of the noise.
    noise_estimate : ndarray
        MAD estimate of the noise in the echo given by `lambda_echo`.

    Notes
    -----
    With multi-echo data, lambda is compared with the sum of the echoes weighted by their echo
    times, because the HRF of each echo is scaled by its echo time. The noise is estimated from
    that same sum, so that a criterion is as strict as with single-echo data.

    The criteria to select the regularization parameter lambda are:

    - 'ut': universal threshold.
        :math:`{\\lambda} = {\\sigma} * \\sqrt{2 * \\log(T)}`, where :math:`{\\sigma}` is the
        median absolute deviation of the estimated level of noise, T is the number of TRs and
        log is the natural logarithm.
    - 'lut' : lower universal threshold.
        :math:`\\lambda = \\sigma * \\sqrt{2 * \\log(T) - \\log(1 + 4 * \\log(T))}`, where
        :math:`\\sigma` is the median absolute deviation of the estimated level of noise and T is
        the number of TRs.
    - 'mad' : median absolute deviation.
        Calculate lambda as the median absolute deviation of fine-scale wavelet
        coefficients (Daubechies, order 3). For more information,
        see Karahanoglu et al. (2013).
    - 'mad_update' : updating median absolute deviation.
        Median absolute deviation of the estimated level of the noise that gets
        updated every few iterations, until the residuals match that level
        (see Karahanoglu et al. 2013):
        :math:`\\lambda_{n+1} = {\\frac{N \\sigma}{\\frac{1}{2} \\|
        \\mathbf{y} - \\mathbf{Hs} \\|_2^2 \\lambda_n}}`.
    - 'pcg' : percentage of the maximum lambda possible to use as lambda.
        :math:`\\lambda = \\textrm{pcg} * \\lambda_{max}`,
        where :math:`\\lambda_{max}= \\| \\mathbf{H}^T \\mathbf{y} \\|_{\\infty}` and
        :math:`0 \\leq \\textrm{pcg} \\leq 1`
    - 'factor' : factor of the estimate of the level of noise to use as lambda.
        :math:`\\lambda = \\textrm{factor} * \\sigma, with 0 \\leq \\textrm{factor} \\leq 1`
    """
    update_lambda = False
    nt = hrf.shape[1]

    y_all = y
    y_sum = None
    if hrf.shape[0] > nt:
        if lambda_echo == -1:
            y_sum = _sum_echoes(hrf, y)
            y = y[-nt:, :]
        else:
            y = y[(lambda_echo - 1) * nt : lambda_echo * nt, :]

    noise_estimate = _estimate_noise(y)
    # Noise at the scale of lambda
    noise = noise_estimate if y_sum is None else _estimate_noise(y_sum)

    if criterion == "mad":
        lambda_selection = noise
    elif criterion == "mad_update":
        lambda_selection = noise_estimate
        update_lambda = True
    elif criterion == "ut":
        lambda_selection = noise * np.sqrt(2 * np.log(nt))
    elif criterion == "lut":
        lambda_selection = noise * np.sqrt(2 * np.log(nt) - np.log(1 + 4 * np.log(nt)))
    elif criterion == "factor":
        lambda_selection = noise * factor
    elif criterion == "pcg":
        if pcg is None:
            raise ValueError("You must select a percentage to use the percentage criterion.")
        max_lambda = np.max(np.abs(np.dot(hrf.T, y_all)), axis=0)
        lambda_selection = max_lambda * pcg
    elif criterion == "eigval":
        random_signal = np.random.normal(loc=0.0, scale=np.mean(noise), size=y.shape)
        s = np.linalg.svd(random_signal, compute_uv=False)
        lambda_selection = s[0]

    return lambda_selection, update_lambda, noise_estimate

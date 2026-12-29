"""Least Angle Regression (LARS) method for deconvolution."""

import logging

import numpy as np
from sklearn.linear_model import lars_path

from pySPFM._solvers.fista import fista

LGR = logging.getLogger("GENERAL")


def criterion_weights(n_obs, criterion="bic"):
    """Return the weights of the two terms of the model selection criterion.

    The criterion is ``n_obs * log(residuals) + penalty * non_zero_count``.

    Parameters
    ----------
    n_obs : int
        Number of observations, i.e. the number of scans times the number of echoes
    criterion : str, optional
        "bic" or "aic", by default "bic"

    Returns
    -------
    n_obs : int
        Weight of the logarithm of the residual sum of squares
    penalty : float
        Penalty for each non-zero coefficient
    """
    if criterion == "bic":
        return n_obs, np.log(n_obs)
    if criterion == "aic":
        return n_obs, 2
    raise ValueError(f"criterion must be 'bic' or 'aic', got {criterion!r}.")


def select_optimal_lambda(residuals, non_zero_count, n_obs, criterion="bic"):
    """Select optimal lambda based on the model selection criterion (BIC and AIC).

    Parameters
    ----------
    residuals : ndarray
        Residuals of the model
    non_zero_count : ndarray
        Number of non-zero coefficients for each lambda
    n_obs : int
        Number of observations, i.e. the number of scans times the number of echoes
    criterion : str, optional
        Criterion to find the optimal solution, by default "bic"

    Returns
    -------
    index_optimal_lambda : int
        Index of the optimal lambda
    """
    n_obs, penalty = criterion_weights(n_obs, criterion)
    optimization_curve = n_obs * np.log(residuals) + penalty * non_zero_count

    # Optimal lambda is given by the minimum of the optimization curve
    idx_optimal_lambda = np.argmin(optimization_curve)

    return idx_optimal_lambda


def solve_regularization_path(x, y, n_lambdas, criterion="bic", use_fista=False, regressors=None):
    """Solve the regularization path with the LARS algorithm.

    Parameters
    ----------
    x : ndarray
        Design matrix
    y : ndarray
        Voxel time-series
    n_lambdas : int
        Number of lambdas to be tested
    criterion : str, optional
        Criterion to find the optimal solution, by default "bic"
    use_fista : bool, optional
        Whether to use FISTA in favor of LARS to solve the regularization path.
    regressors : ndarray
        Matrix with regressors to be included in the deconvolution. Regressors are NOT
        included in the regularization step. By default None.

    Returns
    -------
    coef_path : ndarray
        Estimates of the coefficients for the optimal lambda
    lambdas : ndarray
        Lambda of the optimal solution
    """
    if regressors is not None and not use_fista:
        raise ValueError("Regressors are only supported when use_fista=True")

    n_scans = x.shape[1]

    # If y is a vector, add a dimension to make it a matrix
    if y.ndim == 1:
        y = y[:, np.newaxis]

    # Initialize variables to store the results
    coef_path = np.zeros((n_scans, n_lambdas))
    lambdas = np.zeros((n_lambdas,))

    # LARS path
    if use_fista:
        # Calculate the maximum lambda possible
        max_lambda = abs(np.dot(x.T, y)).max()

        # Calculate the lambda values in a log scale from 0.05 to 0.95 percent
        # of the maximum lambda if the maximum lambda is not zero.
        lambdas = np.geomspace(0.05 * max_lambda, 0.95 * max_lambda, n_lambdas)

        for lambda_id, lambda_val in enumerate(lambdas):
            coef_temp, _ = fista(x, y, lambda_=lambda_val, regressors=regressors)
            coef_path[:, lambda_id] = np.squeeze(coef_temp)
    else:
        lambdas_temp, _, coef_path_temp = lars_path(
            x,
            np.squeeze(y),
            method="lasso",
            Gram=np.dot(x.T, x),
            Xy=np.dot(x.T, np.squeeze(y)),
            max_iter=n_lambdas - 1,
            eps=1e-9,
        )

        # Store the results
        coef_path[:, : len(lambdas_temp)] = coef_path_temp
        lambdas[: len(lambdas_temp)] = lambdas_temp

    # Compute residuals for model selection criterion (BIC and AIC)
    residuals = np.sum((np.repeat(y, n_lambdas, axis=-1) - np.dot(x, coef_path)) ** 2, axis=0)

    if criterion == "stability":
        optimal_lambda = lambdas
        coefs = coef_path
    else:
        optimal_lambda_idx = select_optimal_lambda(
            residuals, np.count_nonzero(coef_path, axis=0), x.shape[0], criterion
        )
        optimal_lambda = lambdas[optimal_lambda_idx]
        coefs = coef_path[:, optimal_lambda_idx]

    return coefs, optimal_lambda, coef_path, lambdas

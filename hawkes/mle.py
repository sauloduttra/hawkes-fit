"""Maximum-likelihood estimation of Hawkes parameters via scipy.

Estimate (mu, alpha, beta) by maximizing log-likelihood subject to:
  - mu, alpha, beta > 0
  - alpha < beta  (stationarity, branching ratio < 1)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hawkes.core import HawkesParams, log_likelihood


@dataclass(frozen=True)
class MLEResult:
    params:          HawkesParams
    log_likelihood:  float
    n_iter:          int
    converged:       bool


def fit_mle(events: np.ndarray, T: float,
            x0: tuple[float, float, float] = (1.0, 0.5, 1.0),
            verbose: bool = False) -> MLEResult:
    """MLE fit of (mu, alpha, beta) given observed event times on [0, T].

    Uses scipy.optimize.minimize with L-BFGS-B + bounds.  Initial point
    `x0` is a sensible default; pass a better guess if you have one.
    """
    from scipy.optimize import minimize

    events = np.asarray(events, dtype=float)

    def neg_ll(params_vec: np.ndarray) -> float:
        mu, alpha, beta = params_vec
        if alpha >= beta or mu <= 0 or beta <= 0 or alpha < 0:
            return 1e10
        p = HawkesParams(mu=float(mu), alpha=float(alpha), beta=float(beta))
        ll = log_likelihood(events, T, p)
        return -ll if np.isfinite(ll) else 1e10

    bounds = [(1e-6, None), (1e-6, None), (1e-3, None)]
    result = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 200, "ftol": 1e-9})

    mu_hat, alpha_hat, beta_hat = result.x
    return MLEResult(
        params=HawkesParams(mu=float(mu_hat),
                            alpha=float(alpha_hat),
                            beta=float(beta_hat)),
        log_likelihood=float(-result.fun),
        n_iter=int(result.nit),
        converged=bool(result.success),
    )

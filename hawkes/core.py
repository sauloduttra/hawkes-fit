"""Univariate Hawkes process — Hawkes 1971.

Self-exciting point process with conditional intensity:

    lambda(t) = mu + alpha * sum_{t_i < t} exp(-beta * (t - t_i))

where:
    mu     >= 0   baseline intensity (Poisson "background" rate)
    alpha  >= 0   excitation magnitude (each event triggers more events)
    beta   >  0   decay rate of excitation

Stability condition (branching ratio < 1):

    n = alpha / beta  <  1

If n >= 1 the process is non-stationary and intensity explodes.

The unconditional mean intensity (when stationary):

    E[lambda] = mu / (1 - n) = mu * beta / (beta - alpha)

Headline applications:
  - Market-microstructure order arrival modeling (clustered events)
  - Earthquake aftershock sequences
  - Social-media cascade prediction
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HawkesParams:
    mu:    float    # baseline
    alpha: float    # excitation
    beta:  float    # decay

    @property
    def branching_ratio(self) -> float:
        """n = alpha / beta. Process is stationary iff n < 1."""
        return self.alpha / self.beta if self.beta > 0 else float("inf")

    @property
    def is_stationary(self) -> bool:
        return self.branching_ratio < 1.0

    @property
    def mean_intensity(self) -> float:
        """E[lambda] = mu / (1 - n) for stationary process."""
        if not self.is_stationary:
            return float("inf")
        return self.mu / (1.0 - self.branching_ratio)


# ---------------------------------------------------------------------------
#  Conditional intensity
# ---------------------------------------------------------------------------

def intensity_at(t: float, events_before_t: np.ndarray,
                 params: HawkesParams) -> float:
    """lambda(t) = mu + alpha * sum_{t_i < t} exp(-beta * (t - t_i))."""
    if len(events_before_t) == 0:
        return params.mu
    excite = np.exp(-params.beta * (t - events_before_t)).sum()
    return params.mu + params.alpha * excite


# ---------------------------------------------------------------------------
#  Log-likelihood
# ---------------------------------------------------------------------------

def log_likelihood(events: np.ndarray, T: float, params: HawkesParams) -> float:
    """Log-likelihood of observed event times {t_1, ..., t_n} on [0, T]:

        L = sum_i log(lambda(t_i))  -  integral_0^T lambda(s) ds

    With exponential kernel, the integral has a closed form:

        integral lambda(s) ds  =  mu * T
                                + sum_i (alpha / beta) * (1 - exp(-beta * (T - t_i)))
    """
    events = np.asarray(events, dtype=float)
    n = len(events)
    if n == 0:
        return -params.mu * T

    # Term 1: sum of log-intensities at event times
    # Efficient computation using the recursion: R_i = (1 + R_{i-1}) * exp(-beta * (t_i - t_{i-1}))
    log_int = np.zeros(n)
    R = 0.0
    log_int[0] = np.log(params.mu)   # First event: no prior events
    for i in range(1, n):
        R = (1.0 + R) * np.exp(-params.beta * (events[i] - events[i - 1]))
        lam = params.mu + params.alpha * R
        if lam <= 0:
            return -np.inf
        log_int[i] = np.log(lam)

    sum_log = log_int.sum()

    # Term 2: closed-form integral
    integral = params.mu * T + (params.alpha / params.beta) * (
        1.0 - np.exp(-params.beta * (T - events))
    ).sum()

    return sum_log - integral

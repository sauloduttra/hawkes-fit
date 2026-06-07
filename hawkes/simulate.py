"""Simulate a univariate Hawkes process via Ogata's thinning (1981).

Ogata's algorithm:

  1. At time t with current intensity lambda(t), draw a candidate next
     event time tau ~ Exp(lambda_bar) where lambda_bar is an upper
     bound for the intensity over [t, t+tau].
  2. Accept tau with probability lambda(t + tau) / lambda_bar.
     If accepted, the next event is at t + tau.  Otherwise, set
     t = t + tau and repeat.

The intensity bound is updated dynamically.  After accepting, the
intensity jumps by alpha.
"""
from __future__ import annotations

import numpy as np

from hawkes.core import HawkesParams


def simulate(T: float, params: HawkesParams,
             rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulate event times on [0, T] under a univariate Hawkes process.

    Returns a sorted array of event times (possibly empty).
    """
    if rng is None:
        rng = np.random.default_rng()

    if not params.is_stationary:
        raise ValueError(f"Hawkes process is non-stationary "
                         f"(branching ratio = {params.branching_ratio})")

    events: list[float] = []
    t = 0.0
    lam_bar = params.mu                     # current upper bound

    while True:
        # Draw a candidate time
        u = rng.random()
        if u <= 0:
            continue
        tau = -np.log(u) / lam_bar
        t += tau
        if t > T:
            break

        # Compute true intensity at t (just before t)
        if events:
            arr = np.asarray(events)
            decay = np.exp(-params.beta * (t - arr))
            lam_t = params.mu + params.alpha * decay.sum()
        else:
            lam_t = params.mu

        # Accept/reject
        if rng.random() <= lam_t / lam_bar:
            events.append(t)
            lam_bar = lam_t + params.alpha    # jumps by alpha after the event
        else:
            lam_bar = lam_t                    # decay only

    return np.array(events)

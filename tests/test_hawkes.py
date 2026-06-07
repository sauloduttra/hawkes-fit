"""Tests for Hawkes simulation + MLE."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hawkes import HawkesParams, fit_mle, intensity_at, log_likelihood, simulate


# ----- HawkesParams properties -----------------------------------------

def test_branching_ratio_definition():
    """n = alpha / beta."""
    p = HawkesParams(mu=1.0, alpha=0.5, beta=2.0)
    assert math.isclose(p.branching_ratio, 0.25, rel_tol=1e-12)


def test_stationarity_check():
    """Stationary iff branching ratio < 1."""
    assert HawkesParams(mu=1, alpha=0.5, beta=1.0).is_stationary
    assert HawkesParams(mu=1, alpha=0.9, beta=1.0).is_stationary
    assert not HawkesParams(mu=1, alpha=1.0, beta=1.0).is_stationary
    assert not HawkesParams(mu=1, alpha=1.5, beta=1.0).is_stationary


def test_mean_intensity_formula():
    """E[lambda] = mu / (1 - n).

    Hand-check: mu=1, alpha=0.5, beta=1 -> n=0.5 -> E[lambda] = 2."""
    p = HawkesParams(mu=1.0, alpha=0.5, beta=1.0)
    assert math.isclose(p.mean_intensity, 2.0, rel_tol=1e-12)


# ----- Conditional intensity ------------------------------------------

def test_intensity_with_no_events_equals_baseline():
    """lambda(t) = mu when no events have occurred."""
    p = HawkesParams(mu=2.0, alpha=0.5, beta=1.0)
    assert intensity_at(5.0, np.array([]), p) == 2.0


def test_intensity_decays_after_event():
    """Right after an event, intensity is mu + alpha. As t grows, it
    decays back toward mu exponentially."""
    p = HawkesParams(mu=1.0, alpha=2.0, beta=1.0)
    events = np.array([0.0])
    lam_0 = intensity_at(0.001, events, p)
    lam_1 = intensity_at(1.0, events, p)
    lam_5 = intensity_at(5.0, events, p)
    assert lam_0 > lam_1 > lam_5
    # In the limit, intensity returns to mu
    lam_far = intensity_at(20.0, events, p)
    assert abs(lam_far - p.mu) < 0.01


# ----- Simulation: empirical mean intensity converges ------------------

def test_simulated_event_count_matches_expected():
    """For a stationary Hawkes with E[lambda] = mu/(1-n), the expected
    number of events on [0, T] is E[lambda] * T."""
    p = HawkesParams(mu=1.0, alpha=0.4, beta=1.0)
    rng = np.random.default_rng(42)
    T = 10000.0
    events = simulate(T=T, params=p, rng=rng)
    n = len(events)
    expected = p.mean_intensity * T
    # Allow 5% statistical noise
    assert abs(n - expected) / expected < 0.05


def test_simulate_rejects_nonstationary():
    """alpha >= beta is non-stationary -> should refuse to simulate."""
    p = HawkesParams(mu=1.0, alpha=1.5, beta=1.0)
    with pytest.raises(ValueError):
        simulate(T=10.0, params=p)


def test_simulated_events_sorted_and_in_range():
    p = HawkesParams(mu=1.0, alpha=0.3, beta=1.0)
    rng = np.random.default_rng(0)
    T = 100.0
    events = simulate(T=T, params=p, rng=rng)
    assert (events >= 0).all()
    assert (events <= T).all()
    # Sorted
    assert (np.diff(events) >= 0).all()


# ----- Log-likelihood --------------------------------------------------

def test_log_likelihood_finite_for_simulated_events():
    """Sanity: a simulated path should have finite log-likelihood under
    its generating parameters."""
    p = HawkesParams(mu=1.0, alpha=0.4, beta=1.0)
    rng = np.random.default_rng(0)
    events = simulate(T=100.0, params=p, rng=rng)
    ll = log_likelihood(events, T=100.0, params=p)
    assert np.isfinite(ll)


def test_log_likelihood_no_events_equals_minus_mu_T():
    """If no events occurred, L = -mu * T (just the integral)."""
    p = HawkesParams(mu=2.0, alpha=0.5, beta=1.0)
    ll = log_likelihood(np.array([]), T=5.0, params=p)
    assert math.isclose(ll, -10.0, rel_tol=1e-12)


# ----- MLE recovery (the headline test) -------------------------------

def test_mle_recovers_true_parameters_on_long_path():
    """Generate a long Hawkes path with known params, then fit by MLE.
    The estimated parameters should be close to the true ones."""
    true_p = HawkesParams(mu=1.0, alpha=0.4, beta=1.0)
    rng = np.random.default_rng(99)
    T = 5000.0
    events = simulate(T=T, params=true_p, rng=rng)
    res = fit_mle(events, T=T, x0=(0.5, 0.2, 2.0))
    assert res.converged
    # Within ~30% (Hawkes MLE has wide CIs)
    assert abs(res.params.mu    - true_p.mu)    / true_p.mu    < 0.3
    assert abs(res.params.alpha - true_p.alpha) / true_p.alpha < 0.3
    assert abs(res.params.beta  - true_p.beta)  / true_p.beta  < 0.3

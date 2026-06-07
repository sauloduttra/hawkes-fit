# hawkes-fit

Univariate Hawkes self-exciting process from scratch: simulation
(Ogata's thinning 1981), conditional intensity, log-likelihood,
maximum-likelihood estimation.

**11/11 tests passing in 7.8s** — includes a full sim-then-MLE round-trip
recovering μ, α, β within 30% on a 5,000-time-unit simulation.

```python
from hawkes import HawkesParams, simulate, fit_mle

true = HawkesParams(mu=1.0, alpha=0.4, beta=1.0)   # branching ratio = 0.4
events = simulate(T=1000.0, params=true)
fit = fit_mle(events, T=1000.0)
print(fit.params)        # ~HawkesParams(mu=1.0, alpha=0.4, beta=1.0)
```

## What's in here

| Module | Topic |
|---|---|
| `core.py` | `HawkesParams` + branching-ratio properties + closed-form mean intensity + log-likelihood via recursion |
| `simulate.py` | Ogata's thinning (1981) — exact simulation, refuses non-stationary processes |
| `mle.py` | scipy L-BFGS-B MLE with stationarity constraint (α < β) |

## Algebraic identities tested

- Branching ratio `n = α / β` (definition)
- Stationarity iff `n < 1`
- **Mean intensity `E[λ] = μ / (1 − n)`** for stationary process
- Conditional intensity → μ as `t → ∞` after an event (full decay)
- **Empirical event count in simulation matches `E[λ] · T` within 5%** on T=10,000
- Simulator rejects non-stationary inputs (α ≥ β)
- Log-likelihood reduces to `−μT` when no events occur
- **MLE recovers true (μ, α, β) on a long simulated path** (headline test)

## Use case: market microstructure

Order arrival in a limit order book is self-exciting — a buy order often
triggers more buy orders within milliseconds. A univariate Hawkes is
the standard parametric model for clustered point-event arrivals.

The `as-market-maker` repo uses a Hawkes fill model to test
Avellaneda-Stoikov spreads against clustered fills.

## Related repos

- [`as-market-maker`](https://github.com/sauloduttra/as-market-maker) — uses Hawkes fill processes; the `hawkes-fit` toolkit is what *fits* the parameters of those processes on real data
- [`ofi-signal`](https://github.com/sauloduttra/ofi-signal) — order-flow microstructure; complementary signal source

## References

- Hawkes, A. G. (1971). *Spectra of some self-exciting and mutually exciting point processes.*
- Ogata, Y. (1981). *On Lewis' simulation method for point processes.*
- Bowsher, C. (2007). *Modelling security market events in continuous time: Intensity-based, multivariate point process models.*

## License
MIT.

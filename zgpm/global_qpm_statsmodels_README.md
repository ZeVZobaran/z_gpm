# Package-based Global QPM implementation

This is the less-from-scratch implementation of the `Global_QPM.pdf` framework.  It uses mature packages where they are useful, but keeps the mapping from the model equations to the state-space system visible.

Files:

- `global_qpm_statsmodels.py`: implementation.
- This README: usage notes and modeling choices.

## What changed relative to the transparent version

The previous version hand-coded the Kalman filter and smoother.  This version delegates those tasks to `statsmodels.tsa.statespace.MLEModel`, while retaining an explicit QPM transition solver.

The workflow is:

1. Solve the hybrid-expectations fixed point implied by the IS curve, Phillips curve, FX gap equation, and Taylor rule.
2. Build the transition, state-intercept, selection, state-covariance, design, and observation-covariance matrices.
3. Pass those matrices to `statsmodels` for Kalman filtering and smoothing.
4. Add priors, parameter transformations, and MAP estimation in a wrapper class.
5. Optionally call PyMC's generic Metropolis sampler on the resulting Kalman-filter posterior.

## Required data

Quarterly `pandas.DataFrame` with columns:

```text
y, pi, i, s, xstar, fiscal, commodity, i_star, risk, pi_target
```

Conventions:

- `y`: log real GDP.
- `pi`: inflation gap relative to target, not raw inflation.
- `i`: domestic nominal policy rate.
- `s`: log nominal exchange rate.
- `xstar`: trade-weighted external output gap.
- `fiscal`: primary deficit or fiscal impulse.
- `commodity`: commodity-price gap relative to target.
- `i_star`: external policy rate.
- `risk`: external risk premium.
- `pi_target`: inflation target.

Use compatible units for rates and inflation, typically annualized percentage points.  The FX equation applies the `/4` quarterly scaling internally.

## Minimal use

```python
from global_qpm_statsmodels import BayesianGlobalQPM

est = BayesianGlobalQPM(data)

# Starting point in unconstrained parameter space
theta0 = est.default_start_unconstrained()

# Inspect posterior components
lp, parts = est.logposterior_unconstrained(theta0, return_parts=True)
print(lp, parts)

# MAP estimation via scipy; Nelder-Mead is robust but slow.
res = est.fit_map(theta0, maxiter=1000)
print(res.success, res.fun)

# Convert the optimizer result back to named economic parameters
params_hat = est.natural_params_from_unconstrained(res.x)
print(params_hat)

# Smoothed latent states: output gap, neutral rate, potential output, FX gap, etc.
smoothed = est.smooth(res.x)
print(smoothed[["output_gap", "neutral_real_rate", "potential_output", "fx_gap"]])
```

## Optional PyMC posterior sampling

```python
idata = est.sample_pymc(
    start=res.x,
    draws=2000,
    tune=1000,
    chains=2,
    cores=1,
    random_seed=42,
)

natural_draws = est.posterior_draws_to_natural_frame(idata)
print(natural_draws.describe(percentiles=[0.05, 0.5, 0.95]))
```

Because the likelihood is evaluated by Python/statsmodels, the PyMC wrapper uses a custom density and therefore cannot use NUTS.  It uses PyMC's random-walk Metropolis step.  For a final production version, a compiled likelihood or a dedicated state-space Bayesian package would be faster.

## Synthetic smoke test

```python
from global_qpm_statsmodels import make_synthetic_data, BayesianGlobalQPM

data, true_params = make_synthetic_data(T=120, random_seed=42)
est = BayesianGlobalQPM(data)
theta0 = est.default_start_unconstrained()
print(est.logposterior_unconstrained(theta0, return_parts=True))
print(est.smooth(theta0).tail())
```

You can also run:

```bash
python global_qpm_statsmodels.py
```

## Modeling choices

### Hybrid expectations

The source framework defines:

```text
E^H_t z_{t+1} = omega_z E^M_t z_{t+1} + (1 - omega_z) z_{t-1}
```

The model-consistent term requires a law of motion.  The code solves a fixed point: the transition matrix used to form `E^M_t a_{t+1}` must be the same transition matrix implied by the QPM structural equations.

### Exogenous forcing variables

The external output gap, fiscal impulse, commodity gap, external policy rate, risk premium, and inflation target are appended as observed AR(1) states.  This is not because we think their AR(1) laws are economically deep.  It is because model-consistent expectations need a complete transition law.

### Bayesian restrictions

The default supports enforce the central restrictions from the note:

- real-rate-gap effect in the IS curve has the intended sign through `beta4 > 0`;
- the Phillips curve slope satisfies `alpha3 > 0`;
- Taylor principle: `phi_pi > 1`;
- hybrid-expectations weights satisfy `0 <= omega_z <= 1`.

The priors are intentionally weak and easy to edit in `make_param_specs()`.

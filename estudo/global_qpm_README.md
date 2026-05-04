# Global QPM baseline implementation

This repository-style module implements the framework in `Global_QPM.pdf` as a transparent Python state-space model.  It is designed for learning and modification, not just for producing a point estimate.

## What is implemented

The module `global_qpm.py` implements:

1. **The structural QPM block**
   - IS curve for the output gap.
   - Phillips curve for the inflation gap.
   - Exchange-rate gap equation with the `/4` quarterly scaling of annualized interest-rate differentials.
   - Smoothed Taylor-type monetary-policy rule.
   - Hybrid expectations of the form  
     `E^H_t z_{t+1} = omega_z E^M_t z_{t+1} + (1 - omega_z) z_{t-1}`.

2. **Latent-state dynamics**
   - Neutral real rate: AR(1).
   - Potential output: local-trend process with AR(1) potential growth.
   - Equilibrium exchange-rate component: AR(1).

3. **State-space representation**
   - States include `x`, `pi`, `q`, `i`, `rn`, `yp`, `gp`, `sbar`, and six observable forcing variables.
   - The observable forcing variables are appended to the state vector with preliminary AR(1) laws.  This is done so model-consistent expectations are actually well-defined.
   - Measurement equations map observed GDP, inflation gap, policy rate, and exchange rate into the latent state vector.

4. **Bayesian estimation machinery**
   - A Kalman likelihood.
   - Priors/support restrictions using transparent parameter transformations.
   - A simple built-in coordinate-pattern MAP optimizer.
   - A simple random-walk Metropolis-Hastings sampler.
   - A Rauch--Tung--Striebel smoother for latent variables.

## Required input data

The model expects a quarterly `pandas.DataFrame` with these columns:

```text
y, pi, i, s, xstar, fiscal, commodity, i_star, risk, pi_target
```

Conventions:

- `y`: log real GDP.
- `pi`: inflation gap relative to the target, not raw inflation.  If raw annualized inflation is `infl`, set `pi = infl - pi_target` first.
- `i`: domestic nominal policy rate.
- `s`: log nominal exchange rate.
- `xstar`: trade-weighted external output gap.
- `fiscal`: primary deficit or fiscal impulse measure.
- `commodity`: commodity-price gap relative to the inflation target.
- `i_star`: external nominal policy rate.
- `risk`: external risk premium.
- `pi_target`: inflation target.

Interest rates and inflation gaps should be in the same units, typically annualized percentage points.  The FX equation itself applies the `/4` quarterly conversion to the interest-rate differential.

## Minimal usage

```python
import pandas as pd
from global_qpm import GlobalQPM

# data must contain the required quarterly columns listed above
model = GlobalQPM(data)

theta0 = model.default_initial_unconstrained()

# Inspect posterior at the starting point
lp, parts = model.log_posterior(theta0, return_parts=True)
print(lp, parts)

# Find a posterior mode using the built-in transparent optimizer
map_result = model.fit_map(theta0, maxiter=300)
print(map_result.success, map_result.fun)

# Recover smoothed latent variables
smoothed = model.smooth(map_result.x)
print(smoothed[["output_gap", "neutral_real_rate", "potential_output", "fx_gap"]])

# Draw a small posterior sample
# Tune proposal_scale: acceptance rates around 0.2--0.4 are usually workable.
draws = model.sample_mh(
    map_result.x,
    n_draws=2000,
    burn=500,
    proposal_scale=0.03,
    random_seed=42,
)
print(draws.attrs["acceptance_rate"])
print(model.summarize_params(draws))
```

## Synthetic smoke test

The file includes a synthetic data generator:

```python
from global_qpm import make_synthetic_data, GlobalQPM

data, true_params = make_synthetic_data(T=120, random_seed=42)
model = GlobalQPM(data)
theta0 = model.default_initial_unconstrained()
print(model.log_posterior(theta0, return_parts=True))
smoothed = model.smooth(theta0)
```

## Important modeling choices and caveats

1. **Model-consistent expectations require a law of motion.**  The PDF defines `E^M_t z_{t+1}` as the model-consistent expectation.  To make this operational, the code solves a fixed point: the transition law used to form expectations must equal the transition law implied by the structural equations.

2. **Observable forcing variables are appended as states.**  External output gap, fiscal impulse, commodities, external rates, risk, and the inflation target are observed, but expectations still require a process for them.  The baseline code estimates simple AR(1) laws outside the Bayesian loop.  This is easy to modify.

3. **The code estimates gaps, not raw inflation.**  Feed `pi` as inflation minus target.  This makes the Phillips curve match the notation in the note.

4. **This is a baseline.**  It does not yet include the richer BCB-style measurement equations for Nuci, unemployment/employment, and Caged.  The class is structured so those can be added by extending `OBS_NAMES`, `STATE_NAMES`, the observation matrix `H`, and the measurement covariance `V`.

5. **The built-in sampler is pedagogical.**  For serious posterior exploration, validate the model here, then port the log posterior to PyMC/Stan/Numpyro or use a more advanced MCMC backend.

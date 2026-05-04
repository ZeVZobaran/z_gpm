"""
qpm_forecasting.py

Forecasting utilities for the package-oriented Global QPM implementation in
`global_qpm_statsmodels.py`.

The functions in this file are deliberately thin and transparent.  They do not
estimate the model.  They take an already-estimated QPM object and a parameter
vector/dictionary, recover the latest filtered state, and then produce either:

1. an unconditional forecast, where all forcing variables evolve according to
   their AR(1) laws; or
2. a conditional/scenario forecast, where future observed paths are imposed by
   the user and the Kalman filter conditions on them.

The returned forecast table focuses on four macro objects:

    output, inflation, exchange rate, interest rate

For each object, the table reports:

    gap             structural gap forecast
    gap_lower       lower confidence band for the gap
    gap_upper       upper confidence band for the gap
    natural         natural/equilibrium counterpart
    level_forecast  implied level forecast

Conventions inherited from global_qpm_statsmodels.py:

    output level       y  = y^p + x
    inflation level    pi_raw = pi_target + pi
    FX level           s  = sbar + q
    interest-rate level i  = i

For the interest-rate block, this module defines the policy-rate gap as

    i_gap = i - (rn + pi_target),

that is, the nominal policy rate relative to the nominal neutral rate.  This is
not the expected real-rate gap from the IS curve.  If you want the IS real-rate
object, it should be added separately because it requires model-consistent
expectations of next-period policy and inflation.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from global_qpm_statsmodels import (
    BayesianGlobalQPM,
    N_STATE,
    OBS_NAMES,
    STATE_INDEX,
    STATE_NAMES,
    StateSpaceMatrices,
)


# -----------------------------------------------------------------------------
# Forecast-result helpers
# -----------------------------------------------------------------------------

CORE_VARIABLES: Tuple[str, ...] = ("output", "inflation", "fx", "interest_rate")

CORE_OBS: Tuple[str, ...] = ("y", "pi", "i", "s")

# These are the observed forcing variables in the baseline implementation.  In a
# scenario forecast, you normally provide future paths for these.  The conditional
# forecast function also accepts future values for y, pi, i, or s if you want to
# impose them as hard conditioning information.
SCENARIO_COLUMNS: Tuple[str, ...] = tuple(OBS_NAMES)


@dataclass(frozen=True)
class ForecastPaths:
    """Container with raw state and covariance forecast paths.

    Attributes
    ----------
    index : pandas Index
        Future forecast dates/periods.

    states : ndarray, shape (steps, n_state)
        Forecast state means E_T[a_{T+h}].

    state_covs : ndarray, shape (steps, n_state, n_state)
        Forecast state covariances Var_T[a_{T+h}].
    """

    index: pd.Index
    states: np.ndarray
    state_covs: np.ndarray


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------


def _coerce_params(est: BayesianGlobalQPM, params: Any) -> Dict[str, float]:
    """Accept the common parameter objects users have after estimation.

    Parameters may be supplied as:

    * a natural-parameter dict;
    * a pandas Series indexed by parameter names;
    * an unconstrained numpy vector;
    * a scipy OptimizeResult with an `.x` field.

    The returned object is always a natural-parameter dictionary, which is what
    `global_qpm_statsmodels.py` expects when building the state-space matrices.
    """
    if hasattr(params, "x"):
        # scipy.optimize.OptimizeResult from est.fit_map(...)
        return est.natural_params_from_unconstrained(np.asarray(params.x, dtype=float))

    if isinstance(params, pd.Series):
        return {str(k): float(v) for k, v in params.to_dict().items()}

    if isinstance(params, Mapping):
        return {str(k): float(v) for k, v in params.items()}

    # Otherwise interpret as an unconstrained vector.
    return est.natural_params_from_unconstrained(np.asarray(params, dtype=float))



def _future_index_like(data_index: pd.Index, steps: int) -> pd.Index:
    """Construct a future index resembling the historical data index."""
    if steps <= 0:
        raise ValueError("steps must be positive.")

    if isinstance(data_index, pd.PeriodIndex):
        return pd.period_range(data_index[-1] + 1, periods=steps, freq=data_index.freq)

    if isinstance(data_index, pd.DatetimeIndex):
        freq = data_index.freq or pd.infer_freq(data_index)
        if freq is not None:
            offset = pd.tseries.frequencies.to_offset(freq)
            return pd.date_range(data_index[-1] + offset, periods=steps, freq=freq)

    # Fallback: an integer horizon index.
    return pd.RangeIndex(start=1, stop=steps + 1, name="horizon")



def _z_value(interval: float) -> float:
    """Normal critical value for a central confidence/credible interval."""
    if not (0.0 < interval < 1.0):
        raise ValueError("interval must lie strictly between 0 and 1.")
    return NormalDist().inv_cdf(0.5 + interval / 2.0)



def _linear_mean_and_std(
    state: np.ndarray,
    covariance: np.ndarray,
    weights: np.ndarray,
) -> Tuple[float, float]:
    """Mean and standard deviation of a linear combination w'a.

    This is used to compute gap uncertainty for objects that are not single
    states.  For example, the nominal policy gap is

        i - rn - pi_target,

    so its variance is w' P w with weights on i, rn, and pi_target.
    """
    mean = float(weights @ state)
    var = float(weights @ covariance @ weights)
    # Numerical roundoff can make tiny negative variances appear.
    std = float(np.sqrt(max(var, 0.0)))
    return mean, std



def _state_weight(name: str) -> np.ndarray:
    """Return a selector vector for one state."""
    w = np.zeros(N_STATE)
    w[STATE_INDEX[name]] = 1.0
    return w



def _interest_rate_gap_weight() -> np.ndarray:
    """Weights for the nominal policy-rate gap i - (rn + pi_target)."""
    w = np.zeros(N_STATE)
    w[STATE_INDEX["i"]] = 1.0
    w[STATE_INDEX["rn"]] = -1.0
    w[STATE_INDEX["pi_target"]] = -1.0
    return w


# -----------------------------------------------------------------------------
# Turning state forecasts into economically labeled forecast tables
# -----------------------------------------------------------------------------


def _summarize_one_state(
    state: np.ndarray,
    covariance: np.ndarray,
    z: float,
) -> Dict[str, Dict[str, float]]:
    """Compute output/inflation/FX/rate summaries from one state forecast.

    The confidence interval is computed only for the structural gap, because that
    is what we usually want from the latent-state forecast.  The natural
    counterpart and level forecast are point forecasts.  You can add uncertainty
    intervals for levels later using the same linear-combination logic.
    """
    # --- Output --------------------------------------------------------------
    # Gap: x.  Natural counterpart: potential output yp.  Level: y = yp + x.
    x_mean, x_std = _linear_mean_and_std(state, covariance, _state_weight("x"))
    yp = float(state[STATE_INDEX["yp"]])
    y_level = yp + x_mean

    # --- Inflation -----------------------------------------------------------
    # Gap: pi relative to target.  Natural counterpart: inflation target.
    # Level forecast: raw inflation = target + gap.
    pi_gap, pi_std = _linear_mean_and_std(state, covariance, _state_weight("pi"))
    pi_target = float(state[STATE_INDEX["pi_target"]])
    pi_level = pi_target + pi_gap

    # --- Exchange rate -------------------------------------------------------
    # Gap: q = s - sbar.  Natural counterpart: equilibrium log exchange rate.
    # Level forecast: s = sbar + q.
    q_gap, q_std = _linear_mean_and_std(state, covariance, _state_weight("q"))
    sbar = float(state[STATE_INDEX["sbar"]])
    s_level = sbar + q_gap

    # --- Interest rate -------------------------------------------------------
    # Gap: nominal policy rate relative to nominal neutral rate.
    # Natural counterpart: rn + pi_target.  Level forecast: i.
    i_gap, i_gap_std = _linear_mean_and_std(
        state,
        covariance,
        _interest_rate_gap_weight(),
    )
    nominal_neutral_rate = float(state[STATE_INDEX["rn"]] + state[STATE_INDEX["pi_target"]])
    i_level = float(state[STATE_INDEX["i"]])

    return {
        "output": {
            "gap": x_mean,
            "gap_std": x_std,
            "gap_lower": x_mean - z * x_std,
            "gap_upper": x_mean + z * x_std,
            "natural": yp,
            "level_forecast": y_level,
        },
        "inflation": {
            "gap": pi_gap,
            "gap_std": pi_std,
            "gap_lower": pi_gap - z * pi_std,
            "gap_upper": pi_gap + z * pi_std,
            "natural": pi_target,
            "level_forecast": pi_level,
        },
        "fx": {
            "gap": q_gap,
            "gap_std": q_std,
            "gap_lower": q_gap - z * q_std,
            "gap_upper": q_gap + z * q_std,
            "natural": sbar,
            "level_forecast": s_level,
        },
        "interest_rate": {
            "gap": i_gap,
            "gap_std": i_gap_std,
            "gap_lower": i_gap - z * i_gap_std,
            "gap_upper": i_gap + z * i_gap_std,
            "natural": nominal_neutral_rate,
            "level_forecast": i_level,
        },
    }



def make_forecast_table(
    paths: ForecastPaths,
    interval: float = 0.90,
    output_format: str = "long",
) -> pd.DataFrame:
    """Convert raw state forecasts into the requested forecast DataFrame.

    Parameters
    ----------
    paths : ForecastPaths
        Raw state/covariance forecast path.

    interval : float, default 0.90
        Central confidence/credible interval for the gap.

    output_format : {"long", "wide"}, default "long"
        * "long": MultiIndex rows `(period, variable)` and columns
          `horizon, gap, gap_std, gap_lower, gap_upper, natural,
          level_forecast`.
        * "wide": one row per period, with flattened columns such as
          `output_gap`, `inflation_level_forecast`, etc.

    Returns
    -------
    DataFrame
        Forecast table for output, inflation, FX, and interest rates.
    """
    z = _z_value(interval)
    rows = []

    for h, period in enumerate(paths.index, start=1):
        state = paths.states[h - 1]
        cov = paths.state_covs[h - 1]
        summary = _summarize_one_state(state, cov, z=z)

        for variable, values in summary.items():
            row = {
                "period": period,
                "horizon": h,
                "variable": variable,
                **values,
            }
            rows.append(row)

    long = pd.DataFrame(rows)
    long = long.set_index(["period", "variable"]).sort_index()

    if output_format == "long":
        return long

    if output_format == "wide":
        value_cols = [
            "gap",
            "gap_std",
            "gap_lower",
            "gap_upper",
            "natural",
            "level_forecast",
        ]
        wide = long.reset_index().pivot(
            index="period",
            columns="variable",
            values=value_cols,
        )
        # Flatten MultiIndex columns from (metric, variable) to variable_metric.
        wide.columns = [f"{variable}_{metric}" for metric, variable in wide.columns]

        # Horizon is common to all variables; keep it as a simple column.
        horizons = long.reset_index().groupby("period")["horizon"].first()
        wide.insert(0, "horizon", horizons)
        return wide

    raise ValueError("output_format must be either 'long' or 'wide'.")


# -----------------------------------------------------------------------------
# Unconditional forecasts
# -----------------------------------------------------------------------------


def raw_unconditional_forecast_paths(
    est: BayesianGlobalQPM,
    params: Any,
    steps: int = 12,
) -> ForecastPaths:
    """Return raw state and covariance paths for an unconditional forecast.

    This is the mechanical state-space forecast:

        a_{T+h|T} = c + T a_{T+h-1|T}
        P_{T+h|T} = T P_{T+h-1|T} T' + R Q R'

    The starting point is the final filtered state E[a_T | data_1:T].  This is
    the right object for a real-time forecast because it does not use future
    observations inside the sample.  Smoother states are useful for historical
    decomposition, not for real-time forecasting.
    """
    params_nat = _coerce_params(est, params)

    # Build matrices and run the Kalman filter through the historical sample.
    qpm = est.model
    mats: StateSpaceMatrices = qpm.update_from_natural(params_nat)
    filter_res = qpm.filter_natural(params_nat)

    a = np.asarray(filter_res.filtered_state[:, -1], dtype=float).copy()
    P = np.asarray(filter_res.filtered_state_cov[:, :, -1], dtype=float).copy()

    states = np.zeros((steps, len(STATE_NAMES)))
    covs = np.zeros((steps, len(STATE_NAMES), len(STATE_NAMES)))

    for h in range(steps):
        # Forecast the state mean.
        a = mats.state_intercept + mats.transition @ a

        # Forecast the state covariance.  The term R Q R' adds the uncertainty
        # from future structural shocks.
        P = (
            mats.transition @ P @ mats.transition.T
            + mats.selection @ mats.state_cov @ mats.selection.T
        )

        # Symmetrize to dampen numerical asymmetries from repeated matrix ops.
        P = 0.5 * (P + P.T)

        states[h] = a
        covs[h] = P

    fidx = _future_index_like(est.data.index, steps)
    return ForecastPaths(index=fidx, states=states, state_covs=covs)



def forecast_unconditional(
    est: BayesianGlobalQPM,
    params: Any,
    steps: int = 12,
    interval: float = 0.90,
    output_format: str = "long",
) -> pd.DataFrame:
    """Produce an unconditional QPM forecast table.

    Parameters
    ----------
    est : BayesianGlobalQPM
        Fitted or initialized estimator object from `global_qpm_statsmodels.py`.

    params : dict, Series, unconstrained vector, or OptimizeResult
        Estimated parameters.  This function accepts both natural parameters and
        the unconstrained parameter vector returned by MAP estimation.

    steps : int, default 12
        Number of quarters to forecast.

    interval : float, default 0.90
        Central confidence/credible interval for each structural gap.

    output_format : {"long", "wide"}, default "long"
        Shape of returned DataFrame.

    Returns
    -------
    DataFrame
        Forecasts for output, inflation, FX, and interest rates.  For each object
        the table contains the gap, the confidence interval for the gap, the
        natural counterpart, and the implied level forecast.
    """
    paths = raw_unconditional_forecast_paths(est=est, params=params, steps=steps)
    return make_forecast_table(paths, interval=interval, output_format=output_format)


# -----------------------------------------------------------------------------
# Conditional / scenario forecasts
# -----------------------------------------------------------------------------


def _build_future_observation_block(
    scenario: pd.DataFrame,
    allowed_columns: Iterable[str] = SCENARIO_COLUMNS,
) -> pd.DataFrame:
    """Build the future observation matrix used by the conditional forecast.

    The future block has all baseline observable columns.  Columns not supplied
    in `scenario` are left as NaN, which means the Kalman filter treats them as
    unobserved and forecasts them endogenously.  Columns supplied in `scenario`
    are treated as future observations and the filter conditions on them.

    This design is intentionally flexible:

    * provide only xstar/fiscal/commodity/i_star/risk/pi_target for a standard
      central-bank scenario forecast;
    * additionally provide i to condition on an exogenous policy-rate path;
    * additionally provide s to condition on an exchange-rate path;
    * provide no future columns for a result close to the unconditional forecast.
    """
    unknown = [c for c in scenario.columns if c not in allowed_columns]
    if unknown:
        raise ValueError(
            "Scenario contains unknown columns: "
            f"{unknown}. Allowed columns are: {list(allowed_columns)}."
        )

    future = pd.DataFrame(index=scenario.index, columns=OBS_NAMES, dtype=float)
    for col in scenario.columns:
        future[col] = scenario[col].astype(float)
    return future



def raw_conditional_forecast_paths(
    est: BayesianGlobalQPM,
    params: Any,
    scenario: pd.DataFrame,
) -> ForecastPaths:
    """Return raw state/covariance paths for a conditional forecast.

    The conditional forecast is implemented by appending future rows to the
    observed dataset.  Missing future observables are forecast by the model.
    Non-missing future observables are treated as scenario conditioning
    information.  The Kalman filter then produces E[a_t | historical data,
    future scenario observations] for the future dates.

    This is a convenient and robust way to condition on future paths while still
    using statsmodels' Kalman machinery.
    """
    if not isinstance(scenario, pd.DataFrame):
        raise TypeError("scenario must be a pandas DataFrame.")
    if len(scenario) == 0:
        raise ValueError("scenario must contain at least one future row.")

    params_nat = _coerce_params(est, params)

    future = _build_future_observation_block(scenario)
    extended_data = pd.concat([est.data, future], axis=0)

    # Reuse the historical parameter specs and historical exogenous AR(1) laws.
    # We do not want to re-estimate exogenous laws using future scenario values.
    ext_est = BayesianGlobalQPM(
        extended_data,
        specs=est.specs,
        exog_ar1=est.model.exog_ar1,
    )

    filter_res = ext_est.model.filter_natural(params_nat)

    n_future = len(future)
    states_all = np.asarray(filter_res.filtered_state, dtype=float).T
    covs_all = np.asarray(filter_res.filtered_state_cov, dtype=float).transpose(2, 0, 1)

    states = states_all[-n_future:].copy()
    covs = covs_all[-n_future:].copy()
    covs = 0.5 * (covs + np.swapaxes(covs, 1, 2))

    return ForecastPaths(index=future.index, states=states, state_covs=covs)



def forecast_conditional(
    est: BayesianGlobalQPM,
    params: Any,
    scenario: pd.DataFrame,
    interval: float = 0.90,
    output_format: str = "long",
) -> pd.DataFrame:
    """Produce a conditional/scenario QPM forecast table.

    Parameters
    ----------
    est : BayesianGlobalQPM
        Fitted or initialized estimator object from `global_qpm_statsmodels.py`.

    params : dict, Series, unconstrained vector, or OptimizeResult
        Estimated parameters.

    scenario : DataFrame
        Future observations to condition on.  It may include any subset of the
        baseline observable columns:

            y, pi, i, s, xstar, fiscal, commodity, i_star, risk, pi_target

        Usual scenario columns are xstar, fiscal, commodity, i_star, risk, and
        pi_target.  Future y/pi/i/s should usually be omitted unless you
        explicitly want to condition on those paths.

    interval : float, default 0.90
        Central confidence/credible interval for each structural gap.

    output_format : {"long", "wide"}, default "long"
        Shape of returned DataFrame.

    Returns
    -------
    DataFrame
        Forecasts for output, inflation, FX, and interest rates.  For each object
        the table contains the gap, the confidence interval for the gap, the
        natural counterpart, and the implied level forecast.
    """
    paths = raw_conditional_forecast_paths(est=est, params=params, scenario=scenario)
    return make_forecast_table(paths, interval=interval, output_format=output_format)


# -----------------------------------------------------------------------------
# Optional convenience: posterior forecast intervals by parameter draws
# -----------------------------------------------------------------------------


def forecast_unconditional_over_draws(
    est: BayesianGlobalQPM,
    draws: pd.DataFrame,
    steps: int = 12,
    quantiles: Sequence[float] = (0.05, 0.50, 0.95),
) -> pd.DataFrame:
    """Unconditional forecasts over posterior parameter draws.

    This is optional, but useful after running MCMC.  It captures parameter
    uncertainty by recomputing the point forecast for each parameter draw and
    then taking cross-draw quantiles.  For speed and clarity, this function uses
    the point forecast columns (`gap`, `natural`, `level_forecast`) and does not
    combine each draw's internal Kalman gap interval.

    Parameters
    ----------
    est : BayesianGlobalQPM
        Estimator object.

    draws : DataFrame
        Natural-parameter draws, typically produced by
        `est.posterior_draws_to_natural_frame(idata)`.

    steps : int
        Number of forecast quarters.

    quantiles : sequence of float
        Quantiles to report across parameter draws.

    Returns
    -------
    DataFrame
        Long-format DataFrame indexed by period, variable, metric, and quantile.
    """
    if not isinstance(draws, pd.DataFrame):
        raise TypeError("draws must be a pandas DataFrame of natural parameter draws.")

    pieces = []
    for draw_id, (_, draw_params) in enumerate(draws.iterrows()):
        f = forecast_unconditional(
            est,
            draw_params,
            steps=steps,
            interval=0.90,
            output_format="long",
        )
        keep = f[["gap", "natural", "level_forecast"]].copy()
        keep["draw"] = draw_id
        pieces.append(keep.reset_index())

    stacked = pd.concat(pieces, axis=0, ignore_index=True)
    long = stacked.melt(
        id_vars=["period", "variable", "draw"],
        value_vars=["gap", "natural", "level_forecast"],
        var_name="metric",
        value_name="value",
    )

    out = (
        long.groupby(["period", "variable", "metric"])["value"]
        .quantile(list(quantiles))
        .rename("forecast")
        .reset_index()
        .rename(columns={"level_3": "quantile"})
    )
    return out.set_index(["period", "variable", "metric", "quantile"]).sort_index()


# -----------------------------------------------------------------------------
# Example usage
# -----------------------------------------------------------------------------

EXAMPLE_USAGE = r'''
from global_qpm_statsmodels import BayesianGlobalQPM
from qpm_forecasting import forecast_unconditional, forecast_conditional

# 1. Estimate or load parameters.
est = BayesianGlobalQPM(data)
res = est.fit_map(maxiter=2000)
params_hat = est.natural_params_from_unconstrained(res.x)

# 2. Unconditional forecast.
f_uncond = forecast_unconditional(
    est,
    params_hat,
    steps=12,
    interval=0.90,
    output_format="long",
)

# 3. Conditional/scenario forecast.
future_idx = pd.period_range(data.index[-1] + 1, periods=12, freq=data.index.freq)
scenario = pd.DataFrame(index=future_idx)
scenario["xstar"] = 0.0
scenario["fiscal"] = 0.0
scenario["commodity"] = 0.0
scenario["i_star"] = 4.5
scenario["risk"] = 2.0
scenario["pi_target"] = 3.0

f_cond = forecast_conditional(
    est,
    params_hat,
    scenario=scenario,
    interval=0.90,
    output_format="long",
)

# Wide version for plotting/exporting.
f_cond_wide = forecast_conditional(
    est,
    params_hat,
    scenario=scenario,
    interval=0.90,
    output_format="wide",
)
'''


if __name__ == "__main__":
    # Lightweight syntax-level usage demo with synthetic data.  This block is
    # intentionally small; serious estimation should be done from a notebook.
    from global_qpm_statsmodels import make_synthetic_data

    data, true_params = make_synthetic_data(T=80, random_seed=42)
    est = BayesianGlobalQPM(data)

    f = forecast_unconditional(est, true_params, steps=4, output_format="long")
    print("Unconditional forecast:")
    print(f)

    idx = _future_index_like(data.index, 4)
    scenario = pd.DataFrame(index=idx)
    scenario["xstar"] = 0.0
    scenario["fiscal"] = 0.0
    scenario["commodity"] = 0.0
    scenario["i_star"] = 4.0
    scenario["risk"] = 1.5
    scenario["pi_target"] = 3.0

    fc = forecast_conditional(est, true_params, scenario, output_format="long")
    print("Conditional forecast:")
    print(fc)

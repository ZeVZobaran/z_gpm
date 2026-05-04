"""
qpm_extraction.py

Extractor and formatting utilities for fitted Global QPM instances.

The goal is to make cross-country comparison easy.  Given a fitted
BayesianGlobalQPM instance plus a parameter object, this module returns:

1. a one-row parameter DataFrame, suitable for pd.concat across countries;
2. a time-series DataFrame of natural/equilibrium variables;
3. a one-row DataFrame with means of those natural variables.

The functions are intentionally light wrappers.  They do not estimate the model;
they only format objects already produced by `global_qpm_statsmodels.py`.

Typical use
-----------

    est = BayesianGlobalQPM(data_brazil)
    res = est.fit_map(maxiter=2000)

    from qpm_extraction import extract_qpm_comparison_outputs

    out = extract_qpm_comparison_outputs(
        est,
        params=res,              # OptimizeResult is accepted directly
        country="Brazil",
    )

    brazil_params = out["parameters"]
    brazil_natural_series = out["natural_series"]
    brazil_natural_means = out["natural_means"]

For many countries:

    rows = []
    mean_rows = []

    for country, est, res in fitted_models:
        out = extract_qpm_comparison_outputs(est, res, country=country)
        rows.append(out["parameters"])
        mean_rows.append(out["natural_means"])

    parameter_panel = pd.concat(rows)
    natural_mean_panel = pd.concat(mean_rows)
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from global_qpm_statsmodels import (
    BayesianGlobalQPM,
    STATE_INDEX,
    STATE_NAMES,
)


# -----------------------------------------------------------------------------
# Parameter coercion
# -----------------------------------------------------------------------------


def coerce_natural_params(est: BayesianGlobalQPM, params: Optional[Any] = None) -> Dict[str, float]:
    """Return a natural-parameter dictionary from common fitted objects.

    Parameters
    ----------
    est : BayesianGlobalQPM
        Fitted estimator instance.

    params : object, optional
        Accepted inputs are:

        * a scipy OptimizeResult from `est.fit_map(...)`, because it has `.x`;
        * an unconstrained numpy/list parameter vector;
        * a natural-parameter dict;
        * a pandas Series indexed by parameter names.

        If omitted, this function tries a few common attributes that users often
        attach manually after estimation, such as `est.params_hat`,
        `est.map_result`, `est.result`, or `est.fit_result`.

    Returns
    -------
    dict
        Natural-parameter dictionary keyed by parameter name.
    """
    if params is None:
        for attr in ("params_hat", "map_params", "natural_params", "map_result", "result", "fit_result"):
            if hasattr(est, attr):
                params = getattr(est, attr)
                break

    if params is None:
        raise ValueError(
            "No parameter object was supplied. Pass the OptimizeResult returned "
            "by est.fit_map(...), an unconstrained vector, or a natural-parameter dict."
        )

    # scipy.optimize.OptimizeResult or any object with an unconstrained `.x` vector.
    if hasattr(params, "x"):
        return est.natural_params_from_unconstrained(np.asarray(params.x, dtype=float))

    # pandas Series can represent either natural parameters or an unconstrained
    # vector.  If the index contains all parameter names, treat it as natural.
    if isinstance(params, pd.Series):
        if set(est.param_names).issubset(set(map(str, params.index))):
            return {name: float(params.loc[name]) for name in est.param_names}
        return est.natural_params_from_unconstrained(params.to_numpy(dtype=float))

    # Mapping is treated as natural parameters.
    if isinstance(params, Mapping):
        missing = [name for name in est.param_names if name not in params]
        if missing:
            raise ValueError(f"Natural-parameter mapping is missing parameters: {missing}")
        return {name: float(params[name]) for name in est.param_names}

    # Otherwise interpret as an unconstrained vector.
    return est.natural_params_from_unconstrained(np.asarray(params, dtype=float))


# -----------------------------------------------------------------------------
# Parameter extraction
# -----------------------------------------------------------------------------


def extract_parameter_series(
    est: BayesianGlobalQPM,
    params: Optional[Any] = None,
    *,
    country: Optional[str] = None,
    name: str = "estimate",
) -> pd.Series:
    """Extract estimated QPM parameters as a pandas Series.

    This is the most compact object for comparing countries.  For example:

        pd.concat({"Brazil": br_series, "Chile": cl_series}, axis=1)

    Parameters
    ----------
    est : BayesianGlobalQPM
        Fitted estimator instance.

    params : object, optional
        Parameter object accepted by `coerce_natural_params`.

    country : str, optional
        If supplied, used as the Series name.

    name : str, default "estimate"
        Fallback Series name when `country` is not supplied.

    Returns
    -------
    pandas Series
        Natural-parameter estimates indexed by parameter name.
    """
    p = coerce_natural_params(est, params)
    return pd.Series(p, index=est.param_names, name=country or name, dtype=float)



def extract_parameter_frame(
    est: BayesianGlobalQPM,
    params: Optional[Any] = None,
    *,
    country: Optional[str] = None,
    include_support: bool = False,
    include_prior: bool = False,
    long: bool = False,
) -> pd.DataFrame:
    """Extract estimated parameters as a DataFrame.

    By default, returns a one-row DataFrame, indexed by country if supplied:

        columns = beta1, beta2, ..., sigma_exog_obs

    This is the format most convenient for stacking many country estimates:

        pd.concat([extract_parameter_frame(...), ...])

    If `long=True`, returns one row per parameter, which is more convenient for
    plotting or merging with prior/support metadata.
    """
    s = extract_parameter_series(est, params, country=country)

    if not long:
        df = s.to_frame().T
        df.index.name = "country" if country is not None else None
        return df

    rows = []
    specs_by_name = {sp.name: sp for sp in est.specs}
    for pname, estimate in s.items():
        row = {
            "country": country,
            "parameter": pname,
            "estimate": float(estimate),
        }
        sp = specs_by_name.get(pname)
        if sp is not None and include_support:
            row["lower"] = sp.lower
            row["upper"] = sp.upper
        if sp is not None and include_prior:
            row["prior_mean"] = sp.normal_mean
            row["prior_sd"] = sp.normal_sd
        rows.append(row)

    out = pd.DataFrame(rows)
    return out


# -----------------------------------------------------------------------------
# Natural/equilibrium variable extraction
# -----------------------------------------------------------------------------


def _states_from_estimator(
    est: BayesianGlobalQPM,
    params: Mapping[str, float],
    *,
    kind: str = "smoothed",
) -> pd.DataFrame:
    """Return a DataFrame of state estimates.

    `kind="smoothed"` uses the full sample and is usually what you want for
    historical comparisons of natural variables.  `kind="filtered"` uses only
    information available up to each date, which is closer to real-time analysis.
    """
    kind = kind.lower()
    if kind not in {"smoothed", "filtered"}:
        raise ValueError("kind must be either 'smoothed' or 'filtered'.")

    if kind == "smoothed":
        return est.smooth(params)[STATE_NAMES].copy()

    res = est.model.filter_natural(params)
    arr = np.asarray(res.filtered_state).T
    return pd.DataFrame(arr, index=est.data.index, columns=STATE_NAMES)



def extract_natural_series(
    est: BayesianGlobalQPM,
    params: Optional[Any] = None,
    *,
    country: Optional[str] = None,
    kind: str = "smoothed",
    include_gaps_and_levels: bool = False,
) -> pd.DataFrame:
    """Extract natural/equilibrium variables as time series.

    Natural variables are the equilibrium counterparts implied by the model:

    * output_natural: potential output, y^p_t;
    * inflation_natural: inflation target, pi^*_t;
    * fx_natural: equilibrium log exchange rate, sbar_t;
    * interest_rate_natural: nominal neutral rate, r^n_t + pi^*_t;
    * real_rate_natural: real neutral rate, r^n_t;
    * potential_growth: potential-output growth, g^p_t.

    Parameters
    ----------
    est : BayesianGlobalQPM
        Fitted estimator instance.

    params : object, optional
        Parameter object accepted by `coerce_natural_params`.

    country : str, optional
        If supplied, added as a column.  This is useful after concatenating
        time-series outputs from many countries.

    kind : {"smoothed", "filtered"}, default "smoothed"
        Which state estimate to use.

    include_gaps_and_levels : bool, default False
        If True, also include observed/model-implied gaps and level counterparts
        for output, inflation, FX, and interest rates.

    Returns
    -------
    pandas DataFrame
        Time series indexed like the model data.
    """
    p = coerce_natural_params(est, params)
    states = _states_from_estimator(est, p, kind=kind)

    out = pd.DataFrame(index=states.index)
    if country is not None:
        out["country"] = country

    # Natural/equilibrium counterparts.
    out["output_natural"] = states["yp"]
    out["inflation_natural"] = states["pi_target"]
    out["fx_natural"] = states["sbar"]
    out["interest_rate_natural"] = states["rn"] + states["pi_target"]
    out["real_rate_natural"] = states["rn"]
    out["potential_growth"] = states["gp"]

    if include_gaps_and_levels:
        # Gaps.
        out["output_gap"] = states["x"]
        out["inflation_gap"] = states["pi"]
        out["fx_gap"] = states["q"]
        out["interest_rate_gap"] = states["i"] - (states["rn"] + states["pi_target"])

        # Model-implied levels.
        out["output_level"] = states["yp"] + states["x"]
        out["inflation_level"] = states["pi_target"] + states["pi"]
        out["fx_level"] = states["sbar"] + states["q"]
        out["interest_rate_level"] = states["i"]

    return out



def summarize_natural_means(
    natural_series: pd.DataFrame,
    *,
    country: Optional[str] = None,
    start: Optional[Any] = None,
    end: Optional[Any] = None,
    variables: Optional[Sequence[str]] = None,
    add_std: bool = False,
) -> pd.DataFrame:
    """Summarize means of natural variables for cross-country comparison.

    Parameters
    ----------
    natural_series : DataFrame
        Output of `extract_natural_series`.

    country : str, optional
        Country label used as row index.  If omitted and the input has a
        constant `country` column, that value is used.

    start, end : optional
        Optional date/period bounds.  They are passed to `.loc[start:end]`.

    variables : sequence of str, optional
        Columns to summarize.  Defaults to all columns whose name contains
        "natural", plus `potential_growth`.

    add_std : bool, default False
        If True, also append standard deviations with suffix `_std`.

    Returns
    -------
    pandas DataFrame
        One-row DataFrame with means, ready to concatenate across countries.
    """
    df = natural_series.copy()
    if start is not None or end is not None:
        df = df.loc[start:end]

    if variables is None:
        variables = [
            c for c in df.columns
            if ("natural" in c or c == "potential_growth") and pd.api.types.is_numeric_dtype(df[c])
        ]

    if country is None and "country" in df.columns:
        vals = df["country"].dropna().unique()
        if len(vals) == 1:
            country = str(vals[0])

    means = df[list(variables)].mean(numeric_only=True)
    row = means.to_dict()

    if add_std:
        stds = df[list(variables)].std(numeric_only=True)
        row.update({f"{k}_std": float(v) for k, v in stds.items()})

    out = pd.DataFrame([row], index=[country or "estimate"])
    out.index.name = "country"
    return out


# -----------------------------------------------------------------------------
# One-shot convenience wrapper
# -----------------------------------------------------------------------------


def extract_qpm_comparison_outputs(
    est: BayesianGlobalQPM,
    params: Optional[Any] = None,
    *,
    country: Optional[str] = None,
    kind: str = "smoothed",
    include_gaps_and_levels: bool = False,
    start: Optional[Any] = None,
    end: Optional[Any] = None,
    add_std_to_means: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Extract all comparison objects from a fitted QPM instance.

    Returns a dictionary with:

    * "parameters": one-row parameter DataFrame;
    * "parameters_long": long parameter DataFrame;
    * "natural_series": time-series DataFrame of natural variables;
    * "natural_means": one-row DataFrame with means of natural variables.
    """
    p = coerce_natural_params(est, params)

    parameters = extract_parameter_frame(est, p, country=country, long=False)
    parameters_long = extract_parameter_frame(
        est,
        p,
        country=country,
        include_support=True,
        include_prior=True,
        long=True,
    )
    natural_series = extract_natural_series(
        est,
        p,
        country=country,
        kind=kind,
        include_gaps_and_levels=include_gaps_and_levels,
    )
    natural_means = summarize_natural_means(
        natural_series,
        country=country,
        start=start,
        end=end,
        add_std=add_std_to_means,
    )

    return {
        "parameters": parameters,
        "parameters_long": parameters_long,
        "natural_series": natural_series,
        "natural_means": natural_means,
    }

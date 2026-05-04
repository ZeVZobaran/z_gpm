"""
qpm_diagnostics.py

Diagnostic utilities for the Global QPM implementation built in this project.

This module is deliberately modular.  It does not create one monolithic
"diagnostics object".  Instead, each diagnostic has its own function, with
explicit inputs and explicit intermediate construction.  The guiding principle
is that a diagnostic should never assume that a previous step has already been
computed: when a function needs state estimates, transition matrices, Kalman
innovations, structural residuals, or posterior draws, it builds them from the
fitted estimator and parameter inputs it receives.

The diagnostics implemented here cover:

1. parameter posterior summaries and consistency flags;
2. posterior parameter distribution plots;
3. stability/eigenvalue diagnostics for the solved QPM transition system;
4. latent-state estimates with uncertainty bands;
5. latent-state summary statistics;
6. Kalman one-step-ahead measurement innovations;
7. innovation diagnostics and predictive-coverage checks;
8. structural residual reconstruction equation-by-equation;
9. structural residual diagnostics;
10. impulse responses from the solved transition system;
11. impulse-response summaries and posterior bands;
12. one-step-ahead forecast diagnostics.

Important convention
--------------------
The state vector and equation definitions are inherited from
`global_qpm_statsmodels.py`.  The baseline state vector is:

    x, pi, q, i, rn, yp, gp, sbar,
    xstar, fiscal, commodity, i_star, risk, pi_target

where:

    x       = output gap
    pi      = inflation gap relative to target
    q       = exchange-rate gap
    i       = nominal policy rate
    rn      = neutral real rate
    yp      = potential output
    gp      = potential-output growth
    sbar    = equilibrium log exchange rate

The model contains one intentional unit-root-like level object: potential output
`yp`.  Therefore, full-transition eigenvalues are informative, but stability
should mainly be evaluated on the stationary block that excludes integrated
level states unless you have explicitly changed the model structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from global_qpm_statsmodels import (
    BayesianGlobalQPM,
    EXOG_STATE_NAMES,
    N_OBS,
    N_SHOCK,
    N_STATE,
    OBS_INDEX,
    OBS_NAMES,
    SHOCK_INDEX,
    SHOCK_NAMES,
    STATE_INDEX,
    STATE_NAMES,
    StateSpaceMatrices,
)


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def _normal_z(interval: float) -> float:
    """Return the Gaussian critical value for a central interval.

    Example
    -------
    For interval=0.90, returns approximately 1.645.
    """
    if not (0.0 < interval < 1.0):
        raise ValueError("interval must lie strictly between 0 and 1.")
    return float(NormalDist().inv_cdf(0.5 + interval / 2.0))



def _quantile_names(interval: float) -> Tuple[float, float, str, str]:
    """Return lower/upper quantiles and clean column suffixes."""
    alpha = 1.0 - interval
    qlo = alpha / 2.0
    qhi = 1.0 - alpha / 2.0
    lo_name = f"p{int(round(100 * qlo)):02d}"
    hi_name = f"p{int(round(100 * qhi)):02d}"
    return qlo, qhi, lo_name, hi_name



def coerce_natural_params(est: BayesianGlobalQPM, params: Any) -> Dict[str, float]:
    """Coerce common parameter objects into a natural-parameter dictionary.

    Accepted inputs
    ---------------
    1. scipy OptimizeResult returned by `est.fit_map(...)`;
    2. natural-parameter dictionary;
    3. pandas Series indexed by parameter names;
    4. unconstrained vector-like object.

    What we are checking
    --------------------
    Many diagnostic functions need the economically meaningful parameter values,
    not the unconstrained optimizer vector.  This helper makes that conversion
    explicit and reproducible.

    Pass / fail interpretation
    --------------------------
    Pass: all required parameter names are found or an unconstrained vector has
    the correct length.

    Fail: missing names or wrong vector length.  That usually means the wrong
    object was passed, or the estimator and parameter object came from different
    model specifications.
    """
    if hasattr(params, "x"):
        return est.natural_params_from_unconstrained(np.asarray(params.x, dtype=float))

    if isinstance(params, pd.Series):
        if set(est.param_names).issubset(set(map(str, params.index))):
            return {name: float(params.loc[name]) for name in est.param_names}
        return est.natural_params_from_unconstrained(params.to_numpy(dtype=float))

    if isinstance(params, Mapping):
        missing = [name for name in est.param_names if name not in params]
        if missing:
            raise ValueError(f"Natural-parameter mapping is missing parameters: {missing}")
        return {name: float(params[name]) for name in est.param_names}

    arr = np.asarray(params, dtype=float)
    if arr.ndim != 1 or arr.shape[0] != len(est.param_names):
        raise ValueError(
            f"Expected an unconstrained vector of length {len(est.param_names)}, "
            f"but got shape {arr.shape}."
        )
    return est.natural_params_from_unconstrained(arr)



def posterior_draws_to_natural_frame(
    est: BayesianGlobalQPM,
    posterior: Any,
    *,
    max_draws: Optional[int] = None,
) -> pd.DataFrame:
    """Convert posterior draws into a natural-parameter DataFrame.

    Accepted inputs
    ---------------
    1. PyMC/ArviZ InferenceData from `est.sample_pymc(...)`;
    2. pandas DataFrame already in natural parameter space;
    3. pandas DataFrame or ndarray of unconstrained parameter draws.

    What we are checking
    --------------------
    Most diagnostics are economic diagnostics and must be run in natural
    parameter space.  This function explicitly converts posterior draws before
    any summaries, stability checks, or IRFs are computed.

    Pass / fail interpretation
    --------------------------
    Pass: returned DataFrame has one column per estimated parameter.

    Fail: draw matrix has the wrong dimension, or a DataFrame does not contain
    enough parameter columns.
    """
    # ArviZ / PyMC InferenceData path.
    if hasattr(posterior, "posterior"):
        return est.posterior_draws_to_natural_frame(posterior, max_draws=max_draws)

    # DataFrame path.
    if isinstance(posterior, pd.DataFrame):
        if set(est.param_names).issubset(set(map(str, posterior.columns))):
            out = posterior.loc[:, est.param_names].copy()
            if max_draws is not None:
                out = out.iloc[:max_draws].copy()
            return out.reset_index(drop=True)
        arr = posterior.to_numpy(dtype=float)
    else:
        arr = np.asarray(posterior, dtype=float)

    if arr.ndim != 2:
        raise ValueError("posterior must be 2-dimensional: (n_draws, n_params).")
    if arr.shape[1] != len(est.param_names):
        raise ValueError(
            f"posterior has {arr.shape[1]} columns, but model has "
            f"{len(est.param_names)} estimated parameters."
        )
    if max_draws is not None:
        arr = arr[:max_draws]

    rows = [est.natural_params_from_unconstrained(draw) for draw in arr]
    return pd.DataFrame(rows, columns=est.param_names)



def build_matrices_from_params(est: BayesianGlobalQPM, params: Any) -> StateSpaceMatrices:
    """Build and return the state-space matrices implied by a parameter vector.

    What we are looking for
    -----------------------
    This is the mechanical bridge between estimated coefficients and dynamic
    model behavior.  The function solves the hybrid-expectations fixed point and
    then constructs transition, intercept, selection, state covariance, design,
    and observation covariance matrices.

    Pass / fail interpretation
    --------------------------
    Pass: matrix construction succeeds and all matrices are finite.

    Fail: the fixed-point solver fails, matrices contain NaNs/Infs, or the
    state-space representation cannot be built.  This is a serious diagnostic
    failure: the parameter vector does not define a usable QPM.
    """
    p = coerce_natural_params(est, params)
    mats = est.model.update_from_natural(p)
    arrays = [
        mats.transition,
        mats.state_intercept,
        mats.selection,
        mats.state_cov,
        mats.design,
        mats.obs_cov,
    ]
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("State-space matrix construction produced non-finite values.")
    return mats



def _safe_autocorr(x: Sequence[float], lag: int = 1) -> float:
    """Autocorrelation with NaN handling and small-sample protection."""
    s = pd.Series(x, dtype=float).dropna()
    if len(s) <= lag + 2:
        return np.nan
    if s.std(ddof=1) <= 1e-14:
        return np.nan
    return float(s.autocorr(lag=lag))



def _describe_pass_fail(flag: bool, pass_text: str, fail_text: str) -> str:
    """Return a text interpretation for binary diagnostic flags."""
    return pass_text if flag else fail_text


# -----------------------------------------------------------------------------
# Parameter diagnostics
# -----------------------------------------------------------------------------


def summarize_parameter_posteriors(
    est: BayesianGlobalQPM,
    posterior: Any,
    *,
    point_params: Optional[Any] = None,
    interval: float = 0.90,
    max_draws: Optional[int] = None,
    near_boundary_tol: float = 0.02,
    wide_relative_to_support: float = 0.50,
) -> pd.DataFrame:
    """Summarize posterior distributions and flag parameter-level issues.

    Parameters
    ----------
    est : BayesianGlobalQPM
        Fitted estimator.

    posterior : object
        Posterior draws in any accepted format; see
        `posterior_draws_to_natural_frame`.

    point_params : object, optional
        Optional MAP / posterior mode / point estimate.  If supplied, the table
        includes it for comparison with posterior mean and median.

    interval : float, default 0.90
        Central posterior credible interval to report.

    max_draws : int, optional
        Maximum number of posterior draws to use.

    near_boundary_tol : float, default 0.02
        A parameter is flagged as near a support boundary if the posterior median
        lies within this share of the support width from either boundary.

    wide_relative_to_support : float, default 0.50
        A parameter is flagged as weakly identified if the reported posterior
        interval covers more than this share of the prior support width.

    What we are looking for
    -----------------------
    Parameter consistency means more than "the optimizer returned a number".
    We want posterior mass away from artificial support boundaries, economically
    required signs to hold, and credible intervals that are informative relative
    to the allowed support.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * posterior is away from support boundaries;
        * posterior interval is meaningfully narrower than support;
        * sign restrictions are respected;
        * posterior mean/median/MAP are reasonably aligned.

    Fail-like behavior:
        * posterior median is near a boundary;
        * interval spans most of the support;
        * posterior violates a sign restriction;
        * MAP is far from posterior center, suggesting skewness, multimodality,
          or optimizer/sampler disagreement.

    Ambiguous cases
    ---------------
    Boundary pile-up can be economically meaningful.  For example, omega close
    to 0 or 1 may say expectations are essentially adaptive or model-consistent.
    The flag is a warning, not an automatic rejection.
    """
    draws = posterior_draws_to_natural_frame(est, posterior, max_draws=max_draws)
    point = coerce_natural_params(est, point_params) if point_params is not None else None
    qlo, qhi, lo_name, hi_name = _quantile_names(interval)

    specs = {sp.name: sp for sp in est.specs}
    rows: List[Dict[str, Any]] = []

    for pname in est.param_names:
        s = draws[pname].dropna().astype(float)
        sp = specs[pname]
        width = float(sp.upper - sp.lower)
        post_lo = float(s.quantile(qlo))
        post_hi = float(s.quantile(qhi))
        post_med = float(s.median())
        post_mean = float(s.mean())
        post_sd = float(s.std(ddof=1)) if len(s) > 1 else np.nan
        ci_width = post_hi - post_lo
        dist_to_lower = (post_med - sp.lower) / width if width > 0 else np.nan
        dist_to_upper = (sp.upper - post_med) / width if width > 0 else np.nan
        near_boundary = bool(
            np.isfinite(dist_to_lower)
            and min(dist_to_lower, dist_to_upper) <= near_boundary_tol
        )
        wide_interval = bool(
            np.isfinite(ci_width)
            and width > 0
            and (ci_width / width) >= wide_relative_to_support
        )

        # Explicit economic sign/restriction checks.  Most bounds are already
        # enforced by the parameter transform, but keeping the flags in the
        # diagnostic table makes interpretation transparent.
        sign_flag = False
        sign_note = ""
        if pname == "beta4" and post_med <= 0:
            sign_flag = True
            sign_note = "Expected real-rate-gap coefficient should be positive."
        elif pname == "alpha3" and post_med <= 0:
            sign_flag = True
            sign_note = "Phillips-curve output-gap coefficient should be positive."
        elif pname == "phi_pi" and post_med <= 1:
            sign_flag = True
            sign_note = "Taylor-principle coefficient should be greater than one."
        elif pname.startswith("omega_") and not (0 <= post_med <= 1):
            sign_flag = True
            sign_note = "Expectation weight should lie in [0, 1]."

        row: Dict[str, Any] = {
            "parameter": pname,
            "estimate": point[pname] if point is not None else np.nan,
            "posterior_mean": post_mean,
            "posterior_median": post_med,
            "posterior_sd": post_sd,
            f"posterior_{lo_name}": post_lo,
            f"posterior_{hi_name}": post_hi,
            "support_lower": sp.lower,
            "support_upper": sp.upper,
            "support_width": width,
            "prior_mean": sp.normal_mean,
            "prior_sd": sp.normal_sd,
            "ci_width": ci_width,
            "ci_width_over_support": ci_width / width if width > 0 else np.nan,
            "distance_to_lower_support_share": dist_to_lower,
            "distance_to_upper_support_share": dist_to_upper,
            "near_boundary_flag": near_boundary,
            "wide_interval_flag": wide_interval,
            "sign_restriction_flag": sign_flag,
            "sign_restriction_note": sign_note,
        }
        if sp.normal_mean is not None and sp.normal_sd is not None:
            row["posterior_mean_minus_prior_mean"] = post_mean - sp.normal_mean
            row["posterior_mean_prior_z"] = (post_mean - sp.normal_mean) / sp.normal_sd
        else:
            row["posterior_mean_minus_prior_mean"] = np.nan
            row["posterior_mean_prior_z"] = np.nan

        if point is not None and np.isfinite(post_sd) and post_sd > 0:
            row["estimate_minus_posterior_mean_in_sd"] = (point[pname] - post_mean) / post_sd
        else:
            row["estimate_minus_posterior_mean_in_sd"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)



def plot_parameter_posteriors(
    est: BayesianGlobalQPM,
    posterior: Any,
    *,
    point_params: Optional[Any] = None,
    parameter_names: Optional[Sequence[str]] = None,
    interval: float = 0.90,
    max_draws: Optional[int] = None,
    bins: int = 30,
    ncols: int = 3,
    figsize_per_panel: Tuple[float, float] = (4.6, 3.3),
    show_prior_mean: bool = True,
    show_support: bool = True,
    show_estimate: bool = True,
):
    """Plot posterior distributions for selected parameters.

    What we are looking for
    -----------------------
    A useful posterior plot should show whether a parameter is identified by the
    data, whether it is near its support boundary, and whether the posterior is
    skewed or multimodal.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * posterior is visibly concentrated;
        * posterior mass is away from support boundaries;
        * MAP/estimate lies near the posterior center.

    Fail-like behavior:
        * posterior is nearly flat over the support;
        * posterior piles up at a boundary;
        * posterior has multiple modes;
        * MAP is far away from the posterior bulk.

    Ambiguous cases
    ---------------
    A tight posterior far from the prior is not a failure.  It means the data
    are informative and disagree with the prior.  A boundary solution is a
    warning, but can be economically meaningful for expectation weights.

    Returns
    -------
    fig, axes, summary
        Matplotlib figure, axes array, and the summary table produced by
        `summarize_parameter_posteriors` for the plotted parameters.
    """
    draws = posterior_draws_to_natural_frame(est, posterior, max_draws=max_draws)
    point = coerce_natural_params(est, point_params) if point_params is not None else None
    qlo, qhi, lo_name, hi_name = _quantile_names(interval)

    if parameter_names is None:
        parameter_names = list(est.param_names)
    else:
        parameter_names = list(parameter_names)
        unknown = [p for p in parameter_names if p not in est.param_names]
        if unknown:
            raise ValueError(f"Unknown parameter names: {unknown}")

    specs = {sp.name: sp for sp in est.specs}
    npar = len(parameter_names)
    ncols = max(1, int(ncols))
    nrows = int(math.ceil(npar / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for ax, pname in zip(axes_flat, parameter_names):
        s = draws[pname].dropna().astype(float)
        sp = specs[pname]
        lo = float(s.quantile(qlo))
        hi = float(s.quantile(qhi))
        mean = float(s.mean())
        med = float(s.median())

        ax.hist(s, bins=bins, density=True, alpha=0.70)
        ax.axvline(mean, linestyle="-", label="posterior mean")
        ax.axvline(med, linestyle=":", label="posterior median")
        ax.axvline(lo, linestyle="--", label=f"{lo_name}/{hi_name} interval")
        ax.axvline(hi, linestyle="--")

        if point is not None and show_estimate:
            ax.axvline(point[pname], linestyle="-.", label="point estimate")
        if show_prior_mean and sp.normal_mean is not None:
            ax.axvline(sp.normal_mean, linestyle=(0, (5, 2)), label="prior mean")
        if show_support:
            ax.axvline(sp.lower, linestyle=(0, (1, 2)), label="support")
            ax.axvline(sp.upper, linestyle=(0, (1, 2)))

        ax.set_title(pname)
        ax.set_xlabel("natural parameter value")
        ax.set_ylabel("posterior density")
        ax.text(
            0.02,
            0.98,
            f"mean={mean:.4g}\nmedian={med:.4g}\nCI=[{lo:.4g}, {hi:.4g}]",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none"},
        )

    for ax in axes_flat[npar:]:
        ax.remove()

    # Put one legend on the first axis to avoid clutter.
    if npar > 0:
        axes_flat[0].legend(fontsize=8)
    fig.suptitle(f"QPM posterior parameter distributions ({interval:.0%} intervals)")
    fig.tight_layout(rect=(0, 0, 1, 0.98))

    full_summary = summarize_parameter_posteriors(
        est,
        posterior,
        point_params=point_params,
        interval=interval,
        max_draws=max_draws,
    )
    summary = full_summary[full_summary["parameter"].isin(parameter_names)].reset_index(drop=True)
    return fig, axes, summary


# -----------------------------------------------------------------------------
# Stability diagnostics
# -----------------------------------------------------------------------------


def transition_stability_diagnostics(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    integrated_state_names: Sequence[str] = ("yp",),
    explosive_tol: float = 1e-6,
    unit_root_tol: float = 1e-5,
) -> pd.DataFrame:
    """Compute stability diagnostics for one parameter vector.

    What we are looking for
    -----------------------
    The estimated QPM coefficients are only useful if they imply a solved and
    dynamically coherent transition system.  This function solves the model,
    computes eigenvalues of the full transition matrix, and separately evaluates
    the stationary block after excluding intentional integrated level states.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * fixed-point solver converges with small error;
        * no explosive roots in the stationary block;
        * stationary spectral radius is below one;
        * full system has only the expected unit root(s), such as potential
          output in levels.

    Fail-like behavior:
        * non-convergence of the expectation fixed point;
        * stationary-block spectral radius at or above one;
        * many full-system explosive roots;
        * unexpected unit roots outside declared integrated states.

    Ambiguous cases
    ---------------
    A full-system eigenvalue equal to one is not necessarily a failure because
    potential output is modeled as a level process.  The stationary-block result
    is usually the more relevant stability diagnostic.
    """
    mats = build_matrices_from_params(est, params)
    T = np.asarray(mats.transition, dtype=float)

    eig_full = np.linalg.eigvals(T)
    abs_full = np.abs(eig_full)

    integrated = set(integrated_state_names)
    stationary_idx = [i for i, name in enumerate(STATE_NAMES) if name not in integrated]
    T_stat = T[np.ix_(stationary_idx, stationary_idx)]
    eig_stat = np.linalg.eigvals(T_stat)
    abs_stat = np.abs(eig_stat)

    full_spectral_radius = float(np.max(abs_full))
    stat_spectral_radius = float(np.max(abs_stat))
    n_explosive_full = int(np.sum(abs_full > 1.0 + explosive_tol))
    n_explosive_stat = int(np.sum(abs_stat > 1.0 + explosive_tol))
    n_unit_full = int(np.sum(np.abs(abs_full - 1.0) <= unit_root_tol))

    solved = bool(np.isfinite(mats.solved_error) and mats.solved_error < 1e-7)
    stationary_stable = bool(n_explosive_stat == 0 and stat_spectral_radius < 1.0 + explosive_tol)
    full_nonexplosive_except_unit = bool(n_explosive_full == 0)

    out = pd.DataFrame([
        {
            "solved_iterations": mats.solved_iterations,
            "solved_error": mats.solved_error,
            "solver_converged_flag": solved,
            "full_spectral_radius": full_spectral_radius,
            "stationary_spectral_radius": stat_spectral_radius,
            "n_explosive_roots_full": n_explosive_full,
            "n_explosive_roots_stationary": n_explosive_stat,
            "n_unit_roots_full": n_unit_full,
            "stationary_stable_flag": stationary_stable,
            "full_nonexplosive_except_unit_flag": full_nonexplosive_except_unit,
            "diagnostic": _describe_pass_fail(
                solved and stationary_stable and full_nonexplosive_except_unit,
                "PASS: solved transition is stable after excluding declared integrated states.",
                "WARNING/FAIL: transition may be unstable, non-converged, or explosive.",
            ),
        }
    ])
    return out



def transition_eigenvalue_table(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    integrated_state_names: Sequence[str] = ("yp",),
) -> pd.DataFrame:
    """Return detailed full-system and stationary-block eigenvalue tables.

    What we are looking for
    -----------------------
    This is the granular companion to `transition_stability_diagnostics`.  It is
    useful when a model fails the stability summary and you want to inspect which
    roots are problematic.

    Pass / fail interpretation
    --------------------------
    Eigenvalues with modulus above one in the stationary block are failures.
    Full-system unit roots corresponding to declared integrated states are not
    automatic failures.
    """
    mats = build_matrices_from_params(est, params)
    T = np.asarray(mats.transition, dtype=float)

    rows: List[Dict[str, Any]] = []
    for block_name, idx in [
        ("full", list(range(N_STATE))),
        ("stationary", [i for i, name in enumerate(STATE_NAMES) if name not in set(integrated_state_names)]),
    ]:
        eigvals = np.linalg.eigvals(T[np.ix_(idx, idx)])
        for k, eig in enumerate(eigvals):
            rows.append(
                {
                    "block": block_name,
                    "root": k,
                    "real": float(np.real(eig)),
                    "imag": float(np.imag(eig)),
                    "modulus": float(np.abs(eig)),
                    "explosive_flag": bool(np.abs(eig) > 1.0 + 1e-6),
                }
            )
    return pd.DataFrame(rows)



def transition_stability_over_draws(
    est: BayesianGlobalQPM,
    posterior: Any,
    *,
    max_draws: Optional[int] = None,
    integrated_state_names: Sequence[str] = ("yp",),
) -> pd.DataFrame:
    """Evaluate transition stability across posterior parameter draws.

    What we are looking for
    -----------------------
    A point estimate can look stable while nontrivial posterior mass implies
    unstable models.  This function explicitly solves the QPM for every draw and
    records whether the implied dynamics are stable.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * nearly all posterior draws solve;
        * nearly all posterior draws have stationary spectral radius below one.

    Fail-like behavior:
        * many posterior draws fail to solve;
        * many posterior draws imply explosive stationary roots.

    Ambiguous cases
    ---------------
    Occasional failed draws can occur with diffuse posteriors and wide supports.
    A high failure share means the posterior places material mass on unusable
    economic models.
    """
    draws = posterior_draws_to_natural_frame(est, posterior, max_draws=max_draws)
    rows: List[Dict[str, Any]] = []
    for draw_id, row in draws.iterrows():
        try:
            diag = transition_stability_diagnostics(
                est,
                row.to_dict(),
                integrated_state_names=integrated_state_names,
            ).iloc[0].to_dict()
            diag["draw"] = draw_id
            diag["solve_failed_exception"] = False
        except Exception as exc:
            diag = {
                "draw": draw_id,
                "solved_iterations": np.nan,
                "solved_error": np.inf,
                "solver_converged_flag": False,
                "full_spectral_radius": np.nan,
                "stationary_spectral_radius": np.nan,
                "n_explosive_roots_full": np.nan,
                "n_explosive_roots_stationary": np.nan,
                "n_unit_roots_full": np.nan,
                "stationary_stable_flag": False,
                "full_nonexplosive_except_unit_flag": False,
                "diagnostic": f"FAIL: exception while solving transition: {exc}",
                "solve_failed_exception": True,
            }
        rows.append(diag)
    return pd.DataFrame(rows)



def summarize_stability_over_draws(stability_draws: pd.DataFrame) -> pd.DataFrame:
    """Summarize posterior stability diagnostics.

    What we are looking for
    -----------------------
    This condenses draw-by-draw stability into shares and quantiles that are easy
    to report.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior: solve failure share and unstable share are near zero.
    Fail-like behavior: nontrivial posterior mass on unstable or unsolved models.
    """
    df = stability_draws.copy()
    out = {
        "n_draws": len(df),
        "solve_failure_share": float((~df["solver_converged_flag"].fillna(False)).mean()),
        "stationary_unstable_share": float((~df["stationary_stable_flag"].fillna(False)).mean()),
        "full_explosive_share": float((~df["full_nonexplosive_except_unit_flag"].fillna(False)).mean()),
        "stationary_spectral_radius_mean": float(df["stationary_spectral_radius"].mean(skipna=True)),
        "stationary_spectral_radius_p50": float(df["stationary_spectral_radius"].quantile(0.50)),
        "stationary_spectral_radius_p95": float(df["stationary_spectral_radius"].quantile(0.95)),
        "stationary_spectral_radius_max": float(df["stationary_spectral_radius"].max(skipna=True)),
    }
    out["diagnostic"] = _describe_pass_fail(
        out["solve_failure_share"] < 0.01 and out["stationary_unstable_share"] < 0.01,
        "PASS: posterior mass is concentrated on solved and stable transition systems.",
        "WARNING/FAIL: material posterior mass implies unsolved or unstable dynamics.",
    )
    return pd.DataFrame([out])


# -----------------------------------------------------------------------------
# Latent-state diagnostics
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class StateEstimateResult:
    """Container for state estimates and uncertainty bands."""

    wide: pd.DataFrame
    long: pd.DataFrame



def extract_state_estimates(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    kind: str = "smoothed",
    interval: float = 0.90,
    include_derived: bool = True,
) -> StateEstimateResult:
    """Extract latent-state estimates with uncertainty bands.

    Parameters
    ----------
    est : BayesianGlobalQPM
        Fitted estimator.

    params : object
        Estimated parameters in any accepted format.

    kind : {"smoothed", "filtered"}, default "smoothed"
        Smoothed states use the whole sample and are appropriate for historical
        interpretation.  Filtered states use information available up to each
        date and are closer to real-time estimates.

    interval : float, default 0.90
        Central state interval.

    include_derived : bool, default True
        If True, add economically labeled derived series such as output gap,
        potential output, neutral nominal rate, and observed level counterparts.

    What we are looking for
    -----------------------
    Latent states are central to the QPM.  A model with plausible parameters can
    still produce implausible potential output, neutral rates, or exchange-rate
    equilibria.  We therefore extract both means and uncertainty bands.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * output gap moves cyclically and is not mechanically identical to GDP;
        * neutral real rate is smooth enough to be interpretable;
        * potential output does not chase every GDP wiggle;
        * uncertainty bands are finite and economically plausible.

    Fail-like behavior:
        * state variances explode;
        * potential output exactly tracks observed output;
        * output gap is implausibly always positive/negative;
        * neutral rate jumps wildly quarter to quarter.

    Ambiguous cases
    ---------------
    Wide uncertainty bands are not themselves a failure.  They can honestly
    reflect weak identification, especially for neutral rates and output gaps.
    """
    p = coerce_natural_params(est, params)
    z = _normal_z(interval)
    kind = kind.lower()
    if kind not in {"smoothed", "filtered"}:
        raise ValueError("kind must be 'smoothed' or 'filtered'.")

    if kind == "smoothed":
        res = est.model.smooth_natural(p)
        state = np.asarray(res.smoothed_state, dtype=float).T
        cov = np.asarray(res.smoothed_state_cov, dtype=float).transpose(2, 0, 1)
    else:
        res = est.model.filter_natural(p)
        state = np.asarray(res.filtered_state, dtype=float).T
        cov = np.asarray(res.filtered_state_cov, dtype=float).transpose(2, 0, 1)

    idx = est.data.index
    means = pd.DataFrame(state, index=idx, columns=STATE_NAMES)
    stds = pd.DataFrame(
        np.sqrt(np.maximum(np.diagonal(cov, axis1=1, axis2=2), 0.0)),
        index=idx,
        columns=[f"{name}_std" for name in STATE_NAMES],
    )

    wide = means.copy()
    for name in STATE_NAMES:
        wide[f"{name}_std"] = stds[f"{name}_std"]
        wide[f"{name}_lower"] = wide[name] - z * wide[f"{name}_std"]
        wide[f"{name}_upper"] = wide[name] + z * wide[f"{name}_std"]

    if include_derived:
        # Derived means.
        wide["output_gap"] = wide["x"]
        wide["inflation_gap"] = wide["pi"]
        wide["fx_gap"] = wide["q"]
        wide["potential_output"] = wide["yp"]
        wide["potential_growth"] = wide["gp"]
        wide["neutral_real_rate"] = wide["rn"]
        wide["equilibrium_fx"] = wide["sbar"]
        wide["inflation_target"] = wide["pi_target"]
        wide["nominal_neutral_rate"] = wide["rn"] + wide["pi_target"]
        wide["output_level"] = wide["yp"] + wide["x"]
        wide["inflation_level"] = wide["pi_target"] + wide["pi"]
        wide["fx_level"] = wide["sbar"] + wide["q"]
        wide["interest_rate_level"] = wide["i"]
        wide["interest_rate_gap"] = wide["i"] - wide["nominal_neutral_rate"]

        # Derived standard deviations for linear combinations.
        weights = {
            "nominal_neutral_rate": {"rn": 1.0, "pi_target": 1.0},
            "output_level": {"yp": 1.0, "x": 1.0},
            "inflation_level": {"pi_target": 1.0, "pi": 1.0},
            "fx_level": {"sbar": 1.0, "q": 1.0},
            "interest_rate_gap": {"i": 1.0, "rn": -1.0, "pi_target": -1.0},
        }
        for var, spec in weights.items():
            w = np.zeros(N_STATE)
            for sname, coeff in spec.items():
                w[STATE_INDEX[sname]] = coeff
            var_std = np.array([math.sqrt(max(float(w @ cov_t @ w), 0.0)) for cov_t in cov])
            wide[f"{var}_std"] = var_std
            wide[f"{var}_lower"] = wide[var] - z * var_std
            wide[f"{var}_upper"] = wide[var] + z * var_std

        # Direct aliases inherit uncertainty from their base state.
        aliases = {
            "output_gap": "x",
            "inflation_gap": "pi",
            "fx_gap": "q",
            "potential_output": "yp",
            "potential_growth": "gp",
            "neutral_real_rate": "rn",
            "equilibrium_fx": "sbar",
            "inflation_target": "pi_target",
            "interest_rate_level": "i",
        }
        for alias, base in aliases.items():
            wide[f"{alias}_std"] = wide[f"{base}_std"]
            wide[f"{alias}_lower"] = wide[f"{base}_lower"]
            wide[f"{alias}_upper"] = wide[f"{base}_upper"]

    # Build long table for plotting/reporting.
    variables = [c for c in wide.columns if not c.endswith(("_std", "_lower", "_upper"))]
    rows: List[Dict[str, Any]] = []
    for t in wide.index:
        for var in variables:
            rows.append(
                {
                    "period": t,
                    "variable": var,
                    "mean": float(wide.loc[t, var]),
                    "std": float(wide.loc[t, f"{var}_std"]) if f"{var}_std" in wide else np.nan,
                    "lower": float(wide.loc[t, f"{var}_lower"]) if f"{var}_lower" in wide else np.nan,
                    "upper": float(wide.loc[t, f"{var}_upper"]) if f"{var}_upper" in wide else np.nan,
                    "kind": kind,
                    "interval": interval,
                }
            )
    long = pd.DataFrame(rows)
    return StateEstimateResult(wide=wide, long=long)



def summarize_state_estimates(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    kind: str = "smoothed",
    interval: float = 0.90,
    variables: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Summarize latent states and derived natural variables.

    What we are looking for
    -----------------------
    This function turns state paths into compact diagnostics: mean, volatility,
    min/max, last value, average uncertainty, and positive/negative shares.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior depends on the variable.  Output gaps should usually
    change sign over a long sample.  Neutral rates and potential growth should
    not be implausibly volatile.  Gaps should not drift persistently in one
    direction unless the sample genuinely contains a long disequilibrium period.

    Fail-like behavior includes explosive paths, huge average uncertainty, or
    gaps that are permanently one-sided without a convincing economic story.
    """
    states = extract_state_estimates(est, params, kind=kind, interval=interval).wide
    if variables is None:
        variables = [
            "output_gap",
            "inflation_gap",
            "fx_gap",
            "interest_rate_gap",
            "potential_output",
            "potential_growth",
            "neutral_real_rate",
            "equilibrium_fx",
            "nominal_neutral_rate",
        ]

    rows: List[Dict[str, Any]] = []
    for var in variables:
        if var not in states.columns:
            raise ValueError(f"Variable '{var}' is not available in the state estimate table.")
        s = states[var].astype(float)
        std_col = f"{var}_std"
        uncertainty = states[std_col].astype(float) if std_col in states else pd.Series(np.nan, index=s.index)
        rows.append(
            {
                "variable": var,
                "mean": float(s.mean()),
                "std": float(s.std(ddof=1)),
                "min": float(s.min()),
                "max": float(s.max()),
                "last": float(s.iloc[-1]),
                "mean_abs": float(s.abs().mean()),
                "share_positive": float((s > 0).mean()),
                "share_negative": float((s < 0).mean()),
                "last_uncertainty_std": float(uncertainty.iloc[-1]),
                "mean_uncertainty_std": float(uncertainty.mean()),
                "first_date": s.index[0],
                "last_date": s.index[-1],
            }
        )
    return pd.DataFrame(rows)



def plot_state_diagnostics(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    variables: Sequence[str] = ("output_gap", "neutral_real_rate", "potential_output", "fx_gap"),
    kind: str = "smoothed",
    interval: float = 0.90,
    ncols: int = 2,
    figsize_per_panel: Tuple[float, float] = (6.0, 3.6),
):
    """Plot latent states with uncertainty bands.

    What we are looking for
    -----------------------
    These plots diagnose whether the latent objects are economically sensible:
    output gap, neutral real rate, potential output, FX equilibrium/gap, and so
    on.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * states move smoothly enough to be interpretable;
        * gaps are cyclical rather than explosive;
        * uncertainty bands are finite;
        * potential/equilibrium components do not simply replicate observed
          levels unless measurement noise is intentionally tiny.

    Fail-like behavior:
        * state path explodes;
        * confidence band explodes;
        * latent state absorbs virtually all high-frequency measurement noise;
        * economically impossible signs persist for the full sample.
    """
    states = extract_state_estimates(est, params, kind=kind, interval=interval).wide
    variables = list(variables)
    ncols = max(1, int(ncols))
    nrows = int(math.ceil(len(variables) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    x = np.arange(len(states.index))
    labels = [str(v) for v in states.index]
    for ax, var in zip(axes_flat, variables):
        if var not in states.columns:
            raise ValueError(f"Variable '{var}' is not available.")
        ax.plot(x, states[var].to_numpy(dtype=float), label=var)
        if f"{var}_lower" in states and f"{var}_upper" in states:
            ax.fill_between(
                x,
                states[f"{var}_lower"].to_numpy(dtype=float),
                states[f"{var}_upper"].to_numpy(dtype=float),
                alpha=0.20,
                label=f"{interval:.0%} interval",
            )
        ax.axhline(0.0, linewidth=0.8)
        ax.set_title(var)
        if len(x) > 0:
            tick_idx = np.linspace(0, len(x) - 1, min(8, len(x))).astype(int)
            ax.set_xticks(tick_idx)
            ax.set_xticklabels([labels[i] for i in tick_idx], rotation=45, ha="right")
        ax.legend(fontsize=8)

    for ax in axes_flat[len(variables):]:
        ax.remove()
    fig.suptitle(f"QPM latent-state diagnostics ({kind}, {interval:.0%} interval)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig, axes, states


# -----------------------------------------------------------------------------
# Kalman innovation and one-step forecast diagnostics
# -----------------------------------------------------------------------------


def extract_measurement_innovations(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    interval: float = 0.90,
) -> pd.DataFrame:
    """Extract one-step-ahead Kalman measurement innovations.

    The one-step-ahead innovation is:

        v_t = y_t - E[y_t | data through t-1].

    Its covariance is:

        F_t = Var(v_t | data through t-1).

    Parameters
    ----------
    est : BayesianGlobalQPM
        Fitted estimator.

    params : object
        Estimated parameters.

    interval : float, default 0.90
        Predictive interval used to report coverage diagnostics.

    What we are looking for
    -----------------------
    If the state-space model is well specified, standardized innovations should
    behave roughly like white noise: mean near zero, variance near one, little
    autocorrelation, and predictive-interval coverage near the nominal level.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * standardized innovation mean near zero;
        * standardized innovation standard deviation near one;
        * little serial correlation;
        * empirical interval coverage close to nominal coverage.

    Fail-like behavior:
        * persistent innovations;
        * variance much larger/smaller than one;
        * systematic bias;
        * many observations outside predictive intervals.
    """
    p = coerce_natural_params(est, params)
    z = _normal_z(interval)
    res = est.model.filter_natural(p)

    # statsmodels stores forecast errors as arrays shaped (k_endog, nobs).
    err = np.asarray(res.forecasts_error, dtype=float).T
    err_cov = np.asarray(res.forecasts_error_cov, dtype=float).transpose(2, 0, 1)

    if hasattr(res, "standardized_forecasts_error"):
        zerr = np.asarray(res.standardized_forecasts_error, dtype=float).T
    else:
        zerr = np.full_like(err, np.nan)
        for t in range(err.shape[0]):
            diag = np.diag(err_cov[t])
            zerr[t] = err[t] / np.sqrt(np.maximum(diag, 1e-300))

    rows: List[Dict[str, Any]] = []
    for t_idx, period in enumerate(est.data.index):
        for obs_name in OBS_NAMES:
            j = OBS_INDEX[obs_name]
            variance = float(err_cov[t_idx, j, j])
            std = math.sqrt(max(variance, 0.0))
            e = float(err[t_idx, j])
            if not np.isfinite(e):
                continue
            rows.append(
                {
                    "period": period,
                    "observable": obs_name,
                    "innovation": e,
                    "innovation_std": std,
                    "standardized_innovation": float(zerr[t_idx, j]),
                    "lower_error_band": -z * std,
                    "upper_error_band": z * std,
                    "inside_interval": bool(abs(e) <= z * std) if std > 0 else np.nan,
                    "interval": interval,
                }
            )
    return pd.DataFrame(rows)



def diagnose_measurement_innovations(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    interval: float = 0.90,
    mean_abs_threshold: float = 0.25,
    std_band: Tuple[float, float] = (0.75, 1.25),
    autocorr_abs_threshold: float = 0.25,
    coverage_tolerance: float = 0.10,
) -> pd.DataFrame:
    """Summarize Kalman measurement innovations by observable.

    What we are looking for
    -----------------------
    Standardized innovations should be approximately white-noise-like.  This is
    a direct check of whether the observation equations and transition system are
    jointly consistent with the data.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * abs(mean standardized innovation) <= 0.25;
        * standardized innovation std between 0.75 and 1.25;
        * abs(AR1) <= 0.25;
        * predictive interval coverage is close to nominal.

    Fail-like behavior:
        * nonzero mean: bias;
        * std far from one: covariance misspecification;
        * serial correlation: missing dynamics;
        * low coverage: predictive uncertainty too narrow or misspecified.

    Ambiguous cases
    ---------------
    With small samples, these diagnostics are noisy.  Use them as warnings, not
    as formal hypothesis tests.
    """
    inn = extract_measurement_innovations(est, params, interval=interval)
    rows: List[Dict[str, Any]] = []
    for obs_name, g in inn.groupby("observable"):
        zerr = g["standardized_innovation"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if len(zerr) == 0:
            continue
        coverage = float(g["inside_interval"].dropna().mean()) if g["inside_interval"].notna().any() else np.nan
        mean_z = float(zerr.mean())
        std_z = float(zerr.std(ddof=1)) if len(zerr) > 1 else np.nan
        ar1 = _safe_autocorr(zerr, lag=1)
        outlier_share = float((zerr.abs() > 2.0).mean())
        bias_flag = bool(abs(mean_z) > mean_abs_threshold)
        std_flag = bool(np.isfinite(std_z) and not (std_band[0] <= std_z <= std_band[1]))
        ar_flag = bool(np.isfinite(ar1) and abs(ar1) > autocorr_abs_threshold)
        coverage_flag = bool(np.isfinite(coverage) and abs(coverage - interval) > coverage_tolerance)
        rows.append(
            {
                "observable": obs_name,
                "n_obs": int(len(zerr)),
                "innovation_mean": float(g["innovation"].mean()),
                "innovation_rmse": float(np.sqrt(np.mean(np.square(g["innovation"].astype(float))))),
                "standardized_mean": mean_z,
                "standardized_std": std_z,
                "standardized_ar1": ar1,
                "outlier_share_abs_z_gt_2": outlier_share,
                "coverage": coverage,
                "bias_flag": bias_flag,
                "std_flag": std_flag,
                "autocorrelation_flag": ar_flag,
                "coverage_flag": coverage_flag,
                "any_warning_flag": bias_flag or std_flag or ar_flag or coverage_flag,
            }
        )
    return pd.DataFrame(rows)



def one_step_forecast_diagnostics(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    interval: float = 0.90,
) -> pd.DataFrame:
    """Compute one-step-ahead forecast-error diagnostics.

    What we are looking for
    -----------------------
    This repackages the Kalman innovations as forecast diagnostics: bias, RMSE,
    MAE, and coverage of one-step-ahead predictive intervals.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * small bias relative to RMSE;
        * interval coverage close to the nominal interval;
        * no single observable dominates the model's forecast errors.

    Fail-like behavior:
        * systematic positive/negative errors;
        * poor interval coverage;
        * very large errors concentrated in one block, suggesting that block is
          misspecified.
    """
    inn = extract_measurement_innovations(est, params, interval=interval)
    rows: List[Dict[str, Any]] = []
    for obs_name, g in inn.groupby("observable"):
        e = g["innovation"].astype(float)
        rows.append(
            {
                "observable": obs_name,
                "n_obs": int(e.notna().sum()),
                "bias": float(e.mean()),
                "mae": float(e.abs().mean()),
                "rmse": float(np.sqrt(np.mean(np.square(e)))),
                "mean_innovation_std": float(g["innovation_std"].mean()),
                "coverage": float(g["inside_interval"].dropna().mean()),
                "interval": interval,
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Structural residual diagnostics
# -----------------------------------------------------------------------------


def _state_frame_for_residuals(
    est: BayesianGlobalQPM,
    params: Mapping[str, float],
    kind: str,
) -> pd.DataFrame:
    """Internal helper returning state means for residual reconstruction."""
    result = extract_state_estimates(est, params, kind=kind, include_derived=False)
    return result.wide.loc[:, STATE_NAMES].copy()



def reconstruct_structural_residuals(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    kind: str = "smoothed",
) -> pd.DataFrame:
    """Reconstruct QPM structural residuals equation by equation.

    The residuals are computed from the model equations, not taken from an
    already-existing residual object.  For each date t >= 1, the function uses:

    * the estimated state vector a_t;
    * the lagged state vector a_{t-1};
    * the solved transition matrix to compute model-consistent expectations;
    * the hybrid-expectations equations;
    * the structural equations for IS, Phillips, FX, Taylor, and latent AR(1)s.

    What we are looking for
    -----------------------
    Structural residuals should look like shocks rather than omitted dynamics.
    They should be centered, not too persistent, and not obviously correlated
    with variables that should already enter the equation.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * residual means near zero;
        * low autocorrelation;
        * no long episodes of same-sign residuals;
        * no explosive residual variance.

    Fail-like behavior:
        * IS residuals are persistent: missing activity dynamics;
        * Phillips residuals correlate with commodity/FX movements: missing pass
          through terms;
        * Taylor residuals are persistent: policy rule too rigid or regime shift;
        * latent AR shocks are huge: state process too restrictive.

    Ambiguous cases
    ---------------
    A one-time crisis can generate large structural residuals without invaliding
    the model.  The issue is whether residuals are systematically patterned.
    """
    p = coerce_natural_params(est, params)
    mats = build_matrices_from_params(est, p)
    states = _state_frame_for_residuals(est, p, kind=kind)

    Tmat = mats.transition
    cvec = mats.state_intercept

    rows: List[Dict[str, Any]] = []
    idx = states.index
    arr = states.to_numpy(dtype=float)

    for t in range(1, len(states)):
        a_t = arr[t]
        a_lag = arr[t - 1]
        period = idx[t]

        # Model-consistent one-step-ahead expectations conditional on a_t.
        em_next = cvec + Tmat @ a_t
        eh_x = p["omega_x"] * em_next[STATE_INDEX["x"]] + (1.0 - p["omega_x"]) * a_lag[STATE_INDEX["x"]]
        eh_pi = p["omega_pi"] * em_next[STATE_INDEX["pi"]] + (1.0 - p["omega_pi"]) * a_lag[STATE_INDEX["pi"]]
        eh_q = p["omega_q"] * em_next[STATE_INDEX["q"]] + (1.0 - p["omega_q"]) * a_lag[STATE_INDEX["q"]]
        em_i = em_next[STATE_INDEX["i"]]

        x = a_t[STATE_INDEX["x"]]
        pi = a_t[STATE_INDEX["pi"]]
        q = a_t[STATE_INDEX["q"]]
        i_rate = a_t[STATE_INDEX["i"]]
        rn = a_t[STATE_INDEX["rn"]]
        yp = a_t[STATE_INDEX["yp"]]
        gp = a_t[STATE_INDEX["gp"]]
        sbar = a_t[STATE_INDEX["sbar"]]
        xstar = a_t[STATE_INDEX["xstar"]]
        fiscal = a_t[STATE_INDEX["fiscal"]]
        commodity = a_t[STATE_INDEX["commodity"]]
        i_star = a_t[STATE_INDEX["i_star"]]
        risk = a_t[STATE_INDEX["risk"]]
        pi_target = a_t[STATE_INDEX["pi_target"]]

        x_lag = a_lag[STATE_INDEX["x"]]
        pi_lag = a_lag[STATE_INDEX["pi"]]
        q_lag = a_lag[STATE_INDEX["q"]]
        i_lag = a_lag[STATE_INDEX["i"]]
        rn_lag = a_lag[STATE_INDEX["rn"]]
        yp_lag = a_lag[STATE_INDEX["yp"]]
        gp_lag = a_lag[STATE_INDEX["gp"]]
        sbar_lag = a_lag[STATE_INDEX["sbar"]]

        real_rate_gap = (em_i - eh_pi) - rn

        is_fitted = (
            p["beta1"] * x_lag
            + p["beta2"] * eh_x
            + p["beta3"] * xstar
            - p["beta4"] * real_rate_gap
            + p["beta5"] * fiscal
            + p["beta6"] * q
        )
        pc_fitted = (
            p["alpha1"] * pi_lag
            + p["alpha2"] * eh_pi
            + p["alpha3"] * x
            + p["alpha4"] * xstar
            + p["alpha5"] * commodity
            + p["alpha6"] * q
        )
        fx_fitted = p["delta1"] * eh_q + (p["delta2"] / 4.0) * (i_rate - i_star - risk)
        taylor_fitted = (
            p["rho_i"] * i_lag
            + (1.0 - p["rho_i"])
            * (rn + pi_target + p["phi_pi"] * pi + p["phi_x"] * x)
        )
        rn_fitted = (1.0 - p["rho_r"]) * p["rn_bar"] + p["rho_r"] * rn_lag
        gp_fitted = (1.0 - p["rho_g"]) * p["gp_bar"] + p["rho_g"] * gp_lag
        yp_identity_fitted = yp_lag + gp
        sbar_fitted = (1.0 - p["rho_s"]) * p["sbar_bar"] + p["rho_s"] * sbar_lag

        residuals = {
            "is_residual": x - is_fitted,
            "phillips_residual": pi - pc_fitted,
            "fx_residual": q - fx_fitted,
            "taylor_residual": i_rate - taylor_fitted,
            "neutral_rate_shock": rn - rn_fitted,
            "potential_growth_shock": gp - gp_fitted,
            "potential_output_identity_residual": yp - yp_identity_fitted,
            "equilibrium_fx_shock": sbar - sbar_fitted,
        }

        # Exogenous AR(1) shocks are included for completeness.  These are not
        # the main structural blocks, but they diagnose whether scenario-driving
        # variables are well represented by their auxiliary AR(1)s.
        for name in EXOG_STATE_NAMES:
            rho = est.model.exog_ar1.rhos[name]
            mu = est.model.exog_ar1.means[name]
            value = a_t[STATE_INDEX[name]]
            lag = a_lag[STATE_INDEX[name]]
            residuals[f"{name}_ar1_shock"] = value - ((1.0 - rho) * mu + rho * lag)

        common = {
            "period": period,
            "real_rate_gap": real_rate_gap,
            "eh_x_next": eh_x,
            "eh_pi_next": eh_pi,
            "eh_q_next": eh_q,
            "em_i_next": em_i,
        }
        for name, value in residuals.items():
            row = dict(common)
            row["residual"] = name
            row["value"] = float(value)
            rows.append(row)

    return pd.DataFrame(rows)



def diagnose_structural_residuals(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    kind: str = "smoothed",
    mean_abs_threshold_in_sd: float = 0.25,
    autocorr_abs_threshold: float = 0.25,
    outlier_z_threshold: float = 2.5,
) -> pd.DataFrame:
    """Summarize structural residual behavior.

    What we are looking for
    -----------------------
    Structural residuals should resemble shocks: centered, not highly persistent,
    and not dominated by repeated outliers.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * mean small relative to residual standard deviation;
        * AR(1) modest;
        * outlier share not excessive.

    Fail-like behavior:
        * persistent residuals suggest omitted dynamics;
        * nonzero mean suggests bias in the equation;
        * many outliers suggest fat-tailed shocks, crisis observations, or
          missing nonlinearities/regimes.
    """
    resid = reconstruct_structural_residuals(est, params, kind=kind)
    rows: List[Dict[str, Any]] = []
    for name, g in resid.groupby("residual"):
        s = g["value"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) == 0:
            continue
        sd = float(s.std(ddof=1)) if len(s) > 1 else np.nan
        mean = float(s.mean())
        mean_in_sd = abs(mean) / sd if np.isfinite(sd) and sd > 0 else np.nan
        ar1 = _safe_autocorr(s, lag=1)
        z = (s - mean) / sd if np.isfinite(sd) and sd > 0 else pd.Series(np.nan, index=s.index)
        out_share = float((z.abs() > outlier_z_threshold).mean()) if z.notna().any() else np.nan
        mean_flag = bool(np.isfinite(mean_in_sd) and mean_in_sd > mean_abs_threshold_in_sd)
        ar_flag = bool(np.isfinite(ar1) and abs(ar1) > autocorr_abs_threshold)
        out_flag = bool(np.isfinite(out_share) and out_share > 0.05)
        rows.append(
            {
                "residual": name,
                "n_obs": int(len(s)),
                "mean": mean,
                "std": sd,
                "mean_abs_in_sd": mean_in_sd,
                "ar1": ar1,
                "min": float(s.min()),
                "max": float(s.max()),
                f"outlier_share_abs_z_gt_{outlier_z_threshold}": out_share,
                "mean_flag": mean_flag,
                "autocorrelation_flag": ar_flag,
                "outlier_flag": out_flag,
                "any_warning_flag": mean_flag or ar_flag or out_flag,
            }
        )
    return pd.DataFrame(rows)



def plot_structural_residuals(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    residuals: Optional[Sequence[str]] = None,
    kind: str = "smoothed",
    ncols: int = 2,
    figsize_per_panel: Tuple[float, float] = (6.0, 3.2),
):
    """Plot selected structural residuals over time.

    What we are looking for
    -----------------------
    Visual residual plots help identify episodes where equations systematically
    miss the data: persistent runs, crisis outliers, regime shifts, or missing
    variables.

    Pass / fail interpretation
    --------------------------
    Pass-like residual plots are centered and irregular.  Fail-like plots show
    persistent signs, trends, clustering of large errors, or obvious crisis
    episodes that dominate estimation.
    """
    df = reconstruct_structural_residuals(est, params, kind=kind)
    if residuals is None:
        residuals = [
            "is_residual",
            "phillips_residual",
            "fx_residual",
            "taylor_residual",
            "neutral_rate_shock",
            "potential_growth_shock",
        ]
    residuals = list(residuals)
    ncols = max(1, int(ncols))
    nrows = int(math.ceil(len(residuals) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for ax, resid_name in zip(axes_flat, residuals):
        g = df[df["residual"] == resid_name]
        if g.empty:
            raise ValueError(f"Residual '{resid_name}' is not available.")
        x = np.arange(len(g))
        ax.plot(x, g["value"].to_numpy(dtype=float), label=resid_name)
        ax.axhline(0.0, linewidth=0.8)
        labels = [str(v) for v in g["period"]]
        if len(x) > 0:
            tick_idx = np.linspace(0, len(x) - 1, min(8, len(x))).astype(int)
            ax.set_xticks(tick_idx)
            ax.set_xticklabels([labels[i] for i in tick_idx], rotation=45, ha="right")
        ax.set_title(resid_name)
        ax.legend(fontsize=8)

    for ax in axes_flat[len(residuals):]:
        ax.remove()
    fig.suptitle(f"QPM structural residuals ({kind} states)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig, axes, df


# -----------------------------------------------------------------------------
# Impulse response diagnostics
# -----------------------------------------------------------------------------


def compute_irf(
    est: BayesianGlobalQPM,
    params: Any,
    *,
    shock: str,
    shock_size: float = 1.0,
    horizons: int = 16,
    include_observables: bool = True,
) -> pd.DataFrame:
    """Compute a deterministic impulse response from the solved transition law.

    Parameters
    ----------
    shock : str
        Name of the structural shock, e.g. "eps_i", "eps_x", "eps_pi",
        "eps_q", "eps_r", "eps_g", or an exogenous shock like "eps_risk".

    shock_size : float, default 1.0
        Size of the shock in the units of the structural equation innovation.

    horizons : int, default 16
        Number of horizons to report.  Horizon 0 is the impact period.

    What we are looking for
    -----------------------
    IRFs diagnose whether the estimated transmission mechanism is economically
    sensible.  Individual coefficients can be hard to interpret in a system with
    feedback and expectations; IRFs reveal the total dynamic response.

    Pass / fail interpretation
    --------------------------
    Pass-like examples:
        * monetary tightening lowers output gap and inflation over time;
        * positive output-gap shock raises inflation;
        * FX depreciation raises inflation;
        * risk shock affects FX and activity in the expected direction.

    Fail-like examples:
        * monetary tightening persistently raises inflation without a coherent
          price-puzzle explanation;
        * output-gap shock lowers inflation despite a positive Phillips slope;
        * FX shock has no effect despite nonzero FX pass-through.

    Ambiguous cases
    ---------------
    Short-run signs can be ambiguous in forward-looking systems with strong
    policy reaction.  Focus on the full profile, peak responses, and cumulative
    responses rather than one horizon only.
    """
    if shock not in SHOCK_INDEX:
        raise ValueError(f"Unknown shock '{shock}'. Available shocks: {SHOCK_NAMES}")
    if horizons <= 0:
        raise ValueError("horizons must be positive.")

    mats = build_matrices_from_params(est, params)
    T = mats.transition
    R = mats.selection
    Z = mats.design

    da = R[:, SHOCK_INDEX[shock]] * shock_size
    rows: List[Dict[str, Any]] = []
    for h in range(horizons):
        row: Dict[str, Any] = {"horizon": h, "shock": shock, "shock_size": shock_size}
        for name in STATE_NAMES:
            row[name] = float(da[STATE_INDEX[name]])

        # Derived economic responses.
        row["output_gap"] = row["x"]
        row["inflation_gap"] = row["pi"]
        row["fx_gap"] = row["q"]
        row["policy_rate"] = row["i"]
        row["neutral_real_rate"] = row["rn"]
        row["potential_output"] = row["yp"]
        row["equilibrium_fx"] = row["sbar"]
        row["nominal_neutral_rate"] = row["rn"] + row["pi_target"]
        row["interest_rate_gap"] = row["i"] - row["nominal_neutral_rate"]
        row["output_level"] = row["yp"] + row["x"]
        row["inflation_level"] = row["pi_target"] + row["pi"]
        row["fx_level"] = row["sbar"] + row["q"]

        if include_observables:
            dy = Z @ da
            for obs_name in OBS_NAMES:
                row[f"obs_{obs_name}"] = float(dy[OBS_INDEX[obs_name]])
        rows.append(row)
        da = T @ da

    return pd.DataFrame(rows)



def summarize_irf(
    irf: pd.DataFrame,
    *,
    variables: Sequence[str] = ("output_gap", "inflation_gap", "fx_gap", "policy_rate"),
    cumulative_horizon: Optional[int] = None,
) -> pd.DataFrame:
    """Summarize impulse responses by variable.

    What we are looking for
    -----------------------
    IRF plots are intuitive, but tables make consistency checks easier.  This
    function reports impact, peak, trough, timing, final response, and cumulative
    response.

    Pass / fail interpretation
    --------------------------
    Pass/fail depends on the shock.  For example, after a monetary shock, the
    inflation response should usually be negative at some horizon.  After an FX
    gap shock, inflation should usually be positive at short horizons.  The
    summary tells us where and when those responses occur.
    """
    variables = list(variables)
    if cumulative_horizon is None:
        cumulative_horizon = int(irf["horizon"].max())
    rows: List[Dict[str, Any]] = []
    for var in variables:
        if var not in irf.columns:
            raise ValueError(f"Variable '{var}' is not available in IRF table.")
        g = irf[irf["horizon"] <= cumulative_horizon]
        s = g[var].astype(float)
        h = g["horizon"].to_numpy()
        max_idx = int(np.argmax(s.to_numpy()))
        min_idx = int(np.argmin(s.to_numpy()))
        rows.append(
            {
                "shock": irf["shock"].iloc[0],
                "variable": var,
                "impact": float(s.iloc[0]),
                "peak": float(s.iloc[max_idx]),
                "peak_horizon": int(h[max_idx]),
                "trough": float(s.iloc[min_idx]),
                "trough_horizon": int(h[min_idx]),
                "final_response": float(s.iloc[-1]),
                "cumulative_response": float(s.sum()),
                "cumulative_horizon": cumulative_horizon,
            }
        )
    return pd.DataFrame(rows)



def irf_over_posterior_draws(
    est: BayesianGlobalQPM,
    posterior: Any,
    *,
    shock: str,
    shock_size: float = 1.0,
    horizons: int = 16,
    variables: Sequence[str] = ("output_gap", "inflation_gap", "fx_gap", "policy_rate"),
    interval: float = 0.90,
    max_draws: Optional[int] = None,
) -> pd.DataFrame:
    """Compute IRF posterior bands by re-solving the model for each draw.

    What we are looking for
    -----------------------
    Point-estimate IRFs can hide parameter uncertainty.  Posterior IRF bands
    show whether a qualitative transmission channel is robust across the
    posterior or depends on a narrow set of parameter values.

    Pass / fail interpretation
    --------------------------
    Pass-like behavior:
        * posterior bands preserve the economically expected sign at relevant
          horizons;
        * bands are not explosively wide;
        * most draws solve and generate finite IRFs.

    Fail-like behavior:
        * bands include both large positive and negative responses at key
          horizons;
        * many draws fail to solve;
        * bands explode with horizon.
    """
    draws = posterior_draws_to_natural_frame(est, posterior, max_draws=max_draws)
    qlo, qhi, lo_name, hi_name = _quantile_names(interval)
    records: List[pd.DataFrame] = []
    failed = 0
    for draw_id, row in draws.iterrows():
        try:
            irf = compute_irf(
                est,
                row.to_dict(),
                shock=shock,
                shock_size=shock_size,
                horizons=horizons,
                include_observables=False,
            )
            keep = irf[["horizon", *variables]].copy()
            keep["draw"] = draw_id
            records.append(keep)
        except Exception:
            failed += 1
            continue

    if not records:
        raise RuntimeError("No posterior draw produced a valid IRF.")

    all_irfs = pd.concat(records, ignore_index=True)
    rows: List[Dict[str, Any]] = []
    for h, gh in all_irfs.groupby("horizon"):
        for var in variables:
            s = gh[var].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            rows.append(
                {
                    "shock": shock,
                    "horizon": h,
                    "variable": var,
                    "mean": float(s.mean()),
                    "median": float(s.median()),
                    lo_name: float(s.quantile(qlo)),
                    hi_name: float(s.quantile(qhi)),
                    "n_valid_draws": int(len(s)),
                    "n_failed_draws_total": int(failed),
                }
            )
    return pd.DataFrame(rows)



def plot_irf(
    irf: pd.DataFrame,
    *,
    variables: Sequence[str] = ("output_gap", "inflation_gap", "fx_gap", "policy_rate"),
    ncols: int = 2,
    figsize_per_panel: Tuple[float, float] = (5.8, 3.5),
):
    """Plot point-estimate impulse responses.

    What we are looking for
    -----------------------
    The graph should reveal the sign, persistence, and timing of model
    transmission after a structural shock.

    Pass / fail interpretation
    --------------------------
    A pass/fail reading is shock-specific.  Use the same logic as in
    `compute_irf` and `summarize_irf`: monetary shocks should tighten activity
    and inflation, FX shocks should pass through to inflation, and so on.
    """
    variables = list(variables)
    ncols = max(1, int(ncols))
    nrows = int(math.ceil(len(variables) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )
    axes_flat = axes.ravel()
    for ax, var in zip(axes_flat, variables):
        if var not in irf.columns:
            raise ValueError(f"Variable '{var}' is not in the IRF DataFrame.")
        ax.plot(irf["horizon"], irf[var], marker="o")
        ax.axhline(0.0, linewidth=0.8)
        ax.set_title(var)
        ax.set_xlabel("horizon")
        ax.set_ylabel("response")
    for ax in axes_flat[len(variables):]:
        ax.remove()
    shock = irf["shock"].iloc[0] if "shock" in irf else "shock"
    fig.suptitle(f"QPM impulse responses: {shock}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig, axes



def plot_irf_bands(
    irf_bands: pd.DataFrame,
    *,
    variables: Optional[Sequence[str]] = None,
    lower_col: Optional[str] = None,
    upper_col: Optional[str] = None,
    ncols: int = 2,
    figsize_per_panel: Tuple[float, float] = (5.8, 3.5),
):
    """Plot posterior IRF bands produced by `irf_over_posterior_draws`.

    What we are looking for
    -----------------------
    Posterior IRF bands diagnose whether qualitative dynamics are robust to
    parameter uncertainty.

    Pass / fail interpretation
    --------------------------
    Pass-like bands are reasonably tight and retain the expected sign over
    policy-relevant horizons.  Fail-like bands are explosive or span both large
    positive and negative values where theory expects a clear sign.
    """
    df = irf_bands.copy()
    if variables is None:
        variables = list(df["variable"].drop_duplicates())
    variables = list(variables)
    if lower_col is None or upper_col is None:
        pcols = [c for c in df.columns if c.startswith("p") and len(c) == 3]
        if len(pcols) >= 2:
            pcols = sorted(pcols)
            lower_col = lower_col or pcols[0]
            upper_col = upper_col or pcols[-1]
        else:
            raise ValueError("Could not infer lower/upper quantile columns.")

    ncols = max(1, int(ncols))
    nrows = int(math.ceil(len(variables) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )
    axes_flat = axes.ravel()
    for ax, var in zip(axes_flat, variables):
        g = df[df["variable"] == var].sort_values("horizon")
        ax.plot(g["horizon"], g["median"], label="median")
        ax.fill_between(g["horizon"], g[lower_col], g[upper_col], alpha=0.20, label="posterior interval")
        ax.axhline(0.0, linewidth=0.8)
        ax.set_title(var)
        ax.set_xlabel("horizon")
        ax.set_ylabel("response")
        ax.legend(fontsize=8)
    for ax in axes_flat[len(variables):]:
        ax.remove()
    shock = df["shock"].iloc[0] if "shock" in df else "shock"
    fig.suptitle(f"QPM posterior IRF bands: {shock}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig, axes


# -----------------------------------------------------------------------------
# Convenience text descriptions
# -----------------------------------------------------------------------------


def diagnostic_checklist() -> pd.DataFrame:
    """Return a checklist explaining the implemented diagnostics.

    This function does not compute model objects.  It is a readable guide for
    the workflow and is useful in notebooks before running the functions.
    """
    rows = [
        {
            "diagnostic": "parameter_posteriors",
            "function": "summarize_parameter_posteriors / plot_parameter_posteriors",
            "looking_for": "Identification, boundary pile-up, sign restrictions, prior-vs-posterior movement.",
            "pass": "Unimodal, informative posterior away from artificial boundaries.",
            "fail": "Flat/wide posterior, boundary pile-up, wrong sign, MAP far from posterior bulk.",
        },
        {
            "diagnostic": "transition_stability",
            "function": "transition_stability_diagnostics / transition_stability_over_draws",
            "looking_for": "Solved, non-explosive reduced-form dynamics.",
            "pass": "Stationary spectral radius below one and posterior mass mostly stable.",
            "fail": "Fixed-point nonconvergence or explosive stationary roots.",
        },
        {
            "diagnostic": "latent_states",
            "function": "extract_state_estimates / summarize_state_estimates / plot_state_diagnostics",
            "looking_for": "Plausible output gap, neutral rate, potential output, equilibrium FX.",
            "pass": "Finite uncertainty bands and economically interpretable state paths.",
            "fail": "Explosive states, gap always one-sided, potential output chasing all GDP noise.",
        },
        {
            "diagnostic": "measurement_innovations",
            "function": "extract_measurement_innovations / diagnose_measurement_innovations",
            "looking_for": "Kalman one-step errors behaving like standardized white noise.",
            "pass": "Mean near zero, std near one, little AR(1), interval coverage near nominal.",
            "fail": "Bias, serial correlation, poor coverage, variance far from one.",
        },
        {
            "diagnostic": "structural_residuals",
            "function": "reconstruct_structural_residuals / diagnose_structural_residuals",
            "looking_for": "Equation-level shocks, not omitted dynamics.",
            "pass": "Centered, low-persistence residuals with few repeated outliers.",
            "fail": "Persistent residuals, long same-sign runs, many outliers.",
        },
        {
            "diagnostic": "impulse_responses",
            "function": "compute_irf / summarize_irf / irf_over_posterior_draws",
            "looking_for": "Economically sensible dynamic transmission.",
            "pass": "IRF signs/magnitudes align with theory over relevant horizons.",
            "fail": "Perverse signs, explosive responses, or posterior bands too wide to interpret.",
        },
        {
            "diagnostic": "forecast_errors",
            "function": "one_step_forecast_diagnostics",
            "looking_for": "In-sample one-step forecast performance and predictive coverage.",
            "pass": "Low bias/RMSE and coverage near nominal.",
            "fail": "Systematic forecast bias or poor predictive interval coverage.",
        },
    ]
    return pd.DataFrame(rows)


__all__ = [
    "coerce_natural_params",
    "posterior_draws_to_natural_frame",
    "build_matrices_from_params",
    "summarize_parameter_posteriors",
    "plot_parameter_posteriors",
    "transition_stability_diagnostics",
    "transition_eigenvalue_table",
    "transition_stability_over_draws",
    "summarize_stability_over_draws",
    "StateEstimateResult",
    "extract_state_estimates",
    "summarize_state_estimates",
    "plot_state_diagnostics",
    "extract_measurement_innovations",
    "diagnose_measurement_innovations",
    "one_step_forecast_diagnostics",
    "reconstruct_structural_residuals",
    "diagnose_structural_residuals",
    "plot_structural_residuals",
    "compute_irf",
    "summarize_irf",
    "irf_over_posterior_draws",
    "plot_irf",
    "plot_irf_bands",
    "diagnostic_checklist",
]

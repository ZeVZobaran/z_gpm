"""
global_qpm_statsmodels.py

Package-oriented implementation of the flexible semi-structural QPM in
Global_QPM.pdf.

This version deliberately delegates the Kalman filter and smoother to
statsmodels' mature state-space machinery, while keeping the economic mapping
from the QPM equations to the state-space matrices explicit and editable.

The implementation has three layers:

1. A linear rational-expectations / hybrid-expectations solver.  Given natural
   parameter values, it solves the fixed point for the reduced-form transition
   law implied by the structural equations.

2. A statsmodels.tsa.statespace.MLEModel subclass.  It receives the transition,
   selection, state covariance, design, and observation covariance matrices and
   lets statsmodels run the Kalman filter and smoother.

3. A Bayesian wrapper.  It adds priors, parameter transformations, MAP
   estimation via scipy, and optional posterior simulation with PyMC's generic
   Metropolis sampler using the statsmodels Kalman likelihood as a custom
   log-density.

Required data columns, quarterly frequency:
    y, pi, i, s, xstar, fiscal, commodity, i_star, risk, pi_target

Conventions:
    y          log real GDP
    pi        inflation gap relative to target, not raw inflation
    i          domestic nominal policy rate
    s          log nominal exchange rate
    xstar      trade-weighted external output gap
    fiscal     primary deficit / fiscal impulse measure
    commodity  commodity-price gap relative to target
    i_star     external nominal policy rate
    risk       external risk premium
    pi_target  inflation target

All interest-rate and inflation variables should be in compatible units, e.g.
annualized percentage points.  The FX equation applies the /4 conversion in the
interest-rate differential, as in the source note.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import math
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from statsmodels.tsa.statespace.mlemodel import MLEModel


# -----------------------------------------------------------------------------
# Names, ordering, and dimensions
# -----------------------------------------------------------------------------

STATE_NAMES: List[str] = [
    "x",          # domestic output gap
    "pi",         # inflation gap relative to target
    "q",          # exchange-rate gap: observed log FX minus trend log FX
    "i",          # domestic nominal policy rate
    "rn",         # neutral real interest rate
    "yp",         # potential output
    "gp",         # potential-output growth
    "sbar",       # equilibrium / trend log exchange rate
    "xstar",      # external output gap
    "fiscal",     # primary deficit / fiscal impulse
    "commodity",  # commodity-price gap
    "i_star",     # external nominal interest rate
    "risk",       # external risk premium
    "pi_target",  # domestic inflation target
]

OBS_NAMES: List[str] = [
    "y",
    "pi",
    "i",
    "s",
    "xstar",
    "fiscal",
    "commodity",
    "i_star",
    "risk",
    "pi_target",
]

EXOG_STATE_NAMES: List[str] = [
    "xstar", "fiscal", "commodity", "i_star", "risk", "pi_target"
]

SHOCK_NAMES: List[str] = [
    "eps_x", "eps_pi", "eps_q", "eps_i", "eps_r", "eps_g", "eps_s",
    "eps_xstar", "eps_fiscal", "eps_commodity", "eps_i_star", "eps_risk",
    "eps_pi_target",
]

STATE_INDEX: Dict[str, int] = {name: k for k, name in enumerate(STATE_NAMES)}
OBS_INDEX: Dict[str, int] = {name: k for k, name in enumerate(OBS_NAMES)}
SHOCK_INDEX: Dict[str, int] = {name: k for k, name in enumerate(SHOCK_NAMES)}

N_STATE = len(STATE_NAMES)
N_OBS = len(OBS_NAMES)
N_SHOCK = len(SHOCK_NAMES)


# -----------------------------------------------------------------------------
# Parameter handling
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamSpec:
    """Prior/support metadata for one estimated parameter.

    Parameters are sampled/optimized on an unconstrained real line and mapped to
    the bounded interval `(lower, upper)` using a logistic transformation.  The
    baseline prior is uniform over the natural bounded interval.  If
    `normal_mean` and `normal_sd` are provided, a Gaussian prior is multiplied
    by the uniform support prior in the natural parameter space.
    """

    name: str
    lower: float
    upper: float
    normal_mean: Optional[float] = None
    normal_sd: Optional[float] = None

    def check_value(self, x: float) -> bool:
        return self.lower < x < self.upper


def _bounded_to_unconstrained(x: float, lower: float, upper: float) -> float:
    p = (x - lower) / (upper - lower)
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return float(logit(p))


def _unconstrained_to_bounded(z: float, lower: float, upper: float) -> Tuple[float, float]:
    """Return natural value and log-Jacobian for a bounded transform."""
    p = float(expit(z))
    x = lower + (upper - lower) * p
    log_jac = math.log(upper - lower) + math.log(max(p * (1.0 - p), 1e-300))
    return x, log_jac


def make_param_specs(data: Optional[pd.DataFrame] = None) -> List[ParamSpec]:
    """Construct default supports and weak priors.

    The important economic restrictions from the framework are imposed directly:
    beta4 > 0, alpha3 > 0, phi_pi > 1, and omega_z in [0, 1].
    """
    if data is not None and "s" in data:
        s_mean = float(np.nanmean(data["s"].to_numpy(dtype=float)))
        sbar_lo, sbar_hi = s_mean - 3.0, s_mean + 3.0
    else:
        sbar_lo, sbar_hi = -5.0, 5.0

    if data is not None and "y" in data:
        dy = data["y"].diff().dropna()
        gp0 = float(dy.mean()) if len(dy) else 0.0
    else:
        gp0 = 0.0

    return [
        # IS curve
        ParamSpec("beta1", -0.99, 0.99, 0.60, 0.35),
        ParamSpec("beta2", 0.00, 0.99, 0.20, 0.30),
        ParamSpec("beta3", -2.00, 2.00, 0.10, 0.50),
        ParamSpec("beta4", 1e-5, 3.00, 0.40, 0.35),  # rate gap param. Must be positive
        ParamSpec("beta5", -2.00, 2.00, 0.05, 0.50),
        ParamSpec("beta6", -2.00, 2.00, 0.05, 0.50),
        # Phillips curve
        ParamSpec("alpha1", -0.99, 0.99, 0.40, 0.35),
        ParamSpec("alpha2", 0.00, 0.99, 0.20, 0.30),
        ParamSpec("alpha3", 1e-5, 3.00, 0.15, 0.25), # outpt gap param. Must be positive
        ParamSpec("alpha4", -2.00, 2.00, 0.05, 0.50),
        ParamSpec("alpha5", -2.00, 2.00, 0.05, 0.50),
        ParamSpec("alpha6", -2.00, 2.00, 0.05, 0.50),
        # FX gap equation.
        ParamSpec("delta1", 0.00, 0.99, 0.40, 0.30),
        ParamSpec("delta2", -10.00, 0.00, -1.00, 2.00), # q is depreciation, so this must be negative
        # Monetary rule
        ParamSpec("rho_i", 0.00, 0.99, 0.75, 0.20),
        ParamSpec("phi_pi", 1.0001, 8.00, 1.60, 0.75),  # Taylor rule support
        ParamSpec("phi_x", 0.00, 3.00, 0.30, 0.75),
        # Hybrid expectations
        ParamSpec("omega_x", 0.00, 1.00, 0.50, 0.35),
        ParamSpec("omega_pi", 0.00, 1.00, 0.50, 0.35),
        ParamSpec("omega_q", 0.00, 1.00, 0.50, 0.35),
        # Latent equilibrium objects
        ParamSpec("rho_r", 0.00, 0.999, 0.95, 0.10),
        ParamSpec("rn_bar", -10.00, 10.00, 2.00, 3.00),
        ParamSpec("rho_g", 0.00, 0.999, 0.80, 0.20),
        ParamSpec("gp_bar", gp0 - 0.10, gp0 + 0.10, gp0, 0.03),
        ParamSpec("rho_s", 0.00, 0.999, 0.95, 0.10),
        ParamSpec("sbar_bar", sbar_lo, sbar_hi, None, None),
        # Structural shock standard deviations
        ParamSpec("sigma_x", 1e-5, 10.0, None, None),
        ParamSpec("sigma_pi", 1e-5, 10.0, None, None),
        ParamSpec("sigma_q", 1e-5, 10.0, None, None),
        ParamSpec("sigma_i", 1e-5, 10.0, None, None),
        ParamSpec("sigma_r", 1e-5, 10.0, None, None),
        ParamSpec("sigma_g", 1e-6, 1.0, None, None),
        ParamSpec("sigma_s", 1e-5, 5.0, None, None),
        # Measurement standard deviations for core observables
        ParamSpec("sigma_y_obs", 1e-6, 5.0, None, None),
        ParamSpec("sigma_pi_obs", 1e-6, 5.0, None, None),
        ParamSpec("sigma_i_obs", 1e-6, 5.0, None, None),
        ParamSpec("sigma_s_obs", 1e-6, 5.0, None, None),
        # Small noise for observed forcing variables.  This keeps their
        # measurement equations numerically well-conditioned while effectively
        # treating them as observed.
        ParamSpec("sigma_exog_obs", 1e-8, 0.10, None, None),
    ]


def default_natural_params(data: pd.DataFrame, specs: Sequence[ParamSpec]) -> Dict[str, float]:
    """A conservative starting point in natural parameter space."""
    y = data["y"].to_numpy(dtype=float) if "y" in data else np.zeros(2)
    s = data["s"].to_numpy(dtype=float) if "s" in data else np.zeros(2)
    gp0 = float(np.nanmean(np.diff(y))) if len(y) > 1 else 0.0
    sbar0 = float(np.nanmean(s)) if len(s) else 0.0

    start = {
        "beta1": 0.55, "beta2": 0.15, "beta3": 0.10, "beta4": 0.30,
        "beta5": 0.05, "beta6": 0.05,
        "alpha1": 0.40, "alpha2": 0.15, "alpha3": 0.15, "alpha4": 0.05,
        "alpha5": 0.05, "alpha6": 0.05,
        "delta1": 0.40, "delta2": -1.00,
        "rho_i": 0.75, "phi_pi": 1.60, "phi_x": 0.30,
        "omega_x": 0.50, "omega_pi": 0.50, "omega_q": 0.50,
        "rho_r": 0.95, "rn_bar": 2.00,
        "rho_g": 0.80, "gp_bar": gp0,
        "rho_s": 0.95, "sbar_bar": sbar0,
        "sigma_x": 0.50, "sigma_pi": 0.50, "sigma_q": 0.50, "sigma_i": 0.25,
        "sigma_r": 0.10, "sigma_g": 0.005, "sigma_s": 0.02,
        "sigma_y_obs": 0.05, "sigma_pi_obs": 0.10, "sigma_i_obs": 0.05,
        "sigma_s_obs": 0.02, "sigma_exog_obs": 1e-4,
    }

    # Clip to the support in case the sample-driven level starts near a boundary.
    ans = {}
    for sp in specs:
        x = start[sp.name]
        eps = 1e-10 * max(1.0, abs(sp.upper - sp.lower))
        ans[sp.name] = float(np.clip(x, sp.lower + eps, sp.upper - eps))
    return ans


def dict_to_vector(params: Mapping[str, float], specs: Sequence[ParamSpec]) -> np.ndarray:
    return np.array([params[sp.name] for sp in specs], dtype=float)


def vector_to_dict(theta: Sequence[float], specs: Sequence[ParamSpec]) -> Dict[str, float]:
    return {sp.name: float(theta[k]) for k, sp in enumerate(specs)}


def natural_to_unconstrained(params: Mapping[str, float], specs: Sequence[ParamSpec]) -> np.ndarray:
    return np.array([
        _bounded_to_unconstrained(float(params[sp.name]), sp.lower, sp.upper)
        for sp in specs
    ], dtype=float)


def unconstrained_to_natural(theta_u: Sequence[float], specs: Sequence[ParamSpec]) -> Tuple[Dict[str, float], float]:
    theta_u = np.asarray(theta_u, dtype=float)
    if theta_u.shape[0] != len(specs):
        raise ValueError(f"Expected {len(specs)} parameters, got {theta_u.shape[0]}.")
    params: Dict[str, float] = {}
    log_jac = 0.0
    for z, sp in zip(theta_u, specs):
        x, lj = _unconstrained_to_bounded(float(z), sp.lower, sp.upper)
        params[sp.name] = x
        log_jac += lj
    return params, float(log_jac)


def log_prior_natural(params: Mapping[str, float], specs: Sequence[ParamSpec]) -> float:
    """Log prior in natural parameter space.

    The uniform support contributes only constants, omitted here.  Gaussian
    prior terms are included when specified.
    """
    lp = 0.0
    for sp in specs:
        x = float(params[sp.name])
        if not sp.check_value(x):
            return -np.inf
        if sp.normal_mean is not None and sp.normal_sd is not None:
            z = (x - sp.normal_mean) / sp.normal_sd
            lp += -0.5 * z * z - math.log(sp.normal_sd)
    return float(lp)


# -----------------------------------------------------------------------------
# Exogenous AR(1) laws
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class ExogenousAR1:
    """Law of motion for observed forcing variables appended as states."""

    rhos: Dict[str, float]
    means: Dict[str, float]
    sigmas: Dict[str, float]


def estimate_exogenous_ar1(data: pd.DataFrame, columns: Iterable[str] = EXOG_STATE_NAMES) -> ExogenousAR1:
    """Estimate simple AR(1) laws for observed exogenous drivers.

    Each process is represented as
        z_t = (1 - rho_z) * mean_z + rho_z * z_{t-1} + eps_t.

    These AR(1)s are not the economic focus of the model.  They are appended to
    make model-consistent expectations well-defined.
    
    For forecasting purposes exogenous drivers may behave according to these
    ARs or according to forced scenarios. Expectations, however, implicitly
    conform to the AR paths
    """
    rhos: Dict[str, float] = {}
    means: Dict[str, float] = {}
    sigmas: Dict[str, float] = {}

    for col in columns:
        z = data[col].astype(float).to_numpy()
        z = z[np.isfinite(z)]
        if len(z) < 3 or np.nanstd(z) < 1e-12:
            means[col] = float(np.nanmean(z)) if len(z) else 0.0
            rhos[col] = 0.90
            sigmas[col] = 1e-4
            continue

        mean = float(np.nanmean(z))
        z0 = z[:-1] - mean
        z1 = z[1:] - mean
        denom = float(np.dot(z0, z0))
        rho = float(np.dot(z0, z1) / denom) if denom > 0 else 0.0
        rho = float(np.clip(rho, -0.95, 0.995))
        resid = z[1:] - ((1.0 - rho) * mean + rho * z[:-1])
        sigma = float(np.nanstd(resid, ddof=1)) if len(resid) > 1 else 1e-4
        means[col] = mean
        rhos[col] = rho
        sigmas[col] = max(sigma, 1e-6)

    return ExogenousAR1(rhos=rhos, means=means, sigmas=sigmas)


# -----------------------------------------------------------------------------
# Linear QPM solver
# -----------------------------------------------------------------------------

@dataclass
class StateSpaceMatrices:
    transition: np.ndarray
    state_intercept: np.ndarray
    selection: np.ndarray
    state_cov: np.ndarray
    design: np.ndarray
    obs_cov: np.ndarray
    solved_iterations: int
    solved_error: float


def measurement_design() -> np.ndarray:
    """Observation matrix y_t = Z a_t + measurement error."""
    Z = np.zeros((N_OBS, N_STATE))

    # Observed log GDP: y_t = y^p_t + x_t.
    Z[OBS_INDEX["y"], STATE_INDEX["x"]] = 1.0
    Z[OBS_INDEX["y"], STATE_INDEX["yp"]] = 1.0

    # Observed inflation gap, policy rate, and log exchange rate.
    Z[OBS_INDEX["pi"], STATE_INDEX["pi"]] = 1.0
    Z[OBS_INDEX["i"], STATE_INDEX["i"]] = 1.0
    Z[OBS_INDEX["s"], STATE_INDEX["q"]] = 1.0
    Z[OBS_INDEX["s"], STATE_INDEX["sbar"]] = 1.0

    # Observed forcing variables.
    for name in EXOG_STATE_NAMES:
        Z[OBS_INDEX[name], STATE_INDEX[name]] = 1.0

    return Z


def structural_shock_loading() -> np.ndarray:
    """Map equation-level shocks into structural equations before solving A^{-1}."""
    S = np.zeros((N_STATE, N_SHOCK))
    S[STATE_INDEX["x"], SHOCK_INDEX["eps_x"]] = 1.0
    S[STATE_INDEX["pi"], SHOCK_INDEX["eps_pi"]] = 1.0
    S[STATE_INDEX["q"], SHOCK_INDEX["eps_q"]] = 1.0
    S[STATE_INDEX["i"], SHOCK_INDEX["eps_i"]] = 1.0
    S[STATE_INDEX["rn"], SHOCK_INDEX["eps_r"]] = 1.0
    S[STATE_INDEX["gp"], SHOCK_INDEX["eps_g"]] = 1.0
    S[STATE_INDEX["sbar"], SHOCK_INDEX["eps_s"]] = 1.0
    for name in EXOG_STATE_NAMES:
        S[STATE_INDEX[name], SHOCK_INDEX[f"eps_{name}"]] = 1.0
    return S


def _add_row_vector(A_row: np.ndarray, vector: np.ndarray, coefficient: float) -> None:
    """In-place helper: A_row += coefficient * vector."""
    A_row[:] = A_row + coefficient * vector


def solve_qpm_transition(
    params: Mapping[str, float],
    exog_ar1: ExogenousAR1,
    max_iter: int = 500,
    tol: float = 1e-10,
    damping: float = 0.6,
    raise_on_failure: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Solve the fixed point for the QPM transition law.

    The structural equations have expectations of next-period x, pi, q, and i.
    Under a linear transition law

        a_t = C + P a_{t-1} + R eps_t,

    model-consistent expectations are

        E_t^M a_{t+1} = C + P a_t.

    Hybrid expectations combine this object with lagged adaptive terms.  Since
    P and C are themselves implied by the structural equations, we iterate until
    the transition law used inside expectations equals the transition law implied
    by the equations.
    """
    p = params
    S = structural_shock_loading()

    # Initial guess: persistent, diagonal reduced-form law.  This does not have
    # to be economically exact; it is only used to start the expectations fixed
    # point.
    P_old = np.eye(N_STATE) * 0.50
    C_old = np.zeros(N_STATE)
    P_old[STATE_INDEX["yp"], STATE_INDEX["yp"]] = 1.0
    P_old[STATE_INDEX["yp"], STATE_INDEX["gp"]] = 1.0
    P_old[STATE_INDEX["gp"], STATE_INDEX["gp"]] = p["rho_g"]
    P_old[STATE_INDEX["rn"], STATE_INDEX["rn"]] = p["rho_r"]
    P_old[STATE_INDEX["sbar"], STATE_INDEX["sbar"]] = p["rho_s"]
    for name in EXOG_STATE_NAMES:
        P_old[STATE_INDEX[name], :] = 0.0
        P_old[STATE_INDEX[name], STATE_INDEX[name]] = exog_ar1.rhos[name]
        C_old[STATE_INDEX[name]] = (1.0 - exog_ar1.rhos[name]) * exog_ar1.means[name]
    C_old[STATE_INDEX["rn"]] = (1.0 - p["rho_r"]) * p["rn_bar"]
    C_old[STATE_INDEX["gp"]] = (1.0 - p["rho_g"]) * p["gp_bar"]
    C_old[STATE_INDEX["sbar"]] = (1.0 - p["rho_s"]) * p["sbar_bar"]

    for it in range(max_iter):
        A = np.eye(N_STATE)
        B = np.zeros((N_STATE, N_STATE))
        c = np.zeros(N_STATE)

        # Expectations rows under current transition guess.
        Px = P_old[STATE_INDEX["x"], :]
        Ppi = P_old[STATE_INDEX["pi"], :]
        Pq = P_old[STATE_INDEX["q"], :]
        Pi = P_old[STATE_INDEX["i"], :]
        Cx = C_old[STATE_INDEX["x"]]
        Cpi = C_old[STATE_INDEX["pi"]]
        Cq = C_old[STATE_INDEX["q"]]
        Ci = C_old[STATE_INDEX["i"]]

        # ------------------------------------------------------------------
        # IS curve:
        # x_t = beta1*x_{t-1} + beta2*E^H x_{t+1} + beta3*xstar_t
        #       - beta4*((E i_{t+1} - E^H pi_{t+1}) - rn_t)
        #       + beta5*fiscal_t + beta6*q_t + eps_x.
        # ------------------------------------------------------------------
        r = STATE_INDEX["x"]
        _add_row_vector(A[r], Px, -p["beta2"] * p["omega_x"])
        _add_row_vector(A[r], Pi, p["beta4"])
        _add_row_vector(A[r], Ppi, -p["beta4"] * p["omega_pi"])
        A[r, STATE_INDEX["rn"]] -= p["beta4"]
        A[r, STATE_INDEX["xstar"]] -= p["beta3"]
        A[r, STATE_INDEX["fiscal"]] -= p["beta5"]
        A[r, STATE_INDEX["q"]] -= p["beta6"]
        B[r, STATE_INDEX["x"]] = p["beta1"] + p["beta2"] * (1.0 - p["omega_x"])
        B[r, STATE_INDEX["pi"]] = p["beta4"] * (1.0 - p["omega_pi"])
        c[r] = p["beta2"] * p["omega_x"] * Cx - p["beta4"] * Ci + p["beta4"] * p["omega_pi"] * Cpi

        # ------------------------------------------------------------------
        # Phillips curve:
        # pi_t = alpha1*pi_{t-1} + alpha2*E^H pi_{t+1} + alpha3*x_t
        #        + alpha4*xstar_t + alpha5*commodity_t + alpha6*q_t + eps_pi.
        # ------------------------------------------------------------------
        r = STATE_INDEX["pi"]
        _add_row_vector(A[r], Ppi, -p["alpha2"] * p["omega_pi"])
        A[r, STATE_INDEX["x"]] -= p["alpha3"]
        A[r, STATE_INDEX["xstar"]] -= p["alpha4"]
        A[r, STATE_INDEX["commodity"]] -= p["alpha5"]
        A[r, STATE_INDEX["q"]] -= p["alpha6"]
        B[r, STATE_INDEX["pi"]] = p["alpha1"] + p["alpha2"] * (1.0 - p["omega_pi"])
        c[r] = p["alpha2"] * p["omega_pi"] * Cpi

        # ------------------------------------------------------------------
        # Exchange-rate gap equation:
        # q_t = delta1*E^H q_{t+1} + delta2/4*(i_t - i_star_t - risk_t)
        #       + eps_q.
        # ------------------------------------------------------------------
        r = STATE_INDEX["q"]
        _add_row_vector(A[r], Pq, -p["delta1"] * p["omega_q"])
        A[r, STATE_INDEX["i"]] -= p["delta2"] / 4.0
        A[r, STATE_INDEX["i_star"]] += p["delta2"] / 4.0
        A[r, STATE_INDEX["risk"]] += p["delta2"] / 4.0
        B[r, STATE_INDEX["q"]] = p["delta1"] * (1.0 - p["omega_q"])
        c[r] = p["delta1"] * p["omega_q"] * Cq

        # ------------------------------------------------------------------
        # Taylor rule:
        # i_t = rho_i*i_{t-1} + (1-rho_i)*(rn_t + pi_target_t
        #       + phi_pi*pi_t + phi_x*x_t) + eps_i.
        # ------------------------------------------------------------------
        r = STATE_INDEX["i"]
        A[r, STATE_INDEX["x"]] -= (1.0 - p["rho_i"]) * p["phi_x"]
        A[r, STATE_INDEX["pi"]] -= (1.0 - p["rho_i"]) * p["phi_pi"]
        A[r, STATE_INDEX["rn"]] -= (1.0 - p["rho_i"])
        A[r, STATE_INDEX["pi_target"]] -= (1.0 - p["rho_i"])
        B[r, STATE_INDEX["i"]] = p["rho_i"]

        # Neutral real rate: rn_t = (1-rho_r)*rn_bar + rho_r*rn_{t-1} + eps_r.
        r = STATE_INDEX["rn"]
        B[r, STATE_INDEX["rn"]] = p["rho_r"]
        c[r] = (1.0 - p["rho_r"]) * p["rn_bar"]

        # Potential output: yp_t = yp_{t-1} + gp_t.
        # Written as yp_t - gp_t = yp_{t-1}.
        r = STATE_INDEX["yp"]
        A[r, STATE_INDEX["gp"]] -= 1.0
        B[r, STATE_INDEX["yp"]] = 1.0

        # Potential growth: gp_t = (1-rho_g)*gp_bar + rho_g*gp_{t-1} + eps_g.
        r = STATE_INDEX["gp"]
        B[r, STATE_INDEX["gp"]] = p["rho_g"]
        c[r] = (1.0 - p["rho_g"]) * p["gp_bar"]

        # Equilibrium log exchange rate: sbar_t = (1-rho_s)*sbar_bar + rho_s*sbar_{t-1} + eps_s.
        r = STATE_INDEX["sbar"]
        B[r, STATE_INDEX["sbar"]] = p["rho_s"]
        c[r] = (1.0 - p["rho_s"]) * p["sbar_bar"]

        # Observed exogenous forcing variables.
        for name in EXOG_STATE_NAMES:
            r = STATE_INDEX[name]
            rho = exog_ar1.rhos[name]
            mu = exog_ar1.means[name]
            B[r, STATE_INDEX[name]] = rho
            c[r] = (1.0 - rho) * mu

        try:
            P_new = np.linalg.solve(A, B)
            C_new = np.linalg.solve(A, c)
            R_new = np.linalg.solve(A, S)
        except np.linalg.LinAlgError:
            if raise_on_failure:
                raise
            nanP = np.full_like(P_old, np.nan)
            nanC = np.full_like(C_old, np.nan)
            nanR = np.full((N_STATE, N_SHOCK), np.nan)
            return nanP, nanC, nanR, it + 1, np.inf

        # Damping makes the fixed-point iteration much more robust when forward
        # looking terms are strong. Avoid Lucasian dynamics
        err = max(
            float(np.max(np.abs(P_new - P_old))),
            float(np.max(np.abs(C_new - C_old))),
        )
        P_next = damping * P_new + (1.0 - damping) * P_old
        C_next = damping * C_new + (1.0 - damping) * C_old

        P_old, C_old = P_next, C_next
        if err < tol:
            return P_new, C_new, R_new, it + 1, err

    if raise_on_failure:
        raise RuntimeError(f"QPM transition fixed point did not converge; last error={err:.3g}")
    return P_new, C_new, R_new, max_iter, err


def build_state_space_matrices(
    params: Mapping[str, float],
    exog_ar1: ExogenousAR1,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> StateSpaceMatrices:
    """Build all matrices required by statsmodels' Kalman filter."""
    transition, intercept, selection, n_iter, err = solve_qpm_transition(
        params=params,
        exog_ar1=exog_ar1,
        max_iter=max_iter,
        tol=tol,
    )

    if not np.all(np.isfinite(transition)) or not np.all(np.isfinite(selection)):
        raise ValueError("State transition solver produced non-finite matrices.")

    shock_sigmas = np.zeros(N_SHOCK)
    shock_sigmas[SHOCK_INDEX["eps_x"]] = params["sigma_x"]
    shock_sigmas[SHOCK_INDEX["eps_pi"]] = params["sigma_pi"]
    shock_sigmas[SHOCK_INDEX["eps_q"]] = params["sigma_q"]
    shock_sigmas[SHOCK_INDEX["eps_i"]] = params["sigma_i"]
    shock_sigmas[SHOCK_INDEX["eps_r"]] = params["sigma_r"]
    shock_sigmas[SHOCK_INDEX["eps_g"]] = params["sigma_g"]
    shock_sigmas[SHOCK_INDEX["eps_s"]] = params["sigma_s"]
    for name in EXOG_STATE_NAMES:
        shock_sigmas[SHOCK_INDEX[f"eps_{name}"]] = exog_ar1.sigmas[name]
    state_cov = np.diag(shock_sigmas ** 2)

    obs_sigmas = np.zeros(N_OBS)
    obs_sigmas[OBS_INDEX["y"]] = params["sigma_y_obs"]
    obs_sigmas[OBS_INDEX["pi"]] = params["sigma_pi_obs"]
    obs_sigmas[OBS_INDEX["i"]] = params["sigma_i_obs"]
    obs_sigmas[OBS_INDEX["s"]] = params["sigma_s_obs"]
    for name in EXOG_STATE_NAMES:
        obs_sigmas[OBS_INDEX[name]] = params["sigma_exog_obs"]
    obs_cov = np.diag(obs_sigmas ** 2)

    return StateSpaceMatrices(
        transition=transition,
        state_intercept=intercept,
        selection=selection,
        state_cov=state_cov,
        design=measurement_design(),
        obs_cov=obs_cov,
        solved_iterations=n_iter,
        solved_error=err,
    )


# -----------------------------------------------------------------------------
# statsmodels state-space class
# -----------------------------------------------------------------------------

class GlobalQPMStatsmodels(MLEModel):
    """statsmodels state-space representation of the QPM.

    This class is intentionally thin: all economic content is in
    `build_state_space_matrices`.  The class simply plugs those matrices into
    statsmodels' Kalman filter/smoother.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        exog_ar1: Optional[ExogenousAR1] = None,
        initialization: str = "approximate_diffuse",
    ) -> None:
        missing = [c for c in OBS_NAMES if c not in data.columns]
        if missing:
            raise ValueError(f"Missing required data columns: {missing}")

        self.data_frame = data[OBS_NAMES].astype(float).copy()
        self.exog_ar1 = exog_ar1 or estimate_exogenous_ar1(self.data_frame)
        self.last_matrices: Optional[StateSpaceMatrices] = None

        super().__init__(
            endog=self.data_frame.to_numpy(dtype=float),
            k_states=N_STATE,
            k_posdef=N_SHOCK,
            initialization=initialization,
        )

        self.ssm["design"] = measurement_design()
        self.ssm["obs_intercept"] = np.zeros(N_OBS)
        self.ssm["state_intercept"] = np.zeros(N_STATE)
        self.ssm["transition"] = np.eye(N_STATE)
        self.ssm["selection"] = np.zeros((N_STATE, N_SHOCK))
        self.ssm["state_cov"] = np.eye(N_SHOCK)
        self.ssm["obs_cov"] = np.eye(N_OBS)

    @property
    def state_names(self) -> List[str]:
        return STATE_NAMES.copy()

    @property
    def obs_names(self) -> List[str]:
        return OBS_NAMES.copy()

    def update_from_natural(self, params: Mapping[str, float]) -> StateSpaceMatrices:
        """Build matrices from natural parameters and put them into statsmodels."""
        matrices = build_state_space_matrices(params=params, exog_ar1=self.exog_ar1)
        self.ssm["design"] = matrices.design
        self.ssm["obs_cov"] = matrices.obs_cov
        self.ssm["transition"] = matrices.transition
        self.ssm["state_intercept"] = matrices.state_intercept
        self.ssm["selection"] = matrices.selection
        self.ssm["state_cov"] = matrices.state_cov
        self.last_matrices = matrices
        return matrices

    def loglike_natural(self, params: Mapping[str, float]) -> float:
        """Kalman log likelihood evaluated by statsmodels."""
        try:
            self.update_from_natural(params)
            ll = float(self.ssm.loglike())
        except Exception:
            return -np.inf
        return ll if np.isfinite(ll) else -np.inf

    def filter_natural(self, params: Mapping[str, float]):
        self.update_from_natural(params)
        return self.ssm.filter()

    def smooth_natural(self, params: Mapping[str, float]):
        self.update_from_natural(params)
        return self.ssm.smooth()

    def smoothed_state_frame(self, params: Mapping[str, float]) -> pd.DataFrame:
        """Return a DataFrame with smoothed latent and observed-state estimates."""
        res = self.smooth_natural(params)
        arr = np.asarray(res.smoothed_state).T
        out = pd.DataFrame(arr, index=self.data_frame.index, columns=STATE_NAMES)
        out["output_gap"] = out["x"]
        out["neutral_real_rate"] = out["rn"]
        out["potential_output"] = out["yp"]
        out["potential_growth"] = out["gp"]
        out["fx_gap"] = out["q"]
        out["equilibrium_fx"] = out["sbar"]
        return out


# -----------------------------------------------------------------------------
# Bayesian wrapper
# -----------------------------------------------------------------------------

class BayesianGlobalQPM:
    """Bayesian estimation wrapper around the statsmodels QPM.

    The posterior is evaluated on an unconstrained vector.  The transform to
    natural parameters and its log-Jacobian are accounted for, so the posterior
    corresponds to priors stated in natural parameter space.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        specs: Optional[Sequence[ParamSpec]] = None,
        exog_ar1: Optional[ExogenousAR1] = None,
    ) -> None:
        self.data = data[OBS_NAMES].astype(float).copy()
        self.specs: List[ParamSpec] = list(specs) if specs is not None else make_param_specs(self.data)
        self.model = GlobalQPMStatsmodels(self.data, exog_ar1=exog_ar1)

    @property
    def param_names(self) -> List[str]:
        return [sp.name for sp in self.specs]

    def default_start_natural(self) -> Dict[str, float]:
        return default_natural_params(self.data, self.specs)

    def default_start_unconstrained(self) -> np.ndarray:
        return natural_to_unconstrained(self.default_start_natural(), self.specs)

    def to_natural(self, theta_u: Sequence[float]) -> Tuple[Dict[str, float], float]:
        return unconstrained_to_natural(theta_u, self.specs)

    def to_unconstrained(self, params: Mapping[str, float]) -> np.ndarray:
        return natural_to_unconstrained(params, self.specs)

    def loglike_unconstrained(self, theta_u: Sequence[float]) -> float:
        params, _ = self.to_natural(theta_u)
        return self.model.loglike_natural(params)

    def logposterior_unconstrained(self, theta_u: Sequence[float], return_parts: bool = False):
        params, log_jac = self.to_natural(theta_u)
        lp = log_prior_natural(params, self.specs)
        if not np.isfinite(lp):
            val = -np.inf
            parts = {"loglike": -np.inf, "logprior": lp, "logjac": log_jac}
            return (val, parts) if return_parts else val

        ll = self.model.loglike_natural(params)
        val = ll + lp + log_jac
        if not np.isfinite(val):
            val = -np.inf
        parts = {"loglike": ll, "logprior": lp, "logjac": log_jac}
        return (val, parts) if return_parts else val

    def fit_map(
        self,
        start: Optional[Sequence[float]] = None,
        method: str = "Nelder-Mead",
        maxiter: int = 2000,
        options: Optional[dict] = None,
    ):
        """Find a posterior mode using scipy.optimize.minimize.

        The default derivative-free Nelder-Mead optimizer is slower than BFGS but
        usually more robust here because the log likelihood contains a fixed
        point solve and a Kalman filter.
        """
        x0 = np.asarray(start if start is not None else self.default_start_unconstrained(), dtype=float)

        def objective(theta_u: np.ndarray) -> float:
            val = self.logposterior_unconstrained(theta_u)
            if not np.isfinite(val):
                return 1e100
            return -float(val)

        opt = {"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-4}
        if options:
            opt.update(options)
        return minimize(objective, x0, method=method, options=opt)

    def natural_params_from_unconstrained(self, theta_u: Sequence[float]) -> Dict[str, float]:
        return self.to_natural(theta_u)[0]

    def smooth(self, theta_u_or_params: Sequence[float] | Mapping[str, float]) -> pd.DataFrame:
        """Smooth latent states from either unconstrained or natural parameters."""
        if isinstance(theta_u_or_params, Mapping):
            params = theta_u_or_params
        else:
            params, _ = self.to_natural(theta_u_or_params)
        return self.model.smoothed_state_frame(params)

    def summarize_params(self, theta_u: Sequence[float]) -> pd.Series:
        params, _ = self.to_natural(theta_u)
        return pd.Series(params, name="estimate")

    def sample_pymc(
        self,
        start: Optional[Sequence[float]] = None,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 2,
        cores: int = 1,
        random_seed: int = 42,
        progressbar: bool = True,
    ):
        """Sample the posterior using PyMC with a custom Kalman log-density.

        This is intentionally generic.  The PyMC model places a flat prior on the
        unconstrained vector and adds the full transformed posterior as a
        Potential.  Because the log-density calls Python/statsmodels, gradient
        based samplers such as NUTS are not available; we use PyMC's Metropolis
        step.  This is slower than a dedicated compiled state-space likelihood,
        but it is simple and reliable for moderate model sizes.
        """
        try:
            import pymc as pm
            import pytensor.tensor as pt
            from pytensor.compile.ops import as_op
        except Exception as exc:  # pragma: no cover - depends on environment
            raise ImportError("sample_pymc requires pymc and pytensor to be installed.") from exc

        x0 = np.asarray(start if start is not None else self.default_start_unconstrained(), dtype=float)
        npar = len(self.specs)

        @as_op(itypes=[pt.dvector], otypes=[pt.dscalar])
        def _logp_op(theta_vec):
            val = self.logposterior_unconstrained(np.asarray(theta_vec, dtype=float))
            if not np.isfinite(val):
                val = -1e300
            return np.array(val, dtype=float)

        with pm.Model() as model:
            theta = pm.Flat("theta", shape=npar)
            pm.Potential("qpm_logposterior", _logp_op(theta))
            step = pm.Metropolis()
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=cores,
                step=step,
                initvals={"theta": x0},
                random_seed=random_seed,
                progressbar=progressbar,
            )
        return idata

    def posterior_draws_to_natural_frame(self, idata, max_draws: Optional[int] = None) -> pd.DataFrame:
        """Convert PyMC posterior draws of unconstrained theta into natural parameters."""
        theta = np.asarray(idata.posterior["theta"])
        flat = theta.reshape((-1, theta.shape[-1]))
        if max_draws is not None:
            flat = flat[:max_draws]
        rows = []
        for draw in flat:
            rows.append(self.to_natural(draw)[0])
        return pd.DataFrame(rows, columns=self.param_names)


# -----------------------------------------------------------------------------
# Synthetic data generator for smoke tests and teaching
# -----------------------------------------------------------------------------


def make_synthetic_data(T: int = 120, random_seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Generate a small artificial dataset from the package-based QPM.

    This is not meant to be a calibration of any economy.  It is simply a quick
    way to check that the code path works before real data are introduced.
    """
    rng = np.random.default_rng(random_seed)
    idx = pd.period_range("2000Q1", periods=T, freq="Q")

    # Create exogenous drivers first.
    exog_means = {
        "xstar": 0.0, "fiscal": 0.0, "commodity": 0.0,
        "i_star": 2.0, "risk": 1.0, "pi_target": 3.0,
    }
    exog_rhos = {
        "xstar": 0.70, "fiscal": 0.50, "commodity": 0.40,
        "i_star": 0.85, "risk": 0.80, "pi_target": 0.95,
    }
    exog_sigmas = {
        "xstar": 0.50, "fiscal": 0.30, "commodity": 0.70,
        "i_star": 0.20, "risk": 0.20, "pi_target": 0.03,
    }
    exog = {name: np.empty(T) for name in EXOG_STATE_NAMES}
    for name in EXOG_STATE_NAMES:
        exog[name][0] = exog_means[name]
        for t in range(1, T):
            exog[name][t] = ((1.0 - exog_rhos[name]) * exog_means[name]
                             + exog_rhos[name] * exog[name][t - 1]
                             + rng.normal(scale=exog_sigmas[name]))

    # A provisional observed dataframe supplies level means for parameter specs.
    df0 = pd.DataFrame({name: exog[name] for name in EXOG_STATE_NAMES}, index=idx)
    df0["y"] = 10.0 + 0.006 * np.arange(T)
    df0["pi"] = 0.0
    df0["i"] = 5.0
    df0["s"] = 4.0
    df0 = df0[OBS_NAMES]

    specs = make_param_specs(df0)
    params = default_natural_params(df0, specs)
    params.update({
        "beta1": 0.55, "beta2": 0.20, "beta3": 0.10, "beta4": 0.25,
        "beta5": 0.05, "beta6": -0.03,
        "alpha1": 0.45, "alpha2": 0.20, "alpha3": 0.12, "alpha4": 0.04,
        "alpha5": 0.05, "alpha6": 0.04,
        "delta1": 0.35, "delta2": -0.80,
        "rho_i": 0.80, "phi_pi": 1.70, "phi_x": 0.30,
        "omega_x": 0.50, "omega_pi": 0.60, "omega_q": 0.40,
        "rho_r": 0.97, "rn_bar": 2.0,
        "rho_g": 0.80, "gp_bar": 0.006,
        "rho_s": 0.98, "sbar_bar": 4.0,
        "sigma_x": 0.25, "sigma_pi": 0.20, "sigma_q": 0.20, "sigma_i": 0.10,
        "sigma_r": 0.03, "sigma_g": 0.002, "sigma_s": 0.01,
        "sigma_y_obs": 0.01, "sigma_pi_obs": 0.03, "sigma_i_obs": 0.03,
        "sigma_s_obs": 0.01, "sigma_exog_obs": 1e-5,
    })

    exog_ar1 = ExogenousAR1(rhos=exog_rhos, means=exog_means, sigmas=exog_sigmas)
    mats = build_state_space_matrices(params, exog_ar1)

    states = np.zeros((T, N_STATE))
    obs = np.zeros((T, N_OBS))
    states[0, STATE_INDEX["yp"]] = 10.0
    states[0, STATE_INDEX["gp"]] = params["gp_bar"]
    states[0, STATE_INDEX["rn"]] = params["rn_bar"]
    states[0, STATE_INDEX["sbar"]] = params["sbar_bar"]
    for name in EXOG_STATE_NAMES:
        states[0, STATE_INDEX[name]] = exog[name][0]

    shock_std = np.sqrt(np.diag(mats.state_cov))
    obs_std = np.sqrt(np.diag(mats.obs_cov))
    for t in range(1, T):
        eps = rng.normal(scale=shock_std)
        states[t] = mats.state_intercept + mats.transition @ states[t - 1] + mats.selection @ eps
        # Replace exogenous states by the already generated exogenous path.  This
        # makes the synthetic sample easier to inspect.
        for name in EXOG_STATE_NAMES:
            states[t, STATE_INDEX[name]] = exog[name][t]

    for t in range(T):
        obs[t] = mats.design @ states[t] + rng.normal(scale=obs_std)
        for name in EXOG_STATE_NAMES:
            obs[t, OBS_INDEX[name]] = exog[name][t] + rng.normal(scale=params["sigma_exog_obs"])

    data = pd.DataFrame(obs, index=idx, columns=OBS_NAMES)
    return data, params


if __name__ == "__main__":
    # A tiny smoke test.  Keep this light: serious estimation is done from a
    # notebook or script where you can inspect diagnostics.
    data, true_params = make_synthetic_data(T=80, random_seed=123)
    estimator = BayesianGlobalQPM(data)
    theta0 = estimator.default_start_unconstrained()
    lp, parts = estimator.logposterior_unconstrained(theta0, return_parts=True)
    print("Initial log posterior:", lp)
    print("Parts:", parts)
    smoothed = estimator.smooth(theta0)
    print(smoothed[["output_gap", "neutral_real_rate", "potential_output", "fx_gap"]].tail())

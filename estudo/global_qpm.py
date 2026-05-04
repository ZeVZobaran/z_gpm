"""
global_qpm.py

A transparent baseline implementation of the semi-structural QPM described in
`Global_QPM.pdf`.

The code deliberately avoids a black-box state-space package.  The model is
implemented in four explicit layers:

1. A linear model-consistent-expectations solver.  Given a parameter vector, it
   solves for the reduced-form transition law implied by the structural
   equations and the hybrid expectations block.

2. A Kalman filter / Rauch--Tung--Striebel smoother.  The latent states include
   the output gap, inflation gap, exchange-rate gap, policy rate, neutral real
   rate, potential output, potential-growth, the equilibrium exchange rate, and
   observable exogenous driving processes.

3. A log posterior: Kalman log likelihood + transparent priors and parameter
   transformations enforcing sign/support restrictions.

4. Simple MAP and random-walk Metropolis-Hastings routines.  These are not
   optimized for speed; they are meant to be easy to inspect and modify.

Economic state vector
---------------------
The baseline state vector is

    a_t = [x_t, pi_t, q_t, i_t, r_n_t, y_p_t, g_p_t, sbar_t,
           xstar_t, fiscal_t, commodity_t, i_star_t, risk_t, pi_target_t]'

where:
    x_t         domestic output gap
    pi_t        inflation gap, relative to target
    q_t         exchange-rate gap = observed log exchange rate - equilibrium log exchange rate
    i_t         domestic nominal policy rate
    r_n_t       neutral real interest rate
    y_p_t       potential output
    g_p_t       potential-output growth
    sbar_t      equilibrium/trend log exchange rate

The last six states are observed exogenous forcing variables appended to the
state vector so that model-consistent expectations can be formed using an
explicit law of motion.  Their default law of motion is an AR(1) estimated
outside the Bayesian loop from the data.  You can replace it by editing
`estimate_exogenous_ar1` or by passing your own `exog_rhos`, `exog_means`, and
`exog_sigmas` to `GlobalQPM`.

Data convention
---------------
The model expects a pandas DataFrame with quarterly observations and columns:

    y, pi, i, s, xstar, fiscal, commodity, i_star, risk, pi_target

Important unit convention:
    - `y` is log real GDP.
    - `s` is the log nominal exchange rate.
    - `pi` is the inflation gap relative to target, not raw inflation.
    - Interest rates and inflation gaps should be in the same units, typically
      annualized percentage points.  The FX equation applies the /4 quarterly
      scaling to the interest-rate differential, as in the source framework.

If you prefer raw inflation, preprocess it first as `pi_gap = inflation - target`.

Main entry points
-----------------
    model = GlobalQPM(data)
    theta0 = model.default_initial_unconstrained()
    map_result = model.fit_map(theta0)
    draws = model.sample_mh(map_result.x, n_draws=5000, burn=1000)
    smoothed = model.smooth(map_result.x)

The module also includes `make_synthetic_data()` for smoke-testing and teaching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import math
import warnings

import numpy as np
import pandas as pd
from numpy.linalg import LinAlgError


# -----------------------------------------------------------------------------
# 1. Names and indices
# -----------------------------------------------------------------------------

STATE_NAMES: List[str] = [
    "x",           # 0 domestic output gap
    "pi",          # 1 inflation gap
    "q",           # 2 exchange-rate gap
    "i",           # 3 domestic nominal policy rate
    "rn",          # 4 neutral real interest rate
    "yp",          # 5 potential output
    "gp",          # 6 potential-output growth
    "sbar",        # 7 equilibrium log exchange rate
    "xstar",       # 8 trade-weighted external output gap
    "fiscal",      # 9 primary deficit / fiscal impulse
    "commodity",   # 10 commodity-price gap
    "i_star",      # 11 external nominal policy rate
    "risk",        # 12 external risk premium
    "pi_target",   # 13 inflation target
]

OBS_NAMES: List[str] = [
    "y",           # observed log GDP = yp + x + measurement error
    "pi",          # observed inflation gap = pi + measurement error
    "i",           # observed policy rate = i + measurement error
    "s",           # observed log FX = sbar + q + measurement error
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

STATE_INDEX: Dict[str, int] = {name: k for k, name in enumerate(STATE_NAMES)}
OBS_INDEX: Dict[str, int] = {name: k for k, name in enumerate(OBS_NAMES)}
EXOG_STATE_INDEX: Dict[str, int] = {name: STATE_INDEX[name] for name in EXOG_STATE_NAMES}

N_STATE = len(STATE_NAMES)
N_OBS = len(OBS_NAMES)

# Structural/process shocks are ordered as follows.  The first seven are the
# economically meaningful shocks.  The last six are mechanical shocks in the
# appended exogenous AR(1) forcing processes.
SHOCK_NAMES: List[str] = [
    "eps_x", "eps_pi", "eps_q", "eps_i", "eps_r", "eps_g", "eps_s",
    "eps_xstar", "eps_fiscal", "eps_commodity", "eps_i_star", "eps_risk",
    "eps_pi_target",
]
N_SHOCK = len(SHOCK_NAMES)


# -----------------------------------------------------------------------------
# 2. Parameter transformations and priors
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamSpec:
    """Support and optional Gaussian prior information for one parameter.

    The sampler works on an unconstrained vector.  Each parameter is mapped into
    its economically admissible interval using a logistic transform.  Uniform
    priors over the bounded interval are the default.  If `normal_mean` and
    `normal_sd` are supplied, an additional Gaussian prior is imposed in the
    natural parameter space.
    """

    name: str
    lower: float
    upper: float
    normal_mean: Optional[float] = None
    normal_sd: Optional[float] = None

    def contains(self, value: float) -> bool:
        return self.lower < value < self.upper


def logistic(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic transform."""
    return 1.0 / (1.0 + np.exp(-np.asarray(x)))


def logit(p: np.ndarray | float) -> np.ndarray | float:
    p = np.asarray(p)
    return np.log(p / (1.0 - p))


def unconstrain_bounded(value: float, lower: float, upper: float) -> float:
    """Map a bounded parameter value into the real line."""
    eps = 1e-12
    p = (value - lower) / (upper - lower)
    p = np.clip(p, eps, 1.0 - eps)
    return float(logit(p))


def constrain_bounded(z: float, lower: float, upper: float) -> Tuple[float, float]:
    """Map an unconstrained scalar into (lower, upper).

    Returns
    -------
    value : float
        Natural parameter value.
    log_abs_jacobian : float
        log | d value / d z |, needed if a posterior over the natural parameters
        is sampled using proposals in unconstrained space.
    """
    p = float(logistic(z))
    value = lower + (upper - lower) * p
    # d value / dz = (upper-lower) p (1-p)
    log_j = math.log(upper - lower) + math.log(max(p * (1.0 - p), 1e-300))
    return value, log_j


def default_param_specs(data: Optional[pd.DataFrame] = None) -> List[ParamSpec]:
    """Default broad priors/support restrictions.

    These are intentionally weak.  The most economically important restrictions
    mirror the QPM note: beta4 > 0, alpha3 > 0, phi_pi > 1, and omega_z in [0, 1].

    If data are passed, the equilibrium exchange-rate mean receives data-aware
    bounds, because `sbar_bar` is a log-level parameter and exchange-rate levels
    differ across applications.
    """
    if data is not None and "s" in data:
        s_mean = float(np.nanmean(data["s"].to_numpy()))
        s_lo, s_hi = s_mean - 2.0, s_mean + 2.0
    else:
        s_lo, s_hi = -5.0, 5.0

    specs = [
        # IS curve: x_t = beta1 x_{t-1} + beta2 EH x_{t+1} + ...
        ParamSpec("beta1", -0.99, 0.99),
        ParamSpec("beta2", 0.00, 0.99),
        ParamSpec("beta3", -3.00, 3.00),
        ParamSpec("beta4", 1e-6, 5.00),   # real-rate gap semi-elasticity; restricted positive
        ParamSpec("beta5", -3.00, 3.00),
        ParamSpec("beta6", -3.00, 3.00),

        # Phillips curve
        ParamSpec("alpha1", 0.00, 0.99),
        ParamSpec("alpha2", 0.00, 0.99),
        ParamSpec("alpha3", 1e-6, 5.00),  # inflation response to domestic slack; restricted positive
        ParamSpec("alpha4", -3.00, 3.00),
        ParamSpec("alpha5", -3.00, 3.00),
        ParamSpec("alpha6", -3.00, 3.00),

        # FX gap equation
        ParamSpec("delta1", 0.00, 0.99),
        ParamSpec("delta2", -10.00, 10.00),

        # Monetary rule
        ParamSpec("rho_i", 0.00, 0.99),
        ParamSpec("phi_pi", 1.0001, 8.00),  # Taylor principle support
        ParamSpec("phi_x", -3.00, 3.00),

        # Hybrid expectations
        ParamSpec("omega_x", 0.00, 1.00),
        ParamSpec("omega_pi", 0.00, 1.00),
        ParamSpec("omega_q", 0.00, 1.00),

        # Latent equilibrium dynamics
        ParamSpec("rho_r", 0.00, 0.995),
        ParamSpec("rbar", -10.00, 10.00),
        ParamSpec("rho_g", 0.00, 0.995),
        ParamSpec("gbar", -5.00, 5.00),
        ParamSpec("rho_s", 0.00, 0.995),
        ParamSpec("sbar_bar", s_lo, s_hi),

        # Structural shock standard deviations
        ParamSpec("sigma_x", 1e-5, 10.0),
        ParamSpec("sigma_pi", 1e-5, 10.0),
        ParamSpec("sigma_q", 1e-5, 10.0),
        ParamSpec("sigma_i", 1e-5, 10.0),
        ParamSpec("sigma_r", 1e-5, 10.0),
        ParamSpec("sigma_g", 1e-5, 10.0),
        ParamSpec("sigma_s", 1e-5, 10.0),

        # Measurement noise for core observed variables.  Exogenous observables
        # are pinned down by small fixed measurement noise, not estimated here.
        ParamSpec("sigma_y_meas", 1e-6, 5.0),
        ParamSpec("sigma_pi_meas", 1e-6, 5.0),
        ParamSpec("sigma_i_meas", 1e-6, 5.0),
        ParamSpec("sigma_s_meas", 1e-6, 5.0),
    ]
    return specs


class ParameterMap:
    """Bidirectional map between an unconstrained vector and parameter dict."""

    def __init__(self, specs: Sequence[ParamSpec]):
        self.specs = list(specs)
        self.names = [s.name for s in self.specs]

    def unpack(self, theta: np.ndarray) -> Tuple[Dict[str, float], float]:
        """Transform unconstrained vector into parameter dictionary.

        Returns the dictionary and the log absolute Jacobian of the transform.
        """
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self.specs),):
            raise ValueError(f"theta must have shape {(len(self.specs),)}, got {theta.shape}")
        params: Dict[str, float] = {}
        log_j = 0.0
        for z, spec in zip(theta, self.specs):
            value, lj = constrain_bounded(float(z), spec.lower, spec.upper)
            params[spec.name] = value
            log_j += lj
        return params, log_j

    def pack(self, params: Mapping[str, float]) -> np.ndarray:
        theta = np.zeros(len(self.specs), dtype=float)
        for k, spec in enumerate(self.specs):
            if spec.name not in params:
                raise KeyError(f"missing parameter {spec.name}")
            theta[k] = unconstrain_bounded(float(params[spec.name]), spec.lower, spec.upper)
        return theta

    def log_prior_natural(self, params: Mapping[str, float]) -> float:
        """Log prior density over natural parameters.

        Default is independent uniforms over each support interval.  Optional
        Gaussian priors can be layered on top through ParamSpec.
        """
        lp = 0.0
        for spec in self.specs:
            value = float(params[spec.name])
            if not spec.contains(value):
                return -np.inf
            # Independent uniform density over the bounded interval.
            lp -= math.log(spec.upper - spec.lower)
            if spec.normal_mean is not None and spec.normal_sd is not None:
                sd = spec.normal_sd
                z = (value - spec.normal_mean) / sd
                lp += -0.5 * z * z - math.log(sd) - 0.5 * math.log(2.0 * math.pi)
        return lp


# -----------------------------------------------------------------------------
# 3. Exogenous AR(1) helper
# -----------------------------------------------------------------------------

def estimate_exogenous_ar1(
    data: pd.DataFrame,
    columns: Sequence[str] = EXOG_STATE_NAMES,
    min_sigma: float = 1e-4,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Estimate simple AR(1) laws for observable forcing variables.

    For each column u_t, estimate

        u_t = (1-rho) * mean + rho * u_{t-1} + eps_t.

    The estimates are used only to make model-consistent expectations explicit.
    This is not meant to be a structural model of external variables.
    """
    rhos: Dict[str, float] = {}
    means: Dict[str, float] = {}
    sigmas: Dict[str, float] = {}

    for col in columns:
        u = data[col].astype(float).to_numpy()
        valid = np.isfinite(u)
        u = u[valid]
        if len(u) < 4 or np.nanstd(u) < 1e-12:
            means[col] = float(np.nanmean(u)) if len(u) else 0.0
            rhos[col] = 0.95
            sigmas[col] = min_sigma
            continue

        y = u[1:]
        x = u[:-1]
        X = np.column_stack([np.ones_like(x), x])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        intercept, rho = float(coef[0]), float(coef[1])
        rho = float(np.clip(rho, -0.95, 0.995))
        mean = intercept / max(1.0 - rho, 1e-6)
        resid = y - (intercept + rho * x)
        sigma = float(max(np.nanstd(resid, ddof=1), min_sigma))

        means[col] = mean
        rhos[col] = rho
        sigmas[col] = sigma

    return rhos, means, sigmas


# -----------------------------------------------------------------------------
# 4. QPM model class: solution, Kalman filter, posterior
# -----------------------------------------------------------------------------


@dataclass
class SimpleOptimizeResult:
    """Small scipy-like result object returned by the built-in optimizer."""

    x: np.ndarray
    fun: float
    success: bool
    message: str
    nit: int

@dataclass
class StateSpaceSolution:
    """Reduced-form state-space objects implied by a parameter vector."""

    c: np.ndarray       # transition intercept, shape (n_state,)
    F: np.ndarray       # transition matrix, shape (n_state, n_state)
    R: np.ndarray       # shock loading matrix, shape (n_state, n_shock)
    Q: np.ndarray       # state innovation covariance, shape (n_state, n_state)
    H: np.ndarray       # observation matrix, shape (n_obs, n_state)
    V: np.ndarray       # observation covariance, shape (n_obs, n_obs)


@dataclass
class KalmanOutput:
    """Container for Kalman filter output."""

    loglik: float
    filtered_mean: np.ndarray      # T x n_state, E[a_t | y_1:t]
    filtered_cov: np.ndarray       # T x n_state x n_state
    predicted_mean: np.ndarray     # T x n_state, E[a_t | y_1:t-1]
    predicted_cov: np.ndarray      # T x n_state x n_state
    forecast_error: np.ndarray     # T x n_obs, missing entries are nan
    forecast_cov: List[np.ndarray] # one covariance per t for observed subset


class GlobalQPM:
    """Baseline semi-structural QPM with Bayesian Kalman likelihood."""

    def __init__(
        self,
        data: pd.DataFrame,
        param_specs: Optional[Sequence[ParamSpec]] = None,
        exog_rhos: Optional[Mapping[str, float]] = None,
        exog_means: Optional[Mapping[str, float]] = None,
        exog_sigmas: Optional[Mapping[str, float]] = None,
        exog_measurement_sigma: float = 1e-5,
        diffuse_scale: float = 10.0,
        solution_tol: float = 1e-10,
        solution_max_iter: int = 500,
        solution_relaxation: float = 0.5,
    ) -> None:
        missing = [c for c in OBS_NAMES if c not in data.columns]
        if missing:
            raise ValueError(
                "data is missing required columns: " + ", ".join(missing) +
                ". Expected columns are: " + ", ".join(OBS_NAMES)
            )

        self.data = data.copy()
        self.y_obs = self.data[OBS_NAMES].astype(float).to_numpy()
        self.T = self.y_obs.shape[0]
        self.index = self.data.index

        if param_specs is None:
            param_specs = default_param_specs(self.data)
        self.pmap = ParameterMap(param_specs)

        # Exogenous AR(1) laws are fixed by default.  This keeps the Bayesian
        # exercise focused on the QPM structural coefficients while still giving
        # model-consistent expectations a well-defined law of motion.
        est_rhos, est_means, est_sigmas = estimate_exogenous_ar1(self.data)
        self.exog_rhos = dict(est_rhos if exog_rhos is None else exog_rhos)
        self.exog_means = dict(est_means if exog_means is None else exog_means)
        self.exog_sigmas = dict(est_sigmas if exog_sigmas is None else exog_sigmas)
        self.exog_measurement_sigma = float(exog_measurement_sigma)

        self.diffuse_scale = float(diffuse_scale)
        self.solution_tol = float(solution_tol)
        self.solution_max_iter = int(solution_max_iter)
        self.solution_relaxation = float(solution_relaxation)

    # ------------------------------------------------------------------
    # 4.1 Structural residuals used by the reduced-form solver
    # ------------------------------------------------------------------

    def _expectation_terms(
        self,
        a_cur: np.ndarray,
        F_expect: np.ndarray,
        c_expect: np.ndarray,
        params: Mapping[str, float],
        a_lag: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        """Compute hybrid expectations appearing in equations (1)--(4).

        Model-consistent expectation component:
            E^M_t a_{t+1} = c + F a_t.

        Hybrid expectation component for x, pi, q:
            E^H_t z_{t+1} = omega_z E^M_t z_{t+1} + (1-omega_z) z_{t-1}.

        Interest-rate expectations are fully model-consistent.
        """
        expected_next = c_expect + F_expect @ a_cur

        x_lag = a_lag[STATE_INDEX["x"]]
        pi_lag = a_lag[STATE_INDEX["pi"]]
        q_lag = a_lag[STATE_INDEX["q"]]

        EH_x = params["omega_x"] * expected_next[STATE_INDEX["x"]] + (1.0 - params["omega_x"]) * x_lag
        EH_pi = params["omega_pi"] * expected_next[STATE_INDEX["pi"]] + (1.0 - params["omega_pi"]) * pi_lag
        EH_q = params["omega_q"] * expected_next[STATE_INDEX["q"]] + (1.0 - params["omega_q"]) * q_lag
        E_i = expected_next[STATE_INDEX["i"]]
        return EH_x, EH_pi, EH_q, E_i

    def _residual_system(
        self,
        a_cur: np.ndarray,
        a_lag: np.ndarray,
        shocks: np.ndarray,
        params: Mapping[str, float],
        F_expect: np.ndarray,
        c_expect: np.ndarray,
    ) -> np.ndarray:
        """Affine residual system defining the law of motion.

        Setting this residual vector to zero gives the current state as a linear
        function of lagged states and shocks.  The first four residuals are the
        behavioral equations in the PDF.  The next four are latent equilibrium
        state equations.  The final six are AR(1) laws for observable forcing
        variables.
        """
        r = np.zeros(N_STATE, dtype=float)

        # Current endogenous and latent variables.
        x = a_cur[STATE_INDEX["x"]]
        pi = a_cur[STATE_INDEX["pi"]]
        q = a_cur[STATE_INDEX["q"]]
        i = a_cur[STATE_INDEX["i"]]
        rn = a_cur[STATE_INDEX["rn"]]
        yp = a_cur[STATE_INDEX["yp"]]
        gp = a_cur[STATE_INDEX["gp"]]
        sbar = a_cur[STATE_INDEX["sbar"]]

        # Current exogenous forcing variables, included as states.
        xstar = a_cur[STATE_INDEX["xstar"]]
        fiscal = a_cur[STATE_INDEX["fiscal"]]
        commodity = a_cur[STATE_INDEX["commodity"]]
        i_star = a_cur[STATE_INDEX["i_star"]]
        risk = a_cur[STATE_INDEX["risk"]]
        pi_target = a_cur[STATE_INDEX["pi_target"]]

        # Lagged variables.
        x_lag = a_lag[STATE_INDEX["x"]]
        pi_lag = a_lag[STATE_INDEX["pi"]]
        i_lag = a_lag[STATE_INDEX["i"]]
        rn_lag = a_lag[STATE_INDEX["rn"]]
        yp_lag = a_lag[STATE_INDEX["yp"]]
        gp_lag = a_lag[STATE_INDEX["gp"]]
        sbar_lag = a_lag[STATE_INDEX["sbar"]]

        EH_x, EH_pi, EH_q, E_i = self._expectation_terms(
            a_cur=a_cur,
            F_expect=F_expect,
            c_expect=c_expect,
            params=params,
            a_lag=a_lag,
        )

        # Shock names for readability.
        eps_x = shocks[SHOCK_NAMES.index("eps_x")]
        eps_pi = shocks[SHOCK_NAMES.index("eps_pi")]
        eps_q = shocks[SHOCK_NAMES.index("eps_q")]
        eps_i = shocks[SHOCK_NAMES.index("eps_i")]
        eps_r = shocks[SHOCK_NAMES.index("eps_r")]
        eps_g = shocks[SHOCK_NAMES.index("eps_g")]
        eps_s = shocks[SHOCK_NAMES.index("eps_s")]

        # Equation (2) from the note: expected real-rate gap.
        real_rate_gap = (E_i - EH_pi) - rn

        # Equation (1): IS curve.
        r[STATE_INDEX["x"]] = x - (
            params["beta1"] * x_lag
            + params["beta2"] * EH_x
            + params["beta3"] * xstar
            - params["beta4"] * real_rate_gap
            + params["beta5"] * fiscal
            + params["beta6"] * q
            + eps_x
        )

        # Equation (3): Phillips curve.
        r[STATE_INDEX["pi"]] = pi - (
            params["alpha1"] * pi_lag
            + params["alpha2"] * EH_pi
            + params["alpha3"] * x
            + params["alpha4"] * xstar
            + params["alpha5"] * commodity
            + params["alpha6"] * q
            + eps_pi
        )

        # Equation (4): exchange-rate gap equation.  The /4 converts an
        # annualized interest differential into a quarterly unit contribution.
        r[STATE_INDEX["q"]] = q - (
            params["delta1"] * EH_q
            + (params["delta2"] / 4.0) * (i - i_star - risk)
            + eps_q
        )

        # Equation (5): smoothed monetary policy rule.
        r[STATE_INDEX["i"]] = i - (
            params["rho_i"] * i_lag
            + (1.0 - params["rho_i"]) * (
                rn + pi_target + params["phi_pi"] * pi + params["phi_x"] * x
            )
            + eps_i
        )

        # Equation (10): neutral real rate AR(1).
        r[STATE_INDEX["rn"]] = rn - (
            (1.0 - params["rho_r"]) * params["rbar"]
            + params["rho_r"] * rn_lag
            + eps_r
        )

        # Equations (14)--(15): potential output and potential growth.
        r[STATE_INDEX["gp"]] = gp - (
            (1.0 - params["rho_g"]) * params["gbar"]
            + params["rho_g"] * gp_lag
            + eps_g
        )
        r[STATE_INDEX["yp"]] = yp - (yp_lag + gp)

        # Equation (12): equilibrium exchange-rate component.
        r[STATE_INDEX["sbar"]] = sbar - (
            (1.0 - params["rho_s"]) * params["sbar_bar"]
            + params["rho_s"] * sbar_lag
            + eps_s
        )

        # AR(1) laws for the appended exogenous forcing states.
        for j, name in enumerate(EXOG_STATE_NAMES):
            idx = STATE_INDEX[name]
            eps = shocks[7 + j]
            rho = self.exog_rhos[name]
            mean = self.exog_means[name]
            r[idx] = a_cur[idx] - ((1.0 - rho) * mean + rho * a_lag[idx] + eps)

        return r

    def _initial_expectation_law(self, params: Mapping[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        """Starting point for the fixed-point solution of expectations.

        Endogenous rows start near zero.  Latent and exogenous rows start at
        their mechanical AR/trend laws.  The fixed-point loop then updates all
        rows jointly until the expectations used inside the structural equations
        are consistent with the transition law that those equations imply.
        """
        F = np.zeros((N_STATE, N_STATE), dtype=float)
        c = np.zeros(N_STATE, dtype=float)

        # Latent processes.
        F[STATE_INDEX["rn"], STATE_INDEX["rn"]] = params["rho_r"]
        c[STATE_INDEX["rn"]] = (1.0 - params["rho_r"]) * params["rbar"]

        F[STATE_INDEX["gp"], STATE_INDEX["gp"]] = params["rho_g"]
        c[STATE_INDEX["gp"]] = (1.0 - params["rho_g"]) * params["gbar"]
        F[STATE_INDEX["yp"], STATE_INDEX["yp"]] = 1.0
        F[STATE_INDEX["yp"], STATE_INDEX["gp"]] = params["rho_g"]
        c[STATE_INDEX["yp"]] = (1.0 - params["rho_g"]) * params["gbar"]

        F[STATE_INDEX["sbar"], STATE_INDEX["sbar"]] = params["rho_s"]
        c[STATE_INDEX["sbar"]] = (1.0 - params["rho_s"]) * params["sbar_bar"]

        # Exogenous forcing processes.
        for name in EXOG_STATE_NAMES:
            idx = STATE_INDEX[name]
            rho = self.exog_rhos[name]
            mean = self.exog_means[name]
            F[idx, idx] = rho
            c[idx] = (1.0 - rho) * mean

        # Plausible endogenous persistence anchors help convergence but are not
        # imposed: they are overwritten by the fixed-point iterations.
        F[STATE_INDEX["x"], STATE_INDEX["x"]] = params["beta1"]
        F[STATE_INDEX["pi"], STATE_INDEX["pi"]] = params["alpha1"]
        F[STATE_INDEX["q"], STATE_INDEX["q"]] = min(params["delta1"], 0.95)
        F[STATE_INDEX["i"], STATE_INDEX["i"]] = params["rho_i"]
        return c, F

    def _affine_law_given_expectations(
        self,
        params: Mapping[str, float],
        c_expect: np.ndarray,
        F_expect: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve current state as an affine function of lagged state and shocks.

        The residual system is affine:

            residual(a_t, a_{t-1}, eps_t) = M a_t + K a_{t-1} + N eps_t + d.

        Setting residual = 0 gives

            a_t = c + F a_{t-1} + R eps_t.

        Instead of hand-deriving every coefficient, we exploit linearity and
        recover M, K, N, d by evaluating the residual function on basis vectors.
        This keeps the implementation less error-prone and easier to modify.
        """
        zero_state = np.zeros(N_STATE)
        zero_shock = np.zeros(N_SHOCK)

        base = self._residual_system(
            a_cur=zero_state,
            a_lag=zero_state,
            shocks=zero_shock,
            params=params,
            F_expect=F_expect,
            c_expect=c_expect,
        )

        # M: derivative of residuals with respect to current state.
        M = np.zeros((N_STATE, N_STATE))
        for j in range(N_STATE):
            e = np.zeros(N_STATE)
            e[j] = 1.0
            val = self._residual_system(e, zero_state, zero_shock, params, F_expect, c_expect)
            M[:, j] = val - base

        # K: derivative of residuals with respect to lagged state.
        K = np.zeros((N_STATE, N_STATE))
        for j in range(N_STATE):
            e = np.zeros(N_STATE)
            e[j] = 1.0
            val = self._residual_system(zero_state, e, zero_shock, params, F_expect, c_expect)
            K[:, j] = val - base

        # N: derivative of residuals with respect to shocks.
        N = np.zeros((N_STATE, N_SHOCK))
        for j in range(N_SHOCK):
            e = np.zeros(N_SHOCK)
            e[j] = 1.0
            val = self._residual_system(zero_state, zero_state, e, params, F_expect, c_expect)
            N[:, j] = val - base

        try:
            c = -np.linalg.solve(M, base)
            F = -np.linalg.solve(M, K)
            R = -np.linalg.solve(M, N)
        except LinAlgError as exc:
            raise LinAlgError("singular contemporaneous system while solving QPM") from exc

        return c, F, R

    def solve_state_space(self, params: Mapping[str, float]) -> StateSpaceSolution:
        """Solve the QPM and build state-space matrices.

        This is the core implementation of the PDF equations.  The fixed-point
        loop enforces that E^M_t a_{t+1} used in hybrid expectations is exactly
        the same transition law implied by the structural equations.
        """
        c_old, F_old = self._initial_expectation_law(params)

        R_new = np.zeros((N_STATE, N_SHOCK))
        for _ in range(self.solution_max_iter):
            c_new, F_new, R_new = self._affine_law_given_expectations(params, c_old, F_old)

            # Relaxation prevents oscillation under strongly forward-looking
            # parameter values.
            relax = self.solution_relaxation
            c_next = relax * c_new + (1.0 - relax) * c_old
            F_next = relax * F_new + (1.0 - relax) * F_old

            err = max(
                float(np.max(np.abs(c_next - c_old))),
                float(np.max(np.abs(F_next - F_old))),
            )
            c_old, F_old = c_next, F_next
            if err < self.solution_tol:
                break
        else:
            raise RuntimeError("QPM expectations fixed point did not converge")

        # Recompute exactly at the converged expectation law.
        c, F, R = self._affine_law_given_expectations(params, c_old, F_old)

        if not np.all(np.isfinite(F)) or not np.all(np.isfinite(c)) or not np.all(np.isfinite(R)):
            raise RuntimeError("non-finite state-space solution")

        # Shock covariance.  Structural shocks are estimated; exogenous forcing
        # shocks are fixed from preliminary AR(1) estimates.
        shock_sds = np.array([
            params["sigma_x"],
            params["sigma_pi"],
            params["sigma_q"],
            params["sigma_i"],
            params["sigma_r"],
            params["sigma_g"],
            params["sigma_s"],
            self.exog_sigmas["xstar"],
            self.exog_sigmas["fiscal"],
            self.exog_sigmas["commodity"],
            self.exog_sigmas["i_star"],
            self.exog_sigmas["risk"],
            self.exog_sigmas["pi_target"],
        ], dtype=float)
        Q = R @ np.diag(shock_sds ** 2) @ R.T
        Q = 0.5 * (Q + Q.T)

        # Observation matrix.
        H = np.zeros((N_OBS, N_STATE), dtype=float)
        H[OBS_INDEX["y"], STATE_INDEX["yp"]] = 1.0
        H[OBS_INDEX["y"], STATE_INDEX["x"]] = 1.0
        H[OBS_INDEX["pi"], STATE_INDEX["pi"]] = 1.0
        H[OBS_INDEX["i"], STATE_INDEX["i"]] = 1.0
        H[OBS_INDEX["s"], STATE_INDEX["sbar"]] = 1.0
        H[OBS_INDEX["s"], STATE_INDEX["q"]] = 1.0
        for name in EXOG_STATE_NAMES:
            H[OBS_INDEX[name], STATE_INDEX[name]] = 1.0

        obs_sds = np.array([
            params["sigma_y_meas"],
            params["sigma_pi_meas"],
            params["sigma_i_meas"],
            params["sigma_s_meas"],
            self.exog_measurement_sigma,
            self.exog_measurement_sigma,
            self.exog_measurement_sigma,
            self.exog_measurement_sigma,
            self.exog_measurement_sigma,
            self.exog_measurement_sigma,
        ], dtype=float)
        V = np.diag(obs_sds ** 2)

        return StateSpaceSolution(c=c, F=F, R=R, Q=Q, H=H, V=V)

    # ------------------------------------------------------------------
    # 4.2 Kalman filtering and smoothing
    # ------------------------------------------------------------------

    def initial_state_from_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Construct a diffuse but economically sensible initial state.

        The first observation pins down initial y, s, i, pi and exogenous states.
        We start gaps at zero, set potential output and trend FX equal to their
        observed levels, and initialize the neutral real rate using i - target.
        """
        first = self.data.iloc[0]
        a0 = np.zeros(N_STATE, dtype=float)
        a0[STATE_INDEX["x"]] = 0.0
        a0[STATE_INDEX["pi"]] = float(first["pi"])
        a0[STATE_INDEX["q"]] = 0.0
        a0[STATE_INDEX["i"]] = float(first["i"])
        a0[STATE_INDEX["rn"]] = float(first["i"] - first["pi_target"])
        a0[STATE_INDEX["yp"]] = float(first["y"])
        if self.T >= 2:
            a0[STATE_INDEX["gp"]] = float(self.data["y"].iloc[1] - self.data["y"].iloc[0])
        else:
            a0[STATE_INDEX["gp"]] = 0.0
        a0[STATE_INDEX["sbar"]] = float(first["s"])
        for name in EXOG_STATE_NAMES:
            a0[STATE_INDEX[name]] = float(first[name])

        P0 = np.eye(N_STATE) * self.diffuse_scale
        # Potential output and exchange-rate trend are initialized around the
        # first observed levels but still diffuse enough to move.
        P0[STATE_INDEX["yp"], STATE_INDEX["yp"]] = self.diffuse_scale
        P0[STATE_INDEX["sbar"], STATE_INDEX["sbar"]] = self.diffuse_scale
        return a0, P0

    @staticmethod
    def _safe_cholesky_solve(S: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, float]:
        """Solve S^{-1} v and return log det S with diagonal jitter if needed.

        This avoids scipy on purpose.  With S = L L', solve in two triangular
        steps using numpy.linalg.solve.  The small diagonal jitter is only a
        numerical safeguard for nearly singular forecast covariance matrices.
        """
        jitter = 0.0
        eye = np.eye(S.shape[0])
        for _ in range(8):
            try:
                L = np.linalg.cholesky(S + jitter * eye)
                z = np.linalg.solve(L, v)
                sol = np.linalg.solve(L.T, z)
                logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
                return sol, logdet
            except LinAlgError:
                jitter = 1e-10 if jitter == 0.0 else jitter * 10.0
        raise LinAlgError("forecast covariance is not positive definite")

    def kalman_filter(self, params: Mapping[str, float]) -> KalmanOutput:
        """Run Kalman filter and return log likelihood and filtered states."""
        ss = self.solve_state_space(params)
        a_prev, P_prev = self.initial_state_from_data()

        filt_mean = np.zeros((self.T, N_STATE))
        filt_cov = np.zeros((self.T, N_STATE, N_STATE))
        pred_mean = np.zeros((self.T, N_STATE))
        pred_cov = np.zeros((self.T, N_STATE, N_STATE))
        forecast_error = np.full((self.T, N_OBS), np.nan)
        forecast_cov_list: List[np.ndarray] = []

        loglik = 0.0

        for t in range(self.T):
            # Prediction step: a_t | Y_{t-1}
            if t == 0:
                a_pred = a_prev
                P_pred = P_prev
            else:
                a_pred = ss.c + ss.F @ a_prev
                P_pred = ss.F @ P_prev @ ss.F.T + ss.Q
                P_pred = 0.5 * (P_pred + P_pred.T)

            y_t = self.y_obs[t]
            observed = np.isfinite(y_t)
            H_t = ss.H[observed, :]
            V_t = ss.V[np.ix_(observed, observed)]
            y_obs_t = y_t[observed]

            if H_t.shape[0] == 0:
                # Entire row missing: prediction becomes filtered state.
                a_filt = a_pred
                P_filt = P_pred
                forecast_cov_list.append(np.empty((0, 0)))
            else:
                v_t = y_obs_t - H_t @ a_pred
                S_t = H_t @ P_pred @ H_t.T + V_t
                S_t = 0.5 * (S_t + S_t.T)

                Sinv_v, logdet_S = self._safe_cholesky_solve(S_t, v_t)
                quad = float(v_t.T @ Sinv_v)
                n_t = H_t.shape[0]
                loglik += -0.5 * (n_t * math.log(2.0 * math.pi) + logdet_S + quad)

                # Kalman gain computed as P H' S^{-1}.  Reuse Cholesky solve
                # for numerical stability.
                Sinv_HP, _ = self._safe_cholesky_solve(S_t, H_t @ P_pred)
                K_t = Sinv_HP.T

                a_filt = a_pred + K_t @ v_t
                P_filt = P_pred - K_t @ H_t @ P_pred
                P_filt = 0.5 * (P_filt + P_filt.T)

                forecast_error[t, observed] = v_t
                forecast_cov_list.append(S_t)

            pred_mean[t] = a_pred
            pred_cov[t] = P_pred
            filt_mean[t] = a_filt
            filt_cov[t] = P_filt

            a_prev, P_prev = a_filt, P_filt

        return KalmanOutput(
            loglik=float(loglik),
            filtered_mean=filt_mean,
            filtered_cov=filt_cov,
            predicted_mean=pred_mean,
            predicted_cov=pred_cov,
            forecast_error=forecast_error,
            forecast_cov=forecast_cov_list,
        )

    def smooth(self, theta_or_params: np.ndarray | Mapping[str, float]) -> pd.DataFrame:
        """Run the Kalman filter and RTS smoother; return smoothed states.

        Parameters can be passed either as an unconstrained vector or as a natural
        parameter dictionary.
        """
        if isinstance(theta_or_params, Mapping):
            params = dict(theta_or_params)
        else:
            params, _ = self.pmap.unpack(np.asarray(theta_or_params, dtype=float))

        ss = self.solve_state_space(params)
        kf = self.kalman_filter(params)

        sm_mean = np.zeros_like(kf.filtered_mean)
        sm_cov = np.zeros_like(kf.filtered_cov)
        sm_mean[-1] = kf.filtered_mean[-1]
        sm_cov[-1] = kf.filtered_cov[-1]

        for t in range(self.T - 2, -1, -1):
            P_f = kf.filtered_cov[t]
            P_pred_next = kf.predicted_cov[t + 1]

            # J_t = P_{t|t} F' P_{t+1|t}^{-1}
            try:
                A = P_pred_next + 1e-10 * np.eye(N_STATE)
                L = np.linalg.cholesky(A)
                B = ss.F @ P_f.T
                Z = np.linalg.solve(L, B)
                J_t_T = np.linalg.solve(L.T, Z)
                J_t = J_t_T.T
            except LinAlgError:
                J_t = P_f @ ss.F.T @ np.linalg.pinv(P_pred_next)

            sm_mean[t] = kf.filtered_mean[t] + J_t @ (sm_mean[t + 1] - kf.predicted_mean[t + 1])
            sm_cov[t] = P_f + J_t @ (sm_cov[t + 1] - P_pred_next) @ J_t.T
            sm_cov[t] = 0.5 * (sm_cov[t] + sm_cov[t].T)

        out = pd.DataFrame(sm_mean, index=self.index, columns=[f"state_{n}" for n in STATE_NAMES])
        # Convenience aliases without the state_ prefix.
        for j, name in enumerate(STATE_NAMES):
            out[name] = sm_mean[:, j]
        out["output_gap"] = out["x"]
        out["inflation_gap"] = out["pi"]
        out["fx_gap"] = out["q"]
        out["neutral_real_rate"] = out["rn"]
        out["potential_output"] = out["yp"]
        out["equilibrium_exchange_rate"] = out["sbar"]
        return out

    # ------------------------------------------------------------------
    # 4.3 Posterior and estimation
    # ------------------------------------------------------------------

    def log_posterior(
        self,
        theta: np.ndarray,
        include_transform_jacobian: bool = True,
        return_parts: bool = False,
    ) -> float | Tuple[float, Dict[str, float]]:
        """Log posterior density in unconstrained coordinates.

        log posterior = Kalman log likelihood + log prior over natural params
                        + optional transform Jacobian.
        """
        try:
            params, log_j = self.pmap.unpack(theta)
            lp_nat = self.pmap.log_prior_natural(params)
            if not np.isfinite(lp_nat):
                val = -np.inf
                parts = {"loglik": -np.inf, "logprior": lp_nat, "logjac": log_j}
            else:
                kf = self.kalman_filter(params)
                val = kf.loglik + lp_nat + (log_j if include_transform_jacobian else 0.0)
                parts = {"loglik": kf.loglik, "logprior": lp_nat, "logjac": log_j}
        except Exception as exc:
            # Invalid parameter combinations can fail the LRE solution or the
            # Kalman filter.  In posterior evaluation they simply get zero mass.
            val = -np.inf
            parts = {"loglik": -np.inf, "logprior": -np.inf, "logjac": -np.inf, "error": str(exc)}

        if return_parts:
            return float(val), parts
        return float(val)

    def neg_log_posterior(self, theta: np.ndarray) -> float:
        lp = self.log_posterior(theta)
        if not np.isfinite(lp):
            return 1e100
        return -float(lp)

    def default_initial_params(self) -> Dict[str, float]:
        """Economically plausible starting point for estimation.

        These values are not presented as estimates.  They are merely a stable
        starting point for the optimizer/sampler.
        """
        s_mean = float(np.nanmean(self.data["s"].to_numpy()))
        y_sd = float(max(np.nanstd(self.data["y"].to_numpy()), 1e-3))
        pi_sd = float(max(np.nanstd(self.data["pi"].to_numpy()), 0.1))
        i_sd = float(max(np.nanstd(self.data["i"].to_numpy()), 0.1))
        s_sd = float(max(np.nanstd(self.data["s"].to_numpy()), 0.01))

        return {
            "beta1": 0.55,
            "beta2": 0.20,
            "beta3": 0.10,
            "beta4": 0.30,
            "beta5": 0.05,
            "beta6": 0.05,
            "alpha1": 0.45,
            "alpha2": 0.20,
            "alpha3": 0.10,
            "alpha4": 0.05,
            "alpha5": 0.05,
            "alpha6": 0.05,
            "delta1": 0.30,
            "delta2": -0.50,
            "rho_i": 0.75,
            "phi_pi": 1.50,
            "phi_x": 0.25,
            "omega_x": 0.50,
            "omega_pi": 0.50,
            "omega_q": 0.50,
            "rho_r": 0.90,
            "rbar": float(np.nanmean(self.data["i"] - self.data["pi_target"])),
            "rho_g": 0.80,
            "gbar": float(np.nanmean(self.data["y"].diff().dropna())) if self.T >= 2 else 0.0,
            "rho_s": 0.95,
            "sbar_bar": s_mean,
            "sigma_x": 0.5 * pi_sd,
            "sigma_pi": 0.5 * pi_sd,
            "sigma_q": 0.5 * s_sd,
            "sigma_i": 0.5 * i_sd,
            "sigma_r": 0.25 * i_sd,
            "sigma_g": 0.25 * y_sd,
            "sigma_s": 0.25 * s_sd,
            "sigma_y_meas": 0.10 * y_sd,
            "sigma_pi_meas": 0.05 * pi_sd,
            "sigma_i_meas": 0.05 * i_sd,
            "sigma_s_meas": 0.05 * s_sd,
        }

    def default_initial_unconstrained(self) -> np.ndarray:
        return self.pmap.pack(self.default_initial_params())

    def fit_map(
        self,
        theta0: Optional[np.ndarray] = None,
        step0: float = 0.20,
        shrink: float = 0.70,
        maxiter: int = 500,
        tol: float = 1e-4,
        random_seed: Optional[int] = None,
    ) -> SimpleOptimizeResult:
        """Find a posterior mode using a transparent coordinate-pattern search.

        This deliberately avoids scipy so the module has only numpy/pandas
        dependencies.  The algorithm is simple: try positive and negative moves
        along each unconstrained parameter direction; if no move improves the
        posterior, shrink the step.  It is not the fastest optimizer, but it is
        reliable enough for obtaining a starting point for MH and easy to audit.
        """
        rng = np.random.default_rng(random_seed)
        if theta0 is None:
            theta = self.default_initial_unconstrained()
        else:
            theta = np.asarray(theta0, dtype=float).copy()

        best = self.neg_log_posterior(theta)
        step = float(step0)
        n_par = len(theta)

        for it in range(maxiter):
            improved = False
            order = rng.permutation(n_par)
            for j in order:
                for direction in (1.0, -1.0):
                    cand = theta.copy()
                    cand[j] += direction * step
                    val = self.neg_log_posterior(cand)
                    if val < best:
                        theta, best = cand, val
                        improved = True
            if not improved:
                step *= shrink
                if step < tol:
                    return SimpleOptimizeResult(
                        x=theta, fun=best, success=True,
                        message="coordinate search converged", nit=it + 1
                    )
        return SimpleOptimizeResult(
            x=theta, fun=best, success=False,
            message="maximum iterations reached", nit=maxiter
        )

    def sample_mh(
        self,
        theta_start: np.ndarray,
        n_draws: int = 5000,
        burn: int = 1000,
        proposal_scale: float | np.ndarray = 0.05,
        random_seed: Optional[int] = None,
        target_acceptance_warning: bool = True,
    ) -> pd.DataFrame:
        """Random-walk Metropolis-Hastings sampler.

        This routine is intentionally simple.  It is adequate for learning and
        small exercises, but for production estimation you may want to replace it
        with NUTS/HMC in PyMC/Stan after validating the model here.
        """
        rng = np.random.default_rng(random_seed)
        theta = np.asarray(theta_start, dtype=float).copy()
        n_par = len(theta)
        if np.isscalar(proposal_scale):
            prop_cov_chol = float(proposal_scale) * np.eye(n_par)
        else:
            prop_cov_chol = np.asarray(proposal_scale, dtype=float)
            if prop_cov_chol.shape != (n_par, n_par):
                raise ValueError("proposal_scale matrix must be n_par x n_par")

        current_lp = self.log_posterior(theta)
        if not np.isfinite(current_lp):
            raise ValueError("theta_start has non-finite posterior density")

        kept: List[np.ndarray] = []
        accepted = 0
        total = burn + n_draws

        for m in range(total):
            proposal = theta + prop_cov_chol @ rng.normal(size=n_par)
            proposal_lp = self.log_posterior(proposal)
            log_alpha = proposal_lp - current_lp
            if np.isfinite(log_alpha) and math.log(rng.uniform()) < log_alpha:
                theta = proposal
                current_lp = proposal_lp
                if m >= burn:
                    accepted += 1
            if m >= burn:
                kept.append(theta.copy())

        arr = np.vstack(kept)
        natural = []
        for row in arr:
            p, _ = self.pmap.unpack(row)
            natural.append(p)
        draws = pd.DataFrame(natural)
        draws.attrs["acceptance_rate"] = accepted / max(n_draws, 1)

        if target_acceptance_warning:
            ar = draws.attrs["acceptance_rate"]
            if ar < 0.15 or ar > 0.55:
                warnings.warn(
                    f"MH acceptance rate is {ar:.3f}. Consider adjusting proposal_scale."
                )
        return draws

    # ------------------------------------------------------------------
    # 4.4 Diagnostics and simulation
    # ------------------------------------------------------------------

    def summarize_params(self, theta_or_draws: np.ndarray | pd.DataFrame) -> pd.DataFrame:
        """Summarize either one parameter vector or a DataFrame of posterior draws."""
        if isinstance(theta_or_draws, pd.DataFrame):
            draws = theta_or_draws
            return draws.quantile([0.05, 0.50, 0.95]).T.rename(
                columns={0.05: "p05", 0.50: "median", 0.95: "p95"}
            )
        params, _ = self.pmap.unpack(np.asarray(theta_or_draws, dtype=float))
        return pd.DataFrame({"value": params})

    def simulate(
        self,
        params: Mapping[str, float],
        T: int,
        a0: Optional[np.ndarray] = None,
        random_seed: Optional[int] = None,
        include_measurement_error: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Simulate states and observations from the solved QPM."""
        rng = np.random.default_rng(random_seed)
        ss = self.solve_state_space(params)
        if a0 is None:
            a_prev, _ = self.initial_state_from_data()
        else:
            a_prev = np.asarray(a0, dtype=float).copy()

        # Draw structural/process shocks directly, then map them to states with R.
        shock_sd_values = np.array([
            params["sigma_x"], params["sigma_pi"], params["sigma_q"], params["sigma_i"],
            params["sigma_r"], params["sigma_g"], params["sigma_s"],
            self.exog_sigmas["xstar"], self.exog_sigmas["fiscal"], self.exog_sigmas["commodity"],
            self.exog_sigmas["i_star"], self.exog_sigmas["risk"], self.exog_sigmas["pi_target"],
        ])
        obs_sd_values = np.sqrt(np.diag(ss.V))

        states = np.zeros((T, N_STATE))
        obs = np.zeros((T, N_OBS))
        for t in range(T):
            eps = rng.normal(scale=shock_sd_values)
            if t == 0:
                a_t = a_prev.copy()
            else:
                a_t = ss.c + ss.F @ a_prev + ss.R @ eps
            y_t = ss.H @ a_t
            if include_measurement_error:
                y_t = y_t + rng.normal(scale=obs_sd_values)
            states[t] = a_t
            obs[t] = y_t
            a_prev = a_t

        states_df = pd.DataFrame(states, columns=STATE_NAMES)
        obs_df = pd.DataFrame(obs, columns=OBS_NAMES)
        return states_df, obs_df


# -----------------------------------------------------------------------------
# 5. Synthetic data generator for smoke tests and tutorials
# -----------------------------------------------------------------------------

def make_synthetic_data(T: int = 120, random_seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Generate a small synthetic dataset from plausible QPM parameters.

    The synthetic generator uses the same GlobalQPM class.  This is useful for
    checking that the filter, smoother, and posterior machinery run end-to-end
    before replacing the data with real macro series.
    """
    rng = np.random.default_rng(random_seed)
    idx = pd.period_range("2000Q1", periods=T, freq="Q")

    # Start from simple exogenous series.  These are not meant to be realistic;
    # they just give the model something to condition on.
    exog = pd.DataFrame(index=idx)
    for name, rho, sd, mean in [
        ("xstar", 0.80, 0.30, 0.0),
        ("fiscal", 0.70, 0.20, 0.0),
        ("commodity", 0.60, 0.50, 0.0),
        ("i_star", 0.90, 0.20, 2.0),
        ("risk", 0.85, 0.30, 1.5),
        ("pi_target", 0.95, 0.05, 3.0),
    ]:
        u = np.zeros(T)
        u[0] = mean
        for t in range(1, T):
            u[t] = (1 - rho) * mean + rho * u[t - 1] + rng.normal(scale=sd)
        exog[name] = u

    # Placeholder observed core columns; GlobalQPM requires a complete DataFrame
    # to initialize exogenous AR laws.  They are overwritten after simulation.
    data0 = pd.DataFrame(index=idx)
    data0["y"] = np.cumsum(0.005 + rng.normal(scale=0.01, size=T))
    data0["pi"] = rng.normal(scale=0.5, size=T)
    data0["i"] = 5.0 + rng.normal(scale=0.5, size=T)
    data0["s"] = 1.0 + np.cumsum(rng.normal(scale=0.02, size=T))
    for col in EXOG_STATE_NAMES:
        data0[col] = exog[col]

    model = GlobalQPM(data0)
    params = model.default_initial_params()
    # Make the synthetic DGP a bit more dynamic while keeping a stable solution.
    params.update({
        "beta1": 0.45,
        "beta2": 0.15,
        "beta3": 0.15,
        "beta4": 0.25,
        "beta5": 0.08,
        "beta6": 0.04,
        "alpha1": 0.35,
        "alpha2": 0.20,
        "alpha3": 0.18,
        "alpha4": 0.05,
        "alpha5": 0.08,
        "alpha6": 0.06,
        "delta1": 0.35,
        "delta2": -0.80,
        "rho_i": 0.80,
        "phi_pi": 1.60,
        "phi_x": 0.30,
        "omega_x": 0.40,
        "omega_pi": 0.50,
        "omega_q": 0.30,
        "rho_r": 0.92,
        "rbar": 2.5,
        "rho_g": 0.75,
        "gbar": 0.006,
        "rho_s": 0.96,
        "sbar_bar": 1.2,
        "sigma_x": 0.25,
        "sigma_pi": 0.20,
        "sigma_q": 0.05,
        "sigma_i": 0.15,
        "sigma_r": 0.05,
        "sigma_g": 0.005,
        "sigma_s": 0.02,
        "sigma_y_meas": 0.01,
        "sigma_pi_meas": 0.02,
        "sigma_i_meas": 0.02,
        "sigma_s_meas": 0.01,
    })

    states, obs = model.simulate(params, T=T, random_seed=random_seed)
    obs.index = idx
    states.index = idx
    # Replace simulated exogenous observations by the externally generated ones
    # to keep them exactly observed and intuitive.
    for col in EXOG_STATE_NAMES:
        obs[col] = exog[col].to_numpy()
    return obs, params


if __name__ == "__main__":
    # Minimal smoke test.  Run:
    #     python global_qpm.py
    # This does not perform full estimation; it just verifies that solving,
    # filtering, and smoothing are internally coherent on synthetic data.
    data, true_params = make_synthetic_data(T=80, random_seed=42)
    model = GlobalQPM(data)
    theta0 = model.default_initial_unconstrained()
    lp, parts = model.log_posterior(theta0, return_parts=True)
    print("Initial log posterior:", lp)
    print("Parts:", parts)
    smoothed = model.smooth(theta0)
    print(smoothed[["output_gap", "inflation_gap", "fx_gap", "neutral_real_rate"]].head())

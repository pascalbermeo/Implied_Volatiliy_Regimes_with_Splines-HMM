"""Daily penalized tensor-product B-splines and reproducible option holdouts.

Coefficients have shape ``(n_basis_x, n_basis_t)``. Their C-order flattening
matches the x-major, maturity-minor columns of the design matrix. The objective
is mean squared residual plus ``penalty_x * ||D2x C||²`` plus
``penalty_t * ||C D2t.T||²`` plus ``ridge * ||C||²``. Second differences are
on coefficients, not physical-coordinate derivatives. In particular, the
clamped boundary knots mean that this penalty need not vanish for an affine
function of physical coordinates.
"""

from dataclasses import dataclass
import hashlib
from numbers import Integral
import struct

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.linalg import solve


_BOUNDARY_TOLERANCE = 1e-12


@dataclass(frozen=True)
class SplineConfig:
    """Fixed basis and smoothing settings; maturity coordinates are in years."""

    degree: int = 3
    n_basis_x: int = 9
    n_basis_t: int = 7
    x_min: float = -0.3
    x_max: float = 0.3
    t_min: float = 7 / 365
    t_max: float = 1.0
    penalty_x: float = 1e-4
    penalty_t: float = 1e-4
    ridge: float = 1e-10
    interior_knots_t: tuple[float, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.degree, Integral) or isinstance(self.degree, bool):
            raise ValueError("degree must be an integer")
        if self.degree < 1:
            raise ValueError("degree must be at least one")
        for name in ("n_basis_x", "n_basis_t"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
            if value < max(self.degree + 1, 3):
                raise ValueError(f"{name} must be at least max(degree + 1, 3)")
        bounds = np.asarray([self.x_min, self.x_max, self.t_min, self.t_max])
        if not np.isfinite(bounds).all():
            raise ValueError("basis boundaries must be finite")
        if self.x_min >= self.x_max or not 0 < self.t_min < self.t_max:
            raise ValueError("basis boundaries must be increasing with positive maturity")
        for name in ("penalty_x", "penalty_t", "ridge"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.interior_knots_t is not None:
            knots = np.asarray(self.interior_knots_t, dtype=float)
            if knots.ndim != 1 or len(knots) != self.n_basis_t - self.degree - 1:
                raise ValueError("interior_knots_t count must match n_basis_t - degree - 1")
            if not np.isfinite(knots).all() or np.any(np.diff(knots) <= 0):
                raise ValueError("interior maturity knots must be finite and strictly increasing")
            if np.any(knots <= self.t_min) or np.any(knots >= self.t_max):
                raise ValueError("interior maturity knots must lie strictly within the domain")
            object.__setattr__(self, "interior_knots_t", tuple(knots.tolist()))


@dataclass(frozen=True)
class SurfaceFit:
    """A fitted coefficient matrix and training/regularized-system diagnostics."""

    coefficients: np.ndarray
    condition_number: float
    train_rmse: float
    train_mae: float


def make_knots(config: SplineConfig) -> tuple[np.ndarray, np.ndarray]:
    """Create clamped knots; maturity may use explicitly specified interiors."""

    def axis_knots(lower, upper, n_basis, specified=None):
        interior_count = n_basis - config.degree - 1
        interior = np.linspace(lower, upper, interior_count + 2)[1:-1] if specified is None else np.asarray(specified)
        return np.concatenate(
            [np.repeat(lower, config.degree + 1), interior,
             np.repeat(upper, config.degree + 1)]
        )

    return (
        axis_knots(config.x_min, config.x_max, config.n_basis_x),
        axis_knots(config.t_min, config.t_max, config.n_basis_t, config.interior_knots_t),
    )


def _coordinates(x, t, config):
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    if x.ndim != 1 or t.ndim != 1 or x.shape != t.shape or x.size == 0:
        raise ValueError("x and t must be nonempty one-dimensional arrays of equal length")
    if not np.isfinite(x).all() or not np.isfinite(t).all():
        raise ValueError("surface coordinates must be finite")
    for values, lower, upper, name in (
        (x, config.x_min, config.x_max, "log-moneyness"),
        (t, config.t_min, config.t_max, "maturity"),
    ):
        if np.any(values < lower - _BOUNDARY_TOLERANCE) or np.any(
            values > upper + _BOUNDARY_TOLERANCE
        ):
            raise ValueError(f"{name} lies outside the fixed spline domain")
    # Eligibility already permits this tolerance; all material extrapolation fails.
    return np.clip(x, config.x_min, config.x_max), np.clip(t, config.t_min, config.t_max)


def design_matrix(x, t, config: SplineConfig) -> np.ndarray:
    """Evaluate paired coordinates without extrapolation, in x-major order."""
    x, t = _coordinates(x, t, config)
    knots_x, knots_t = make_knots(config)
    basis_x = BSpline.design_matrix(x, knots_x, config.degree, extrapolate=False).toarray()
    basis_t = BSpline.design_matrix(t, knots_t, config.degree, extrapolate=False).toarray()
    return (basis_x[:, :, None] * basis_t[:, None, :]).reshape(x.size, -1)


def fit_surface(x, t, y, config: SplineConfig) -> SurfaceFit:
    """Solve the specified penalized normal system with no fallback or tuning."""
    x, t = _coordinates(x, t, config)
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError("y must be a finite one-dimensional response matching x and t")
    if np.any(y <= 0):
        raise ValueError("observed implied volatility must be positive")
    n_coefficients = config.n_basis_x * config.n_basis_t
    if x.size < n_coefficients:
        raise ValueError("fitting requires at least as many rows as coefficients")
    if min(np.unique(x).size, np.unique(t).size) < config.degree + 1:
        raise ValueError("fitting requires at least degree + 1 distinct values on each axis")

    design = design_matrix(x, t, config)
    difference_x = np.diff(np.eye(config.n_basis_x), n=2, axis=0)
    difference_t = np.diff(np.eye(config.n_basis_t), n=2, axis=0)
    penalty = (
        config.penalty_x
        * np.kron(difference_x.T @ difference_x, np.eye(config.n_basis_t))
        + config.penalty_t
        * np.kron(np.eye(config.n_basis_x), difference_t.T @ difference_t)
        + config.ridge * np.eye(n_coefficients)
    )
    normal_matrix = design.T @ design / x.size + penalty
    right_hand_side = design.T @ y / x.size
    condition_number = float(np.linalg.cond(normal_matrix))
    if not np.isfinite(condition_number):
        raise np.linalg.LinAlgError("regularized normal matrix has nonfinite condition number")
    coefficients = solve(normal_matrix, right_hand_side, assume_a="pos")
    if not np.isfinite(coefficients).all():
        raise np.linalg.LinAlgError("surface solve produced nonfinite coefficients")
    residual = design @ coefficients - y
    return SurfaceFit(
        coefficients=coefficients.reshape(config.n_basis_x, config.n_basis_t),
        condition_number=condition_number,
        train_rmse=float(np.sqrt(np.mean(residual**2))),
        train_mae=float(np.mean(np.abs(residual))),
    )


def predict_surface(fit: SurfaceFit, x, t, config: SplineConfig) -> np.ndarray:
    """Predict paired coordinates using the saved coefficient ordering."""
    coefficients = np.asarray(fit.coefficients, dtype=float)
    if coefficients.shape != (config.n_basis_x, config.n_basis_t):
        raise ValueError("coefficient matrix does not match the configured basis")
    if not np.isfinite(coefficients).all():
        raise ValueError("coefficients must be finite")
    return design_matrix(x, t, config) @ coefficients.ravel(order="C")


def holdout_mask(frame: pd.DataFrame, fraction: float = 0.2, seed: int = 6416) -> np.ndarray:
    """Return a deterministic, row-order-independent within-date holdout mask.

    Split distinct coordinate pairs, keeping duplicates together. Strata cross
    each actual maturity value with moneyness bins bounded by
    [-.3, -.1, -.025, .025, .1, .3]. Each non-singleton stratum holds out
    ``max(1, floor(fraction * n_coordinates))`` groups, capped at n - 1.
    Singletons remain in training. Thus each observed maturity remains in
    training, and the exact held-out row fraction can differ from ``fraction``.
    BLAKE2b ranks coordinate pairs using the date and seed, with no dependence
    on option IDs, row indices, response values, or Python's randomized hash.
    """
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("holdout fraction must lie strictly between zero and one")
    if not isinstance(seed, Integral) or isinstance(seed, bool):
        raise ValueError("holdout seed must be an integer")
    required = {"date", "log_moneyness", "maturity_years"}
    if not required.issubset(frame.columns):
        raise ValueError(f"holdout frame is missing columns: {sorted(required - set(frame.columns))}")
    x, t = _coordinates(frame["log_moneyness"], frame["maturity_years"], SplineConfig())
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any() or dates.nunique() != 1:
        raise ValueError("holdout frame must contain one nonmissing observation date")
    salt = f"{int(seed)}:{dates.iloc[0].isoformat()}".encode("ascii")
    coordinates, inverse = np.unique(np.column_stack([x, t]), axis=0, return_inverse=True)
    # Equal signed zeros must hash identically after coordinate deduplication.
    coordinates[coordinates == 0] = 0.0
    bins = np.searchsorted([-0.1, -0.025, 0.025, 0.1], coordinates[:, 0], side="right")
    strata = {}
    for index, (coordinate, x_bin) in enumerate(zip(coordinates, bins)):
        strata.setdefault((coordinate[1], int(x_bin)), []).append(index)
    selected = np.zeros(coordinates.shape[0], dtype=bool)
    for indices in strata.values():
        if len(indices) == 1:
            continue
        n_holdout = min(len(indices) - 1, max(1, int(np.floor(fraction * len(indices)))))
        ranked = sorted(
            indices,
            key=lambda index: hashlib.blake2b(
                salt + struct.pack("!dd", *coordinates[index]), digest_size=16
            ).digest(),
        )
        selected[ranked[:n_holdout]] = True
    return selected[inverse]


if __name__ == "__main__":
    raise SystemExit("Use python splines/run_splines.py to fit the development pilot.")

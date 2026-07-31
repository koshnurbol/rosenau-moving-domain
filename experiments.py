"""Reproducible experiments for the moving-domain Rosenau equation.

The module implements the linearized Crank--Nicolson/Rubin--Graves
quintic B-spline Galerkin scheme described in the accompanying article.
It has no symbolic-algebra dependency: the manufactured source is evaluated
from analytic derivatives of the prescribed exact solution.

Run ``python experiments.py --help`` for the available verification suites.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from math import comb

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.linalg import solve_banded


HALF_BANDWIDTH = 5
QUADRATURE_ORDER = 14
_BASE_POLYNOMIAL = Polynomial([0.0, 0.0, 1.0, -2.0, 1.0])
_WAVE_NUMBER = 3.0 * np.pi


# ------------------------------------------------------------------ geometry
def geometry(kind: str, T: float = 1.0) -> dict[str, object]:
    """Return the boundary functions and their derivatives."""

    if kind == "H1":
        alpha = lambda t: 0.1 * np.asarray(t)
        beta = lambda t: 1.0 - 0.1 * np.asarray(t)
        alpha_p = lambda t: 0.1 + 0.0 * np.asarray(t)
        beta_p = lambda t: -0.1 + 0.0 * np.asarray(t)
    elif kind == "H2":
        alpha = lambda t: -0.1 * np.asarray(t)
        beta = lambda t: 1.0 + 0.1 * np.asarray(t)
        alpha_p = lambda t: -0.1 + 0.0 * np.asarray(t)
        beta_p = lambda t: 0.1 + 0.0 * np.asarray(t)
    elif kind == "H3":
        amplitude = 0.15
        frequency = np.pi / T
        alpha = lambda t: amplitude * np.sin(frequency * np.asarray(t))
        beta = lambda t: 1.0 - amplitude * np.sin(frequency * np.asarray(t))
        alpha_p = lambda t: amplitude * frequency * np.cos(frequency * np.asarray(t))
        beta_p = lambda t: -amplitude * frequency * np.cos(frequency * np.asarray(t))
    else:
        raise ValueError(f"unknown geometry {kind!r}; choose H1, H2 or H3")

    gamma = lambda t: beta(t) - alpha(t)
    gamma_p = lambda t: beta_p(t) - alpha_p(t)

    def transport(y: np.ndarray, t: float) -> np.ndarray:
        return alpha_p(t) + gamma_p(t) * np.asarray(y)

    return {
        "alpha": alpha,
        "beta": beta,
        "ap": alpha_p,
        "bp": beta_p,
        "gam": gamma,
        "gamp": gamma_p,
        "ah": transport,
    }


def profile_derivative(y: np.ndarray, order: int) -> np.ndarray:
    """Derivative of q(y)=y^2(1-y)^2 sin(3*pi*y)."""

    y = np.asarray(y)
    result = np.zeros_like(y, dtype=float)
    for sine_order in range(order + 1):
        polynomial_order = order - sine_order
        if polynomial_order > _BASE_POLYNOMIAL.degree():
            continue
        polynomial_part = _BASE_POLYNOMIAL.deriv(polynomial_order)(y)
        sine_part = _WAVE_NUMBER**sine_order * np.sin(
            _WAVE_NUMBER * y + 0.5 * np.pi * sine_order
        )
        result += comb(order, sine_order) * polynomial_part * sine_part
    return result


def build(kind: str, T: float = 1.0) -> dict[str, object]:
    """Return geometry, exact manufactured solution and source functions."""

    problem = geometry(kind, T)

    def exact(y: np.ndarray, t: float) -> np.ndarray:
        return np.exp(-t) * profile_derivative(y, 0)

    def exact_second(y: np.ndarray, t: float) -> np.ndarray:
        return np.exp(-t) * profile_derivative(y, 2)

    def forcing(y: np.ndarray, t: float) -> np.ndarray:
        y = np.asarray(y)
        decay = np.exp(-t)
        q0 = profile_derivative(y, 0)
        q1 = profile_derivative(y, 1)
        q4 = profile_derivative(y, 4)
        q5 = profile_derivative(y, 5)
        gamma = float(problem["gam"](t))
        gamma_p = float(problem["gamp"](t))
        transport = problem["ah"](y, t)
        return (
            -decay * q0
            + (decay * q1 + 2.0 * decay**2 * q0 * q1) / gamma
            - decay * q4 / gamma**4
            - transport * decay * q1 / gamma
            - 4.0 * gamma_p * decay * q4 / gamma**5
            - transport * decay * q5 / gamma**5
        )

    problem.update({"v": exact, "v2": exact_second, "f": forcing})
    return problem


# ------------------------------------------------------------------- space
_BOUNDARY_ELIMINATION = np.array(
    [[165.0 / 4.0, 130.0 / 4.0, 9.0 / 4.0],
     [-33.0 / 8.0, -18.0 / 8.0, -1.0 / 8.0]]
)
_GAUSS_POINTS, _GAUSS_WEIGHTS = leggauss(QUADRATURE_ORDER)


@lru_cache(maxsize=None)
def _basis_definition(N: int) -> tuple[tuple[BSpline, ...], np.ndarray]:
    if N < 2:
        raise ValueError("N must be at least 2")
    h = 1.0 / N
    knots = np.arange(-5, N + 6) * h
    splines = tuple(
        BSpline.basis_element(knots[(i - 3) + 5:(i + 3) + 6], extrapolate=False)
        for i in range(-2, N + 3)
    )
    transform = np.zeros((len(splines), N + 1))
    for k in range(N + 1):
        transform[k + 2, k] = 1.0
    for k in range(3):
        transform[0, k] += _BOUNDARY_ELIMINATION[0, k]
        transform[1, k] += _BOUNDARY_ELIMINATION[1, k]
        transform[-1, N - k] += _BOUNDARY_ELIMINATION[0, k]
        transform[-2, N - k] += _BOUNDARY_ELIMINATION[1, k]
    return splines, transform


def evaluate_basis(N: int, points: np.ndarray, derivative: int = 0) -> np.ndarray:
    """Evaluate the boundary-modified basis (or a derivative) at points."""

    points = np.asarray(points)
    splines, transform = _basis_definition(N)
    raw = np.array(
        [
            np.nan_to_num(
                spline.derivative(derivative)(points)
                if derivative
                else spline(points),
                nan=0.0,
            )
            for spline in splines
        ]
    )
    values = transform.T @ raw
    if derivative in (0, 1):
        endpoint_mask = np.isclose(points, 0.0) | np.isclose(points, 1.0)
        values[:, endpoint_mask] = 0.0
    return values


@lru_cache(maxsize=None)
def discretize(N: int) -> tuple[np.ndarray, ...]:
    """Assemble quadrature arrays and the two time-derivative matrices."""

    h = 1.0 / N
    points, weights = [], []
    for element in range(N):
        left, right = element * h, (element + 1) * h
        points.append(
            0.5 * (right - left) * _GAUSS_POINTS + 0.5 * (left + right)
        )
        weights.append(0.5 * (right - left) * _GAUSS_WEIGHTS)
    points = np.concatenate(points)
    weights = np.concatenate(weights)
    Q, Q1, Q2, Q3 = (
        evaluate_basis(N, points, derivative)
        for derivative in (0, 1, 2, 3)
    )
    mass = (Q * weights) @ Q.T
    stiffness = (Q2 * weights) @ Q2.T
    return points, weights, Q, Q1, Q2, Q3, mass, stiffness


def _as_banded(
    matrix: np.ndarray,
    lower: int = HALF_BANDWIDTH,
    upper: int = HALF_BANDWIDTH,
) -> np.ndarray:
    """Convert a square matrix to SciPy's general banded representation."""

    n = matrix.shape[0]
    scale = max(1.0, float(np.max(np.abs(matrix))))
    rows, cols = np.indices(matrix.shape)
    outside = (rows - cols > lower) | (cols - rows > upper)
    if np.max(np.abs(matrix[outside]), initial=0.0) > 5.0e-12 * scale:
        raise ValueError("assembled matrix has entries outside the expected band")
    banded = np.zeros((lower + upper + 1, n))
    for column in range(n):
        first = max(0, column - upper)
        last = min(n, column + lower + 1)
        row_indices = np.arange(first, last)
        banded[upper + row_indices - column, column] = matrix[row_indices, column]
    return banded


def banded_solve(matrix: np.ndarray, right_hand_side: np.ndarray) -> np.ndarray:
    return solve_banded(
        (HALF_BANDWIDTH, HALF_BANDWIDTH),
        _as_banded(matrix),
        right_hand_side,
        check_finite=False,
    )


# -------------------------------------------------------------------- solve
def initial_coefficients(N: int, values: np.ndarray | None = None) -> np.ndarray:
    points, weights, Q, _, _, _, mass, _ = discretize(N)
    if values is None:
        values = profile_derivative(points, 0)
    return banded_solve(mass, (Q * weights) @ np.asarray(values))


def physical_energy(
    coefficients: np.ndarray,
    gamma: float,
    mass: np.ndarray,
    stiffness: np.ndarray,
) -> float:
    return float(
        gamma
        * (
            coefficients @ mass @ coefficients
            + coefficients @ stiffness @ coefficients / gamma**4
        )
    )


def step(
    problem: dict[str, object],
    space: tuple[np.ndarray, ...],
    coefficients: np.ndarray,
    midpoint: float,
    dt: float,
    source: object | None,
) -> np.ndarray:
    """Advance one Rubin--Graves/Crank--Nicolson step."""

    points, weights, Q, Q1, Q2, Q3, mass, stiffness = space
    Qw = Q * weights
    gamma = float(problem["gam"](midpoint))
    gamma_p = float(problem["gamp"](midpoint))
    transport = problem["ah"](points, midpoint)
    time_matrix = mass + stiffness / gamma**4

    linear = -(Q * weights * transport) @ Q1.T / gamma
    linear += -(4.0 * gamma_p / gamma**5) * ((Q2 * weights) @ Q2.T)
    linear += -(1.0 / gamma**5) * (
        (Q1 * weights * (2.0 * gamma_p)) @ Q3.T
    )
    linear += -(1.0 / gamma**5) * ((Q2 * weights * transport) @ Q3.T)
    linear += Qw @ Q1.T / gamma

    values = coefficients @ Q
    first_derivative = coefficients @ Q1
    rubin_graves = Qw @ (
        Q * first_derivative + Q1 * values
    ).T / gamma

    left = time_matrix + 0.5 * dt * linear + dt * rubin_graves
    right = (time_matrix - 0.5 * dt * linear) @ coefficients
    if source is not None:
        right += dt * (Qw @ source(points, midpoint))
    return banded_solve(left, right)


def evolve(
    kind: str,
    N: int,
    nsteps: int,
    T: float = 1.0,
    *,
    manufactured_source: bool = True,
    record_energy: bool = False,
    snapshot_steps: set[int] | None = None,
) -> dict[str, object]:
    """Compute a solution and optionally retain energy and coefficient snapshots."""

    problem = build(kind, T)
    space = discretize(N)
    points, _, _, _, _, _, mass, stiffness = space
    initial_values = (
        problem["v"](points, 0.0)
        if manufactured_source
        else profile_derivative(points, 0)
    )
    coefficients = initial_coefficients(N, initial_values)
    source = problem["f"] if manufactured_source else None
    dt = T / nsteps

    energy_history: list[tuple[float, float]] = []
    if record_energy:
        gamma0 = float(problem["gam"](0.0))
        energy_history.append(
            (0.0, physical_energy(coefficients, gamma0, mass, stiffness))
        )

    snapshots: dict[int, np.ndarray] = {}
    if snapshot_steps is not None and 0 in snapshot_steps:
        snapshots[0] = coefficients.copy()

    for index in range(nsteps):
        midpoint = (index + 0.5) * dt
        coefficients = step(problem, space, coefficients, midpoint, dt, source)
        level = index + 1
        if record_energy:
            time = level * dt
            gamma = float(problem["gam"](time))
            energy_history.append(
                (time, physical_energy(coefficients, gamma, mass, stiffness))
            )
        if snapshot_steps is not None and level in snapshot_steps:
            snapshots[level] = coefficients.copy()

    return {
        "coefficients": coefficients,
        "problem": problem,
        "space": space,
        "energy": np.asarray(energy_history),
        "snapshots": snapshots,
    }


def run(kind: str, N: int, nsteps: int, T: float = 1.0) -> tuple[float, float]:
    """Manufactured-solution L2 and energy-norm errors at final time."""

    result = evolve(kind, N, nsteps, T, manufactured_source=True)
    coefficients = result["coefficients"]
    problem = result["problem"]
    points, weights, Q, _, Q2, _, _, _ = result["space"]
    gamma = float(problem["gam"](T))
    error = problem["v"](points, T) - coefficients @ Q
    second_error = problem["v2"](points, T) - coefficients @ Q2
    l2_error = np.sqrt(np.sum(weights * error**2))
    energy_error = np.sqrt(
        np.sum(weights * error**2)
        + np.sum(weights * second_error**2) / gamma**4
    )
    return float(l2_error), float(energy_error)


def energy_history(
    kind: str,
    N: int = 32,
    nsteps: int = 400,
    T: float = 1.0,
) -> np.ndarray:
    """Physical energy for the unforced problem, including t=0."""

    return evolve(
        kind,
        N,
        nsteps,
        T,
        manufactured_source=False,
        record_energy=True,
    )["energy"]


def energy_balance_residuals(
    kind: str = "H1",
    N: int = 32,
    nsteps: int = 400,
    T: float = 1.0,
) -> np.ndarray:
    """Midpoint residual of the semidiscrete physical-energy identity."""

    problem = build(kind, T)
    space = discretize(N)
    points, _, _, _, _, _, mass, stiffness = space
    boundary_second = evaluate_basis(N, np.array([0.0, 1.0]), 2)
    coefficients = initial_coefficients(N, profile_derivative(points, 0))
    dt = T / nsteps
    residuals = []

    for index in range(nsteps):
        time = index * dt
        midpoint = time + 0.5 * dt
        next_time = time + dt
        old = coefficients
        coefficients = step(problem, space, old, midpoint, dt, source=None)
        gamma_mid = float(problem["gam"](midpoint))
        midpoint_coefficients = 0.5 * (old + coefficients)
        traces = midpoint_coefficients @ boundary_second
        predicted_rate = -(
            float(problem["ap"](midpoint)) * traces[0] ** 2
            - float(problem["bp"](midpoint)) * traces[1] ** 2
        ) / gamma_mid**4
        observed_rate = (
            physical_energy(
                coefficients,
                float(problem["gam"](next_time)),
                mass,
                stiffness,
            )
            - physical_energy(
                old,
                float(problem["gam"](time)),
                mass,
                stiffness,
            )
        ) / dt
        residuals.append(observed_rate - predicted_rate)
    return np.asarray(residuals)


# -------------------------------------------------------------- printed tables
def print_table(title: str, rows: list[tuple[int, float, float]], key: str = "N") -> None:
    print(f"\n{title}")
    print(f"{key:>8} {'||e||_L2':>13} {'ord':>6} {'||e||_E':>13} {'ord':>6}")
    for index, (parameter, l2_error, energy_error) in enumerate(rows):
        if index == 0:
            print(
                f"{parameter:8d} {l2_error:13.4e} {'--':>6} "
                f"{energy_error:13.4e} {'--':>6}"
            )
            continue
        previous, previous_l2, previous_energy = rows[index - 1]
        denominator = np.log(float(parameter) / float(previous))
        print(
            f"{parameter:8d} {l2_error:13.4e} "
            f"{np.log(previous_l2 / l2_error) / denominator:6.2f} "
            f"{energy_error:13.4e} "
            f"{np.log(previous_energy / energy_error) / denominator:6.2f}"
        )


def spatial_suite(nsteps: int = 2000) -> None:
    for kind in ("H1", "H2", "H3"):
        rows = []
        for N in (8, 12, 16, 24, 32):
            l2_error, energy_error = run(kind, N, nsteps)
            rows.append((N, l2_error, energy_error))
        print_table(
            f"Spatial convergence, {kind}, dt=1/{nsteps}",
            rows,
        )


def temporal_suite() -> None:
    rows = []
    for nsteps in (10, 20, 40, 80, 160):
        l2_error, energy_error = run("H1", 40, nsteps)
        rows.append((nsteps, l2_error, energy_error))
    print_table("Temporal convergence, H1, N=40", rows, key="steps")


def temporal_reference_suite(reference_steps: int = 10240) -> None:
    reference = evolve("H1", 40, reference_steps)["coefficients"]
    _, _, _, _, _, _, mass, stiffness = discretize(40)
    gamma = float(build("H1")["gam"](1.0))
    energy_matrix = mass + stiffness / gamma**4
    previous_error = None
    print(f"\nSame-mesh temporal error; reference has {reference_steps} steps")
    print(f"{'steps':>8} {'error':>13} {'order':>8}")
    for nsteps in (10, 20, 40, 80, 160, 320):
        coefficients = evolve("H1", 40, nsteps)["coefficients"]
        difference = coefficients - reference
        error = float(np.sqrt(difference @ energy_matrix @ difference))
        order = "--" if previous_error is None else f"{np.log2(previous_error / error):.4f}"
        print(f"{nsteps:8d} {error:13.6e} {order:>8}")
        previous_error = error


def energy_suite() -> None:
    sample_steps = np.array([0, 100, 200, 300, 400])
    print("\nFree-problem physical energy; N=32, 400 steps")
    for kind in ("H1", "H2", "H3"):
        history = energy_history(kind)
        sampled = history[sample_steps]
        max_positive_increase = max(
            0.0,
            float(np.max(np.diff(history[:, 1]))),
        )
        values = "  ".join(
            f"t={time:.2f}:{energy:.6f}" for time, energy in sampled
        )
        print(f"{kind}: {values}  max positive increase={max_positive_increase:.6e}")


def balance_suite() -> None:
    print("\nFully discrete residual of the semidiscrete energy identity")
    print(f"{'steps':>8} {'max residual':>16} {'rms residual':>16}")
    for nsteps in (200, 400, 800):
        residuals = energy_balance_residuals(nsteps=nsteps)
        print(
            f"{nsteps:8d} {np.max(np.abs(residuals)):16.6e} "
            f"{np.sqrt(np.mean(residuals**2)):16.6e}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=("spatial", "temporal", "temporal-reference", "energy", "balance", "all"),
        default="all",
    )
    parser.add_argument(
        "--spatial-steps",
        type=int,
        default=2000,
        help="number of time steps in the spatial-convergence experiments",
    )
    args = parser.parse_args()
    if args.suite in ("spatial", "all"):
        spatial_suite(args.spatial_steps)
    if args.suite in ("temporal", "all"):
        temporal_suite()
    if args.suite == "temporal-reference":
        temporal_reference_suite()
    if args.suite in ("energy", "all"):
        energy_suite()
    if args.suite in ("balance", "all"):
        balance_suite()


if __name__ == "__main__":
    main()

"""
volterra_pj.py
==============
Core module for the product-perturbed Jungck framework applied to a
nonlinear Volterra coincidence problem with regime switching.

Model
-----
Image-space operator:
    (F_b y)(t) = b * H(||y||_inf - 1) + lambda * int_0^t y(s) ds

Coincidence in state variables:
    Psi(u(t)) = b * H(||Psi(u)||_inf - 1) + lambda * int_0^t Psi(u(s)) ds

with Psi(r) = r + eta * r^3.

Two explicit coincidence branches:
    y_0(t) = 0       (zero branch)
    y_b(t) = b * exp(lambda * t)   (high branch)

Reference
---------
D. Ariza-Ruiz, "Product-perturbed Jungck iteration and certified correction
for nonlinear Volterra coincidence problems", Applied Mathematics and
Computation (submitted).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


# ============================================================
# Model parameters
# ============================================================

@dataclass
class ModelParams:
    """Parameters of the Volterra coincidence model."""
    lam: float = 1.0 / 3.0   # Contraction rate lambda (= alpha)
    eta: float = 1.0          # Coefficient in Psi(r) = r + eta*r^3
    b: float = 2.0            # Regime-switching constant
    n_grid: int = 500         # Number of grid points on [0, 1]

    @property
    def R(self) -> float:
        """Radius of the invariant ball: R = b / (1 - lambda)."""
        return self.b / (1.0 - self.lam)

    @property
    def A(self) -> float:
        """Product-perturbation constant: A = b / ((b-1)(1-lambda))."""
        return self.b / ((self.b - 1.0) * (1.0 - self.lam))

    @property
    def branch_threshold(self) -> float:
        """Sufficient residual threshold for unique branch ID: (1-alpha)^2/(2A)."""
        return (1.0 - self.lam) ** 2 / (2.0 * self.A)

    @property
    def separation_lower_bound(self) -> float:
        """Theoretical lower bound for branch separation: (1-alpha)/A."""
        return (1.0 - self.lam) / self.A


# ============================================================
# Grid and quadrature
# ============================================================

def make_grid(n_grid: int) -> np.ndarray:
    """Uniform grid on [0, 1]."""
    return np.linspace(0.0, 1.0, n_grid)


def cumulative_trapezoid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Cumulative trapezoidal rule: I(t_k) = int_0^{t_k} values(s) ds."""
    n = len(grid)
    out = np.zeros(n, dtype=float)
    for k in range(1, n):
        h = grid[k] - grid[k - 1]
        out[k] = out[k - 1] + 0.5 * h * (values[k] + values[k - 1])
    return out


# ============================================================
# Nonlinear transform Psi and its inverse
# ============================================================

def psi(u: np.ndarray, eta: float) -> np.ndarray:
    """Psi(u) = u + eta * u^3 (vectorized)."""
    return u + eta * u ** 3


def psi_scalar(x: float, eta: float) -> float:
    """Psi(x) = x + eta * x^3 (scalar)."""
    return x + eta * x ** 3


def psi_prime_scalar(x: float, eta: float) -> float:
    """Psi'(x) = 1 + 3 * eta * x^2 (scalar)."""
    return 1.0 + 3.0 * eta * x ** 2


def psi_inverse_scalar(
    y: float, eta: float, tol: float = 1e-14, max_iter: int = 200
) -> float:
    """Newton solve of x + eta*x^3 = y. Unique solution for eta > 0."""
    if abs(y) <= 1.0:
        x = y
    else:
        x = np.sign(y) * (abs(y) / max(eta, 1e-12)) ** (1.0 / 3.0)
    for _ in range(max_iter):
        fx = psi_scalar(x, eta) - y
        dfx = psi_prime_scalar(x, eta)
        x_new = x - fx / dfx
        if abs(x_new - x) < tol:
            return float(x_new)
        x = x_new
    return float(x)


def psi_inverse_vector(y: np.ndarray, eta: float) -> np.ndarray:
    """Componentwise Psi^{-1}."""
    return np.array([psi_inverse_scalar(v, eta) for v in y], dtype=float)


# ============================================================
# Image-space operator F_b
# ============================================================

def F_b(y: np.ndarray, grid: np.ndarray, lam: float, b: float) -> np.ndarray:
    """
    Image-space operator with Heaviside regime switching:
        (F_b y)(t) = b * H(||y||_inf - 1) + lam * int_0^t y(s) ds.
    """
    y_norm = np.max(np.abs(y))
    integral = cumulative_trapezoid(y, grid)
    if y_norm <= 1.0:
        return lam * integral
    return b + lam * integral


# ============================================================
# Exact branches
# ============================================================

def exact_high_branch_y(grid: np.ndarray, lam: float, b: float) -> np.ndarray:
    """Exact high branch in image variable: y_b(t) = b * exp(lam * t)."""
    return b * np.exp(lam * grid)


def exact_zero_branch_y(grid: np.ndarray) -> np.ndarray:
    """Exact zero branch in image variable: y_0(t) = 0."""
    return np.zeros_like(grid)


def exact_high_branch_u(
    grid: np.ndarray, lam: float, b: float, eta: float
) -> np.ndarray:
    """Exact high branch in state variable: u_b = Psi^{-1}(y_b)."""
    return psi_inverse_vector(exact_high_branch_y(grid, lam, b), eta)


# ============================================================
# Norms and residuals
# ============================================================

def sup_norm(v: np.ndarray) -> float:
    """Supremum norm."""
    return float(np.max(np.abs(v)))


def residual_y(
    y: np.ndarray, grid: np.ndarray, lam: float, b: float
) -> float:
    """Coincidence residual in image variable: ||y - F_b(y)||_inf."""
    return sup_norm(y - F_b(y, grid, lam, b))


# ============================================================
# Picard-Jungck solver
# ============================================================

@dataclass
class IterationResult:
    """Result of a Picard-Jungck iteration run."""
    branch_label: str
    n_iters: int
    initial_y: np.ndarray
    final_y: np.ndarray
    final_u: np.ndarray
    residuals: List[float]
    cert_image_bounds: List[float]
    err_y_to_target: List[float]
    cpu_time_seconds: float


def detect_closest_branch(
    y: np.ndarray, y_zero: np.ndarray, y_high: np.ndarray
) -> str:
    """Determine which exact branch is closest in sup norm."""
    return "zero" if sup_norm(y - y_zero) <= sup_norm(y - y_high) else "high"


def picard_jungck_solve(
    y0: np.ndarray,
    grid: np.ndarray,
    lam: float,
    b: float,
    eta: float,
    max_iter: int = 200,
    tol_residual: float = 1e-12,
) -> IterationResult:
    """
    Picard-Jungck iteration in image variable: y_{n+1} = F_b(y_n).

    Parameters
    ----------
    y0 : initial image profile
    grid : uniform grid on [0, 1]
    lam : contraction rate (= alpha)
    b : regime-switching constant
    eta : coefficient in Psi
    max_iter : maximum number of iterations
    tol_residual : stopping tolerance on the residual

    Returns
    -------
    IterationResult with full history of residuals, certificates, and errors.
    """
    y_zero = exact_zero_branch_y(grid)
    y_high = exact_high_branch_y(grid, lam, b)

    residual0 = residual_y(y0, grid, lam, b)
    residuals = [residual0]
    cert_bounds = [residual0 / (1.0 - lam)]

    branch = detect_closest_branch(y0, y_zero, y_high)
    y_target = y_high if branch == "high" else y_zero
    err_list = [sup_norm(y0 - y_target)]

    t_start = time.perf_counter()
    y = y0.copy()
    n_iters = 0
    for it in range(1, max_iter + 1):
        y_new = F_b(y, grid, lam, b)
        res = residual_y(y_new, grid, lam, b)
        residuals.append(res)
        cert_bounds.append((lam ** it / (1.0 - lam)) * residual0)

        if it == 1:
            branch = detect_closest_branch(y_new, y_zero, y_high)
            y_target = y_high if branch == "high" else y_zero
            err_list[0] = sup_norm(y0 - y_target)

        err_list.append(sup_norm(y_new - y_target))
        y = y_new
        n_iters = it
        if res <= tol_residual:
            break
    t_end = time.perf_counter()

    return IterationResult(
        branch_label=branch,
        n_iters=n_iters,
        initial_y=y0.copy(),
        final_y=y,
        final_u=psi_inverse_vector(y, eta),
        residuals=residuals,
        cert_image_bounds=cert_bounds,
        err_y_to_target=err_list,
        cpu_time_seconds=t_end - t_start,
    )


# ============================================================
# Classical solvers for comparison
# ============================================================

def newton_volterra_solve(
    u0: np.ndarray,
    grid: np.ndarray,
    lam: float,
    b: float,
    eta: float,
    max_iter: int = 50,
    tol: float = 1e-12,
) -> Tuple[int, float, float, np.ndarray]:
    """
    Simplified Newton iteration in state-space variables.

    Returns (n_iters, final_residual, cpu_time, final_u).
    """
    def G(u):
        y = psi(u, eta)
        return y - F_b(y, grid, lam, b)

    t_start = time.perf_counter()
    u = u0.copy()
    n_iters = 0
    for it in range(1, max_iter + 1):
        Gu = G(u)
        res_norm = sup_norm(Gu)
        n_iters = it
        if res_norm <= tol:
            break
        psi_p = 1.0 + 3.0 * eta * u ** 2
        u = u - Gu / np.maximum(psi_p, 1e-10)
    t_end = time.perf_counter()

    y_final = psi(u, eta)
    final_res = residual_y(y_final, grid, lam, b)
    return n_iters, final_res, t_end - t_start, u


# ============================================================
# Initializer library
# ============================================================

def generate_initializers(
    grid: np.ndarray, lam: float, b: float, eta: float
) -> dict:
    """Generate the suite of test initializers used in the paper."""
    y_high = exact_high_branch_y(grid, lam, b)
    return {
        "low_const": 0.2 * np.ones_like(grid),
        "low_sin": 0.5 * np.sin(np.pi * grid),
        "high_const": 1.5 * np.ones_like(grid),
        "high_shift": y_high - 0.15,
        "mixed_1": np.where(grid < 0.5, 0.5, 1.4),
        "mixed_2": 0.8 + 0.9 * grid,
        "exact_zero": exact_zero_branch_y(grid).copy(),
        "exact_high": y_high.copy(),
    }

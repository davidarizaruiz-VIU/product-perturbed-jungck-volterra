#!/usr/bin/env python3
"""
run_experiments.py
==================
Reproduce all numerical experiments and figures from Section 7 of:

    D. Ariza-Ruiz, "Product-perturbed Jungck iteration and certified
    correction for nonlinear Volterra coincidence problems",
    Applied Mathematics and Computation (submitted).

Usage
-----
    python run_experiments.py [--outdir results] [--seed 42]

The script produces CSV tables and PNG figures in the output directory.
All experiments run without external datasets or GPU resources.

Dependencies: numpy, matplotlib, pandas (see requirements.txt).
Optional: scikit-learn (for the AI-initializer experiment, Figures 9--12).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from volterra_pj import (
    ModelParams,
    make_grid,
    psi,
    psi_inverse_vector,
    exact_high_branch_y,
    exact_high_branch_u,
    exact_zero_branch_y,
    sup_norm,
    residual_y,
    picard_jungck_solve,
    newton_volterra_solve,
    generate_initializers,
    F_b,
)

# Optional AI model
try:
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ============================================================
# Color palette (uniform across all figures)
# ============================================================
C_RED    = "#D62728"
C_BLUE   = "#0000FF"
C_GREEN  = "#2CA02C"
C_BLACK  = "#000000"
C_PINK   = "#E377C2"
C_PURPLE = "#9467BD"
C_ORANGE = "#FF9300"


# ============================================================
# Plotting utilities
# ============================================================

def save_image_paths_plot(hist, grid, params, outdir, tag, with_inset=False):
    """
    Save image-space trajectory plot (initial y0, final y_n, exact branches).

    Parameters
    ----------
    with_inset : bool
        If True, add a wide zoom inset near y=0 (used for the low_const
        initializer, Figure 2 in the paper).
    """
    y_zero = exact_zero_branch_y(grid)
    y_high = exact_high_branch_y(grid, params.lam, params.b)

    figsize = (10, 6) if with_inset else (7, 4.2)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(grid, hist.initial_y, color=C_RED, linewidth=1.8,
            label=r"initial $y_0$")
    ax.plot(grid, hist.final_y, color=C_BLUE, linewidth=1.8,
            label=f"final $y_{{{hist.n_iters}}}$")
    ax.plot(grid, y_zero, "--", color=C_GREEN, linewidth=1.8,
            label="zero branch")
    ax.plot(grid, y_high, "--", color=C_BLACK, linewidth=1.8,
            label="high branch")
    ax.set_xlabel("$t$", fontsize=13)
    ax.set_ylabel("$y(t)$", fontsize=13)
    ax.set_title(f"Image iterates: {tag}", fontsize=14)
    ax.legend(fontsize=11, loc="center right")

    if with_inset:
        ax.set_ylim(-0.15, 2.95)
        ax.set_xlim(-0.02, 1.02)
        axins = ax.inset_axes([0.08, 0.30, 0.52, 0.30])
        axins.plot(grid, hist.initial_y, color=C_RED, linewidth=1.5)
        axins.plot(grid, hist.final_y, color=C_BLUE, linewidth=1.5)
        axins.plot(grid, y_zero, "--", color=C_GREEN, linewidth=2.5)
        axins.set_ylim(-0.03, 0.25)
        axins.set_xlim(0.0, 1.0)
        axins.set_title("Zoom near $y=0$", fontsize=10)
        axins.tick_params(labelsize=8)
        axins.set_facecolor("white")
        ax.indicate_inset_zoom(axins, edgecolor="0.3", linewidth=0.8,
                               linestyle="--", alpha=0.8)

    plt.tight_layout() if not with_inset else None
    plt.savefig(outdir / f"{tag}_image_paths.png", dpi=200,
                bbox_inches="tight")
    plt.close()


def save_residuals_plot(hist, outdir, tag):
    """
    Save residual / certified bound / true error plot with markers.
    """
    iters = np.arange(len(hist.residuals))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogy(iters, np.maximum(hist.residuals, 1e-16),
                "o-", color=C_BLUE, label="residual",
                markersize=6, linewidth=1.5)
    ax.semilogy(iters, np.maximum(hist.cert_image_bounds, 1e-16),
                "s-", color=C_RED, label="certified image bound",
                markersize=6, linewidth=1.5)
    ax.semilogy(iters, np.maximum(hist.err_y_to_target, 1e-16),
                "^-", color=C_GREEN, label="true error to branch",
                markersize=6, linewidth=1.5)
    ax.set_xlabel("iteration $n$", fontsize=12)
    ax.set_ylabel("magnitude (log scale)", fontsize=12)
    ax.set_title(f"Residual and certification: {tag}")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / f"{tag}_residuals.png", dpi=200)
    plt.close()


def save_branch_map(df, outpath):
    """Bar chart of selected branch by initializer (Figure 1)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(df))
    colors = [C_BLUE if s == "zero" else C_RED for s in df["selected_branch"]]
    ax.bar(x, [0 if s == "zero" else 1 for s in df["selected_branch"]],
           color=colors, width=0.6)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["zero", "high"])
    ax.set_xticks(x)
    ax.set_xticklabels(df["initializer"], rotation=45, ha="right")
    ax.set_title("Branch selection by initializer")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def save_ai_branch_plot(grid, b_val, y_pred, y_corr, y_exact, outpath):
    """
    Two-panel AI branch plot (Figures 10--12):
    top panel = profiles, bottom panel = pointwise error.
    Error panel uses different colors from the profile panel.
    """
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7, 6.5),
        gridspec_kw={"height_ratios": [2, 1]},
    )

    # Top panel: profiles
    ax1.plot(grid, y_pred, color=C_BLUE, linewidth=1.0,
             label="AI initializer", alpha=0.85)
    ax1.plot(grid, y_corr, color=C_RED, linewidth=1.5,
             label="corrected")
    ax1.plot(grid, y_exact, "--", color=C_GREEN, linewidth=1.5,
             label="exact high branch")
    ax1.set_ylabel("$y(t)$", fontsize=12)
    ax1.set_title(f"AI + Picard–Jungck correction, $b={b_val:.3f}$")
    ax1.legend(fontsize=10)
    ax1.set_xticklabels([])

    # Bottom panel: pointwise errors (different colors)
    err_ai = np.abs(y_pred - y_exact)
    err_corr = np.abs(y_corr - y_exact)
    ax2.semilogy(grid, np.maximum(err_ai, 1e-17),
                 color=C_PURPLE, linewidth=1.5,
                 label=r"$|y_{\mathrm{AI}} - y_b|$")
    ax2.semilogy(grid, np.maximum(err_corr, 1e-17),
                 color=C_ORANGE, linewidth=1.5,
                 label=r"$|y_{\mathrm{corr}} - y_b|$")
    ax2.set_xlabel("$t$", fontsize=12)
    ax2.set_ylabel("pointwise error (log)", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


# ============================================================
# Experiment 1: Branch selection (Figures 1--5, Table 1)
# ============================================================

def experiment_branch_selection(params, outdir):
    """
    Run Picard-Jungck from all initializers.
    Generate Figures 1--5 and branch_selection.csv (Table 1).
    """
    print("\n=== Experiment 1: Branch Selection ===")
    grid = make_grid(params.n_grid)
    initials = generate_initializers(grid, params.lam, params.b, params.eta)
    y_high = exact_high_branch_y(grid, params.lam, params.b)
    u_high = exact_high_branch_u(grid, params.lam, params.b, params.eta)

    rows = []
    for name, y0 in initials.items():
        res = picard_jungck_solve(y0, grid, params.lam, params.b, params.eta)
        if res.branch_label == "high":
            final_state_err = sup_norm(res.final_u - u_high)
        else:
            final_state_err = sup_norm(res.final_u)
        rows.append({
            "initializer": name,
            "selected_branch": res.branch_label,
            "n_iters": res.n_iters,
            "initial_residual": res.residuals[0],
            "final_residual": res.residuals[-1],
            "final_state_error": final_state_err,
            "cpu_s": res.cpu_time_seconds,
        })

        # Only generate figures for the two initializers shown in the paper
        if name == "low_const":
            save_image_paths_plot(res, grid, params, outdir, tag="branch_low_const",
                                 with_inset=True)    # Figure 2
            save_residuals_plot(res, outdir, tag="branch_low_const")   # Figure 4
        elif name == "high_const":
            save_image_paths_plot(res, grid, params, outdir, tag="branch_high_const",
                                 with_inset=False)   # Figure 3
            save_residuals_plot(res, outdir, tag="branch_high_const")  # Figure 5

    df = pd.DataFrame(rows).sort_values(
        by=["selected_branch", "initializer"]
    ).reset_index(drop=True)
    df.to_csv(outdir / "branch_selection.csv", index=False)
    save_branch_map(df, outdir / "branch_map.png")   # Figure 1
    print(df.to_string(index=False))
    return df


# ============================================================
# Experiment 2: Noise robustness (Figure 6)
# ============================================================

def experiment_noise_robustness(params, outdir, seed=42):
    print("\n=== Experiment 2: Noise Robustness ===")
    grid = make_grid(params.n_grid)
    y_high = exact_high_branch_y(grid, params.lam, params.b)

    noise_levels = [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 2e-1, 5e-1]
    n_trials = 20
    rng = np.random.default_rng(seed)

    rows = []
    for sigma in noise_levels:
        trial_iters, trial_branch, trial_res, trial_err = [], [], [], []
        for _ in range(n_trials):
            noise = sigma * rng.standard_normal(len(grid))
            y0 = y_high + noise
            res = picard_jungck_solve(y0, grid, params.lam, params.b, params.eta)
            trial_iters.append(res.n_iters)
            trial_branch.append(res.branch_label)
            trial_res.append(res.residuals[-1])
            trial_err.append(res.err_y_to_target[-1])

        n_high = sum(1 for br in trial_branch if br == "high")
        rows.append({
            "noise_sigma": sigma,
            "pct_high_branch": 100.0 * n_high / n_trials,
            "mean_iters": np.mean(trial_iters),
            "max_iters": int(np.max(trial_iters)),
            "mean_final_residual": np.mean(trial_res),
            "mean_final_error": np.mean(trial_err),
        })

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "noise_robustness.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    sigmas_pos = [r["noise_sigma"] for r in rows if r["noise_sigma"] > 0]
    pct_high = [r["pct_high_branch"] for r in rows if r["noise_sigma"] > 0]
    mean_it = [r["mean_iters"] for r in rows if r["noise_sigma"] > 0]

    ax1.semilogx(sigmas_pos, pct_high, "o-", linewidth=2, color=C_BLUE)
    ax1.set_xlabel(r"Noise level $\sigma$", fontsize=12)
    ax1.set_ylabel("High branch recovery (%)", fontsize=12)
    ax1.set_ylim(-5, 105)
    ax1.set_title("Branch recovery under noise")
    ax1.grid(True, alpha=0.3)

    ax2.semilogx(sigmas_pos, mean_it, "s-", linewidth=2, color=C_RED)
    ax2.set_xlabel(r"Noise level $\sigma$", fontsize=12)
    ax2.set_ylabel("Mean iterations", fontsize=12)
    ax2.set_title("Correction effort under noise")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outdir / "noise_robustness.png", dpi=200)
    plt.close()
    print(df.to_string(index=False))
    return df


# ============================================================
# Experiment 3: Classical solver comparison (Table only)
# ============================================================

def experiment_classical_comparison(params, outdir):
    print("\n=== Experiment 3: Classical Solver Comparison ===")
    grid = make_grid(params.n_grid)
    y_high = exact_high_branch_y(grid, params.lam, params.b)

    y0_high = 1.5 * np.ones_like(grid)
    u0_high = psi_inverse_vector(y0_high, params.eta)

    rows = []

    # Picard-Jungck
    pj = picard_jungck_solve(y0_high, grid, params.lam, params.b, params.eta)
    rows.append({
        "method": "Picard-Jungck (image)",
        "iterations": pj.n_iters,
        "final_residual": pj.residuals[-1],
        "error_y": sup_norm(pj.final_y - y_high),
        "cpu_s": pj.cpu_time_seconds,
        "certified": True,
    })

    # Classical Picard
    t0 = time.perf_counter()
    y = y0_high.copy()
    for it in range(1, 501):
        y_new = F_b(y, grid, params.lam, params.b)
        if sup_norm(y_new - y) <= 1e-12:
            break
        y = y_new
    t1 = time.perf_counter()
    rows.append({
        "method": "Classical Picard (image)",
        "iterations": it,
        "final_residual": residual_y(y, grid, params.lam, params.b),
        "error_y": sup_norm(y - y_high),
        "cpu_s": t1 - t0,
        "certified": False,
    })

    # Newton (state space)
    nit, nres, ncpu, nu = newton_volterra_solve(
        u0_high, grid, params.lam, params.b, params.eta
    )
    y_newt = psi(nu, params.eta)
    rows.append({
        "method": "Newton (state space)",
        "iterations": nit,
        "final_residual": nres,
        "error_y": sup_norm(y_newt - y_high),
        "cpu_s": ncpu,
        "certified": False,
    })

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "classical_comparison.csv", index=False)
    print(df.to_string(index=False))
    return df


# ============================================================
# Experiment 4: Branch separation (Figure 7)
# ============================================================

def experiment_branch_separation(params, outdir):
    print("\n=== Experiment 4: Branch Separation ===")
    b_values = np.linspace(1.1, 4.0, 30)
    rows = []
    for bv in b_values:
        grid = make_grid(params.n_grid)
        A = bv / ((bv - 1.0) * (1.0 - params.lam))
        y_high = exact_high_branch_y(grid, params.lam, bv)
        y_zero = exact_zero_branch_y(grid)

        rows.append({
            "b": bv,
            "A": A,
            "theoretical_separation": (1.0 - params.lam) / A,
            "actual_separation": sup_norm(y_high - y_zero),
            "branch_id_threshold": (1.0 - params.lam) ** 2 / (2.0 * A),
        })

    df = pd.DataFrame(rows)
    df["ratio"] = df["actual_separation"] / df["theoretical_separation"]
    df.to_csv(outdir / "branch_separation.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(df["b"], df["actual_separation"], "o-", color=C_BLUE,
             label=r"$\|y_b - y_0\|_\infty$ (actual)", linewidth=2)
    ax1.plot(df["b"], df["theoretical_separation"], "s--", color=C_RED,
             label=r"$(1-\alpha)/A$ (bound)", linewidth=2)
    ax1.set_xlabel("$b$", fontsize=12)
    ax1.set_ylabel("Branch separation", fontsize=12)
    ax1.set_title("Branch separation: actual vs theoretical bound")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.plot(df["b"], df["ratio"], "D-", color=C_GREEN, linewidth=2)
    ax2.set_xlabel("$b$", fontsize=12)
    ax2.set_ylabel("Ratio actual / bound", fontsize=12)
    ax2.set_title("Sharpness of the separation bound")
    ax2.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outdir / "branch_separation.png", dpi=200)
    plt.close()
    print(df.to_string(index=False))
    return df


# ============================================================
# Experiment 5: Parameter variation (Figure 8)
# ============================================================

def experiment_parameter_variation(params, outdir):
    print("\n=== Experiment 5: Parameter Variation ===")
    b_values = np.array([1.1, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0, 10.0])
    grid = make_grid(params.n_grid)

    rows = []
    for bv in b_values:
        A = bv / ((bv - 1.0) * (1.0 - params.lam))
        threshold = (1.0 - params.lam) ** 2 / (2.0 * A)
        sep_bound = (1.0 - params.lam) / A

        y0 = 1.5 * np.ones_like(grid)
        res = picard_jungck_solve(y0, grid, params.lam, bv, params.eta)

        y_high = exact_high_branch_y(grid, params.lam, bv)
        actual_sep = sup_norm(y_high - exact_zero_branch_y(grid))

        rows.append({
            "b": bv,
            "A": A,
            "R": bv / (1.0 - params.lam),
            "branch_threshold": threshold,
            "separation_bound": sep_bound,
            "actual_separation": actual_sep,
            "PJ_iters": res.n_iters,
            "PJ_final_residual": res.residuals[-1],
            "PJ_branch": res.branch_label,
        })

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "parameter_variation.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].plot(df["b"], df["A"], "o-", linewidth=2, color=C_BLUE)
    axes[0, 0].set_xlabel("$b$"); axes[0, 0].set_ylabel("$A$")
    axes[0, 0].set_title(r"Perturbation constant $A = b/((b{-}1)(1{-}\lambda))$")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].semilogy(df["b"], df["branch_threshold"], "s-",
                        linewidth=2, color=C_RED)
    axes[0, 1].set_xlabel("$b$"); axes[0, 1].set_ylabel("Threshold")
    axes[0, 1].set_title(r"Branch-ID threshold $(1{-}\alpha)^2/(2A)$")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(df["b"], df["actual_separation"], "o-",
                    label="actual", linewidth=2, color=C_BLUE)
    axes[1, 0].plot(df["b"], df["separation_bound"], "s--",
                    label="bound", linewidth=2, color=C_RED)
    axes[1, 0].set_xlabel("$b$"); axes[1, 0].set_ylabel("Separation")
    axes[1, 0].set_title("Branch separation vs $b$")
    axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(df["b"], df["PJ_iters"], "D-", linewidth=2, color=C_GREEN)
    axes[1, 1].set_xlabel("$b$"); axes[1, 1].set_ylabel("Iterations")
    axes[1, 1].set_title("PJ iterations vs $b$")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outdir / "parameter_variation.png", dpi=200)
    plt.close()
    print(df.to_string(index=False))
    return df


# ============================================================
# Experiment 6: AI-assisted initialization (Figures 9--12, Table 2)
# ============================================================

def experiment_ai_initializer(params, outdir):
    print("\n=== Experiment 6: AI-Assisted Initialization ===")
    if not SKLEARN_AVAILABLE:
        print("[SKIPPED] scikit-learn not installed.")
        print("  Install with: pip install scikit-learn")
        print("  Then re-run to reproduce Figures 9--12 and Table 2.")
        return None

    grid = make_grid(params.n_grid)
    b_train = np.linspace(1.2, 2.8, 30)
    X_tr = b_train.reshape(-1, 1)
    Y_tr = np.vstack([
        exact_high_branch_u(grid, params.lam, bv, params.eta)
        for bv in b_train
    ])

    t0 = time.perf_counter()
    model = Pipeline([
        ("xscaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(64, 64), activation="relu",
            solver="adam", alpha=1e-6, learning_rate_init=1e-3,
            max_iter=4000, random_state=42,
        ))
    ])
    model.fit(X_tr, Y_tr)
    train_time = time.perf_counter() - t0
    print(f"  MLP training time: {train_time:.4f} s")

    b_test = np.linspace(1.2, 2.8, 9)
    # Subset for individual two-panel plots (Figures 10--12)
    b_plot = {1.2, 2.0, 2.8}

    rows = []
    for bv in b_test:
        u_pred = model.predict(np.array([[bv]]))[0]
        y_pred = psi(u_pred, params.eta)
        y_exact = exact_high_branch_y(grid, params.lam, bv)

        init_res = residual_y(y_pred, grid, params.lam, bv)
        init_cert = init_res / (1.0 - params.lam)
        init_err = sup_norm(y_pred - y_exact)

        res = picard_jungck_solve(y_pred, grid, params.lam, bv, params.eta)
        final_err = sup_norm(res.final_y - y_exact)

        A = bv / ((bv - 1.0) * (1.0 - params.lam))
        threshold = (1.0 - params.lam) ** 2 / (2.0 * A)

        rows.append({
            "b": bv,
            "initial_residual": init_res,
            "image_certificate": init_cert,
            "initial_error_y": init_err,
            "correction_iters": res.n_iters,
            "final_residual": res.residuals[-1],
            "final_error_y": final_err,
            "branch_threshold": threshold,
            "unique_certified": init_res < threshold,
        })

        # Two-panel plot for selected b values (Figures 10--12)
        if round(bv, 1) in b_plot:
            save_ai_branch_plot(
                grid, bv, y_pred, res.final_y, y_exact,
                outdir / f"ai_branch_b_{bv:.3f}.png",
            )

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "ai_initializer.csv", index=False)

    # Summary plot (Figure 9)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogy(df["b"], np.maximum(df["initial_error_y"], 1e-16),
                "o-", color=C_BLUE, label="AI error", linewidth=1.5)
    ax.semilogy(df["b"], np.maximum(df["image_certificate"], 1e-16),
                "s--", color=C_RED, label="certificate", linewidth=1.5)
    ax.semilogy(df["b"], np.maximum(df["final_error_y"], 1e-16),
                "D:", color=C_GREEN, label="corrected error", linewidth=1.5)
    ax.set_xlabel("$b$", fontsize=12)
    ax.set_ylabel("error / certificate", fontsize=12)
    ax.set_title("AI initializer: error reduction by PJ correction")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "ai_summary.png", dpi=200)
    plt.close()

    print(df.to_string(index=False))
    return df


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Reproduce numerical experiments for the product-perturbed "
                    "Jungck Volterra paper."
    )
    parser.add_argument("--outdir", default="results",
                        help="Output directory (default: results)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--n-grid", type=int, default=500,
                        help="Grid points (default: 500)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    params = ModelParams(
        lam=1.0 / 3.0, eta=1.0, b=2.0, n_grid=args.n_grid
    )
    with open(outdir / "model_params.json", "w") as f:
        json.dump(asdict(params), f, indent=2)

    print(f"Parameters: lam={params.lam:.4f}, eta={params.eta}, "
          f"b={params.b}, n_grid={params.n_grid}")
    print(f"Derived: R={params.R:.2f}, A={params.A:.2f}, "
          f"threshold={params.branch_threshold:.6f}")
    print(f"Output: {outdir.resolve()}")
    print(f"Seed: {args.seed}")

    experiment_branch_selection(params, outdir)
    experiment_noise_robustness(params, outdir, seed=args.seed)
    experiment_classical_comparison(params, outdir)
    experiment_branch_separation(params, outdir)
    experiment_parameter_variation(params, outdir)
    experiment_ai_initializer(params, outdir)

    print(f"\nAll results saved in: {outdir.resolve()}")


if __name__ == "__main__":
    main()

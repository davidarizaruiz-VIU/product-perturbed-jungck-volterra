# Product-Perturbed Jungck Iteration: Numerical Experiments

This repository contains the code to reproduce all numerical experiments from Section 7 of:

> D. Ariza-Ruiz, *Product-perturbed Jungck iteration and certified correction for nonlinear Volterra coincidence problems*, Applied Mathematics and Computation (submitted).

## Model

The experiments concern a nonlinear Volterra integral equation with regime switching, formulated as a coincidence problem between two mappings. The image-space operator is

$$
(F_b y)(t) = b \, H(\|y\|_\infty - 1) + \lambda \int_0^t y(s)\,ds,
$$

where $H$ is the Heaviside step function, $\lambda \in [0,1)$, and $b > 1$. The coincidence problem in state variables reads

$$
u(t) + \eta \, u(t)^3 = b \, H(\|u + \eta u^3\|_\infty - 1) + \lambda \int_0^t (u(s) + \eta \, u(s)^3)\,ds.
$$

## Experiments

The script `run_experiments.py` reproduces the following experiments:

1. **Branch selection** (Table 1, Figures 1--4): Eight initializers demonstrating how the Picard--Jungck correction selects the zero or high coincidence branch.
2. **Noise robustness** (Table 3, Figure 5): Gaussian noise perturbation of the high-branch initializer at increasing amplitudes, showing 100% branch recovery up to $\sigma = 0.5$.
3. **Classical solver comparison** (Table 4): Picard--Jungck vs classical Picard vs simplified Newton, showing comparable iteration counts but different certification capabilities.
4. **Branch separation** (Table 5, Figure 6): Numerical verification of the theoretical separation bound $(1-\alpha)/A$ from Theorem 3.8.
5. **Parameter variation** (Table 6, Figure 7): Dependence of the perturbation constant $A$, the branch-identification threshold, and iteration counts on the parameter $b$.
6. **AI-assisted initialization** (Table 2, Figures 8--11): Neural network initializer corrected by Picard--Jungck iteration *(requires scikit-learn)*.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run all experiments (output goes to results/)
python run_experiments.py

# Custom output directory and grid resolution
python run_experiments.py --outdir my_results --n-grid 1000 --seed 42
```

## Repository Structure

```
├── volterra_pj.py       # Core module: model, solver, utilities
├── run_experiments.py    # Main script: all experiments from Section 7
├── requirements.txt      # Python dependencies
├── LICENSE               # MIT License
└── results/              # Generated output (CSV tables + PNG figures)
```

## Requirements

- Python >= 3.9
- numpy >= 1.22
- matplotlib >= 3.5
- pandas >= 1.4
- scikit-learn >= 1.0 *(required for Experiment 6: AI initializer — Table 2, Figures 8–11)*

## Output

All CSV files and PNG figures are saved to the `results/` directory (or the directory specified with `--outdir`). The CSV files contain the raw data for all tables in the paper. The PNG figures correspond to the figures in Section 7.

## Reproducibility

All experiments are deterministic given a fixed random seed (default: 42). The default parameter configuration is $\lambda = 1/3$, $\eta = 1$, $b = 2$, with 500 grid points on $[0,1]$.

## License

MIT License. See [LICENSE](LICENSE) for details.

## Citation

If you use this code, please cite:

```bibtex
@article{ArizaRuiz2026PPJ,
  author  = {Ariza-Ruiz, David},
  title   = {Product-perturbed {J}ungck iteration and certified correction
             for nonlinear {V}olterra coincidence problems},
  journal = {Applied Mathematics and Computation},
  year    = {2026},
  note    = {Submitted}
}
```

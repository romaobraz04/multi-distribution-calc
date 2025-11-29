# SciPy Distribution Calculator

Interactive desktop GUI (Tkinter + Matplotlib + SciPy) to explore a curated set of common probability distributions, compute values, and visualize shaded probability regions.

## Features
- Distributions: Normal (μ, σ² and standard), Exponential (rate λ, scale β), Gamma, Binomial, Bernoulli, two Geometrics, Negative Binomial, Poisson, Uniform, Chi-square, F, Student t, Weibull, Lognormal.
- Computes PDF/PMF, CDF, SF, inverse CDF (PPF), requested probability (under/above/between), mean, variance, and support.
- Plots PDF/PMF and CDF with shading for probability queries and markers for evaluation points.
- Set-notation supports for discrete distributions (e.g., `{k in Z : 0 <= k <= 10}`).

## Quickstart
```bash
python -m venv .venv
.\.venv\Scripts\activate   # Windows
pip install -r requirements.txt
python app.py
```

## How to use
1) Pick a distribution from the dropdown.  
2) Fill in the distribution parameters (labels show the parametrization used).  
3) Set the evaluation `x` (orange marker) and `q` for inverse CDF.  
4) Choose a probability mode (under, above, between) and its threshold(s); shaded blue on the PDF/PMF, red marker(s) on the CDF.  
5) Click **Compute** to update numeric results and plots.

## Project layout
- `app.py` — entry point.
- `dist_calc/gui.py` — Tkinter UI, plotting, and computation.
- `dist_calc/distributions/` — per-distribution specs and builders.

## Notes
- Requires a desktop environment (Tkinter window).  
- SciPy/NumPy/Matplotlib must be installed (see `requirements.txt`).  
- For discrete “between” probabilities, bounds are treated inclusively using CDF differences.

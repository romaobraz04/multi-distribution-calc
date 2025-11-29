from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np
import scipy.stats as stats
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .distributions import load_distributions
from .distributions.base import DistributionSpec


PROB_MODES = {
    "under": "P(X ≤ threshold)",
    "above": "P(X ≥ threshold)",
    "between": "P(a ≤ X ≤ b)",
}


def format_number(val: float | None) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "n/a"
    magnitude = abs(val)
    if magnitude >= 1e6 or (0 < magnitude < 1e-4):
        return f"{val:.3e}"
    return f"{val:.6f}"


def format_support(support: tuple[float, float], is_continuous: bool) -> str:
    lo, hi = support

    def fmt_end(v: float) -> str:
        if math.isinf(v):
            return "-inf" if v < 0 else "inf"
        return format_number(v)

    if is_continuous:
        return f"[{fmt_end(lo)}, {fmt_end(hi)}]"

    lo_i = math.ceil(lo)
    hi_i = math.floor(hi)

    if math.isinf(lo) and math.isinf(hi):
        return "{k in Z}"
    if math.isinf(lo):
        return f"{{k in Z : k <= {hi_i}}}"
    if math.isinf(hi):
        return f"{{k in Z : k >= {lo_i}}}"

    if hi_i >= lo_i and (hi_i - lo_i) <= 8:
        return "{" + ", ".join(str(k) for k in range(lo_i, hi_i + 1)) + "}"
    return f"{{k in Z : {lo_i} <= k <= {hi_i}}}"


def distribution_range(dist, args: list[float], kwargs: dict, is_continuous: bool) -> tuple[float, float]:
    lo, hi = None, None
    try:
        lo = float(dist.ppf(0.001, *args, **kwargs))
        hi = float(dist.ppf(0.999, *args, **kwargs))
    except Exception:
        pass
    if lo is None or hi is None or not np.isfinite([lo, hi]).all() or lo == hi:
        try:
            lo, hi = dist.support(*args, **kwargs)
            lo, hi = float(lo), float(hi)
        except Exception:
            lo, hi = None, None
    if lo is None or hi is None or not np.isfinite([lo, hi]).all() or lo == hi:
        try:
            mean, var = dist.stats(*args, moments="mv", **kwargs)
            mean = float(mean)
            std = float(np.sqrt(var))
            lo, hi = mean - 4 * std, mean + 4 * std
        except Exception:
            pass
    if lo is None or hi is None or not np.isfinite([lo, hi]).all() or lo == hi:
        lo, hi = (-5.0, 5.0) if is_continuous else (0.0, 20.0)
    span = hi - lo
    max_span = 200.0 if is_continuous else 400.0
    if span > max_span:
        mid = (hi + lo) / 2.0
        lo, hi = mid - max_span / 2.0, mid + max_span / 2.0
    return lo, hi


class DistributionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SciPy Distribution Calculator")

        self.specs = load_distributions()
        self.spec_by_key = {spec.key: spec for spec in self.specs}

        self.dist_display_var = tk.StringVar(value=self.specs[0].display)
        self.dist_var = tk.StringVar(value=self.specs[0].key)
        self.prob_mode_var = tk.StringVar(value=PROB_MODES["under"])
        self.eval_x_var = tk.StringVar(value="0.0")
        self.prob_value_var = tk.StringVar(value="0.0")
        self.prob_lower_var = tk.StringVar(value="0.0")
        self.prob_upper_var = tk.StringVar(value="1.0")
        self.q_var = tk.StringVar(value="0.95")
        self.status_var = tk.StringVar(value="Select parameters and press Compute.")

        self.param_entries: list[tuple[str, ttk.Entry]] = []

        self._build_layout()
        self._render_param_inputs()

    def _build_layout(self) -> None:
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(1, weight=1)

        # Left controls
        controls = ttk.Frame(main)
        controls.grid(row=0, column=0, sticky="ns")

        dist_frame = ttk.LabelFrame(controls, text="Distribution")
        dist_frame.grid(row=0, column=0, sticky="we", pady=(0, 8))
        dist_frame.columnconfigure(0, weight=1)
        self.dist_selector = ttk.Combobox(
            dist_frame,
            textvariable=self.dist_display_var,
            values=[spec.display for spec in self.specs],
            state="readonly",
        )
        self.dist_selector.grid(row=0, column=0, sticky="we", padx=6, pady=6)
        self.dist_selector.current(0)
        self.dist_selector.bind("<<ComboboxSelected>>", lambda *_: self._on_dist_change())

        self.param_frame = ttk.LabelFrame(controls, text="Parameters")
        self.param_frame.grid(row=1, column=0, sticky="we", pady=(0, 8))

        eval_frame = ttk.LabelFrame(controls, text="Evaluation")
        eval_frame.grid(row=2, column=0, sticky="we")
        for i in range(2):
            eval_frame.columnconfigure(i, weight=1)

        ttk.Label(eval_frame, text="x (for PDF/PMF, CDF, SF):").grid(
            row=0, column=0, sticky="w", padx=6, pady=(6, 2)
        )
        ttk.Entry(eval_frame, textvariable=self.eval_x_var, width=12).grid(
            row=0, column=1, sticky="e", padx=6, pady=(6, 2)
        )

        ttk.Label(eval_frame, text="q (for inverse CDF):").grid(
            row=1, column=0, sticky="w", padx=6, pady=2
        )
        ttk.Entry(eval_frame, textvariable=self.q_var, width=12).grid(
            row=1, column=1, sticky="e", padx=6, pady=2
        )

        prob_frame = ttk.LabelFrame(controls, text="Probability mode")
        prob_frame.grid(row=3, column=0, sticky="we", pady=(8, 0))
        prob_frame.columnconfigure(1, weight=1)

        ttk.Label(prob_frame, text="Mode:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        mode_box = ttk.Combobox(
            prob_frame,
            textvariable=self.prob_mode_var,
            values=list(PROB_MODES.values()),
            state="readonly",
        )
        mode_box.grid(row=0, column=1, sticky="we", padx=6, pady=4)
        mode_box.bind("<<ComboboxSelected>>", lambda *_: self._render_probability_inputs())
        # Store actual keys in same order to map display back
        self._prob_display_to_key = {v: k for k, v in PROB_MODES.items()}
        self.prob_mode_var.set(PROB_MODES["under"])

        self.prob_inputs_frame = ttk.Frame(prob_frame)
        self.prob_inputs_frame.grid(row=1, column=0, columnspan=2, sticky="we", padx=6, pady=(0, 6))
        self._render_probability_inputs()

        ttk.Button(controls, text="Compute", command=self.compute, width=16).grid(
            row=4, column=0, pady=(10, 0)
        )

        # Right results + plots
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        self._build_results(right)
        self._build_plot(right)

        status = ttk.Label(main, textvariable=self.status_var, foreground="firebrick")
        status.grid(row=1, column=0, columnspan=2, sticky="we", pady=(8, 0))

    def _render_probability_inputs(self) -> None:
        for child in self.prob_inputs_frame.winfo_children():
            child.destroy()
        mode_key = self._prob_display_to_key[self.prob_mode_var.get()]
        if mode_key == "between":
            ttk.Label(self.prob_inputs_frame, text="Lower a:").grid(
                row=0, column=0, sticky="w", pady=2
            )
            ttk.Entry(self.prob_inputs_frame, textvariable=self.prob_lower_var, width=10).grid(
                row=0, column=1, sticky="e", pady=2
            )
            ttk.Label(self.prob_inputs_frame, text="Upper b:").grid(
                row=1, column=0, sticky="w", pady=2
            )
            ttk.Entry(self.prob_inputs_frame, textvariable=self.prob_upper_var, width=10).grid(
                row=1, column=1, sticky="e", pady=2
            )
        else:
            label = "Threshold t (≤):" if mode_key == "under" else "Threshold t (≥):"
            ttk.Label(self.prob_inputs_frame, text=label).grid(
                row=0, column=0, sticky="w", pady=2
            )
            ttk.Entry(self.prob_inputs_frame, textvariable=self.prob_value_var, width=12).grid(
                row=0, column=1, sticky="e", pady=2
            )

    def _build_results(self, parent: ttk.Frame) -> None:
        res = ttk.LabelFrame(parent, text="Values")
        res.grid(row=0, column=0, sticky="we")
        for i in range(2):
            res.columnconfigure(i, weight=1)

        self.pdf_var = tk.StringVar()
        self.cdf_var = tk.StringVar()
        self.sf_var = tk.StringVar()
        self.ppf_var = tk.StringVar()
        self.prob_var = tk.StringVar()
        self.mean_var = tk.StringVar()
        self.var_var = tk.StringVar()
        self.support_var = tk.StringVar()

        labels = [
            ("PDF / PMF at eval x", self.pdf_var),
            ("CDF at eval x", self.cdf_var),
            ("SF at eval x (1-CDF)", self.sf_var),
            ("PPF at q", self.ppf_var),
            ("Probability (mode)", self.prob_var),
            ("Mean", self.mean_var),
            ("Variance", self.var_var),
            ("Support", self.support_var),
        ]

        for idx, (label, var) in enumerate(labels):
            ttk.Label(res, text=f"{label}:").grid(
                row=idx, column=0, sticky="w", padx=6, pady=2
            )
            ttk.Label(res, textvariable=var).grid(
                row=idx, column=1, sticky="w", padx=6, pady=2
            )

    def _build_plot(self, parent: ttk.Frame) -> None:
        plot_frame = ttk.LabelFrame(parent, text="Curves")
        plot_frame.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)

        self.figure = Figure(figsize=(7, 5), dpi=100)
        self.ax_pdf = self.figure.add_subplot(211)
        self.ax_cdf = self.figure.add_subplot(212)
        self.figure.tight_layout(pad=2.0)

        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

    def _on_dist_change(self) -> None:
        # Map display name back to key
        idx = self.dist_selector.current()
        self.dist_var.set(self.specs[idx].key)
        self._render_param_inputs()

    def _render_param_inputs(self) -> None:
        for child in self.param_frame.winfo_children():
            child.destroy()
        self.param_entries.clear()

        spec = self._current_spec()
        if spec.note:
            ttk.Label(self.param_frame, text=spec.note, foreground="gray").grid(
                row=0, column=0, columnspan=2, sticky="w", padx=6, pady=2
            )
            start_row = 1
        else:
            start_row = 0

        if not spec.parameters:
            ttk.Label(self.param_frame, text="No parameters").grid(
                row=start_row, column=0, padx=6, pady=4, sticky="w"
            )
            return

        for idx, param in enumerate(spec.parameters):
            ttk.Label(self.param_frame, text=f"{param.label}:").grid(
                row=start_row + idx, column=0, sticky="w", padx=6, pady=2
            )
            entry = ttk.Entry(self.param_frame, width=14)
            entry.insert(0, str(param.default))
            entry.grid(row=start_row + idx, column=1, padx=6, pady=2)
            self.param_entries.append((param.name, entry))

    def _current_spec(self) -> DistributionSpec:
        key = self.dist_var.get()
        # dist_var holds key; if display selected, dist_var already reset in _on_dist_change
        return self.spec_by_key[key]

    def compute(self) -> None:
        spec = self._current_spec()
        try:
            values = {name: float(entry.get()) for name, entry in self.param_entries}
        except ValueError as exc:
            self.status_var.set(f"Parameter error: {exc}")
            return

        try:
            x_val = float(self.eval_x_var.get())
        except ValueError:
            self.status_var.set("Evaluation x must be numeric.")
            return

        try:
            q_val = float(self.q_var.get())
        except ValueError:
            self.status_var.set("q must be numeric.")
            return

        mode_key = self._prob_display_to_key[self.prob_mode_var.get()]
        try:
            if mode_key == "between":
                a = float(self.prob_lower_var.get())
                b = float(self.prob_upper_var.get())
                if b < a:
                    self.status_var.set("For between, upper bound must be ≥ lower bound.")
                    return
                prob_inputs = (a, b)
            else:
                t = float(self.prob_value_var.get())
                prob_inputs = (t,)
        except ValueError:
            self.status_var.set("Probability bounds must be numeric.")
            return

        try:
            dist, args, kwargs = spec.builder(values)
        except Exception as exc:
            self.status_var.set(f"Parameter setup failed: {exc}")
            return

        try:
            with np.errstate(all="ignore"):
                pdf_func = dist.pdf if spec.is_continuous else dist.pmf
                pdf_val = pdf_func(x_val, *args, **kwargs)
                cdf_val = dist.cdf(x_val, *args, **kwargs)
                sf_val = dist.sf(x_val, *args, **kwargs)
                ppf_val = dist.ppf(q_val, *args, **kwargs)
                mean_val, var_val = dist.stats(*args, moments="mv", **kwargs)
                support = dist.support(*args, **kwargs)
                prob_val, prob_region = self._compute_probability(
                    dist, args, kwargs, spec.is_continuous, mode_key, prob_inputs
                )
        except Exception as exc:
            self.status_var.set(f"Computation failed: {exc}")
            return

        self.pdf_var.set(format_number(pdf_val))
        self.cdf_var.set(format_number(cdf_val))
        self.sf_var.set(format_number(sf_val))
        self.ppf_var.set(format_number(ppf_val))
        self.prob_var.set(format_number(prob_val))
        self.mean_var.set(format_number(mean_val))
        self.var_var.set(format_number(var_val))
        self.support_var.set(format_support((float(support[0]), float(support[1])), spec.is_continuous))

        self._update_plot(
            dist,
            args,
            kwargs,
            spec.is_continuous,
            prob_region=prob_region,
            prob_mode_key=mode_key,
            eval_x=x_val,
        )
        self.status_var.set("Updated.")

    def _compute_probability(
        self,
        dist,
        args: list[float],
        kwargs: dict,
        is_continuous: bool,
        mode_key: str,
        inputs: tuple[float, ...],
    ) -> tuple[float, tuple[float, float]]:
        if mode_key == "under":
            x = inputs[0]
            prob = dist.cdf(x, *args, **kwargs)
            return prob, (float("-inf"), x)
        if mode_key == "above":
            x = inputs[0]
            prob = dist.sf(x, *args, **kwargs)
            return prob, (x, float("inf"))
        # between
        a, b = inputs
        if is_continuous:
            prob = dist.cdf(b, *args, **kwargs) - dist.cdf(a, *args, **kwargs)
        else:
            lower = math.ceil(a)
            upper = math.floor(b)
            if upper < lower:
                prob = 0.0
            else:
                prob = dist.cdf(upper, *args, **kwargs) - dist.cdf(lower - 1, *args, **kwargs)
        return prob, (a, b)

    def _update_plot(
        self,
        dist,
        args: list[float],
        kwargs: dict,
        is_continuous: bool,
        prob_region: tuple[float, float],
        prob_mode_key: str,
        eval_x: float,
    ) -> None:
        lo, hi = distribution_range(dist, args, kwargs, is_continuous)
        if not np.isfinite(lo):
            lo = -10
        if not np.isfinite(hi):
            hi = 10

        self.ax_pdf.clear()
        self.ax_cdf.clear()

        if is_continuous:
            xs = np.linspace(lo, hi, 500)
            with np.errstate(all="ignore"):
                ys_pdf = dist.pdf(xs, *args, **kwargs)
                ys_cdf = dist.cdf(xs, *args, **kwargs)
            self.ax_pdf.plot(xs, ys_pdf, label="PDF")
            self._shade_continuous(self.ax_pdf, xs, ys_pdf, prob_region, color="tab:blue")
            self._draw_eval_marker_pdf(self.ax_pdf, eval_x)
            self.ax_cdf.plot(xs, ys_cdf, label="CDF", color="tab:green")
            self._draw_cdf_lines(
                self.ax_cdf, xs, ys_cdf, prob_region, prob_mode_key, is_continuous=True, color="tab:red"
            )
            self._draw_eval_marker_cdf(self.ax_cdf, eval_x)
            self.ax_pdf.set_ylabel("PDF")
        else:
            xs = np.arange(math.floor(lo), math.ceil(hi) + 1)
            with np.errstate(all="ignore"):
                ys_pmf = dist.pmf(xs, *args, **kwargs)
                ys_cdf = dist.cdf(xs, *args, **kwargs)
            self._plot_discrete(self.ax_pdf, xs, ys_pmf, prob_region, eval_x)
            self.ax_pdf.set_ylabel("PMF")
            self.ax_cdf.step(xs, ys_cdf, where="post", color="tab:green")
            self._draw_cdf_lines(
                self.ax_cdf, xs, ys_cdf, prob_region, prob_mode_key, is_continuous=False, color="tab:red"
            )
            self._draw_eval_marker_cdf(self.ax_cdf, eval_x)

        self.ax_pdf.set_title(f"{self._current_spec().display}")
        self.ax_pdf.grid(True, alpha=0.25)
        self.ax_cdf.set_ylabel("CDF")
        self.ax_cdf.set_xlabel("x")
        self.ax_cdf.grid(True, alpha=0.25)

        self.figure.tight_layout(pad=2.0)
        self.canvas.draw_idle()

    def _shade_continuous(
        self, ax, xs, ys, region: tuple[float, float], color: str, alpha: float = 0.25
    ) -> None:
        lo, hi = region
        if math.isinf(lo):
            mask = xs <= hi
        elif math.isinf(hi):
            mask = xs >= lo
        else:
            mask = (xs >= lo) & (xs <= hi)
        ax.fill_between(xs, ys, where=mask, alpha=alpha, color=color)

    def _plot_discrete(
        self,
        ax,
        xs,
        pmf,
        prob_region: tuple[float, float],
        eval_x: float,
    ) -> None:
        lo_p, hi_p = prob_region
        colors = []
        for x in xs:
            if x >= lo_p and x <= hi_p:
                colors.append("tab:blue")
            elif x == round(eval_x):
                colors.append("orange")
            else:
                colors.append("lightgray")
        ax.bar(xs, pmf, color=colors, width=0.9, edgecolor="black", linewidth=0.3)

    def _draw_cdf_lines(
        self,
        ax,
        xs,
        ys,
        region: tuple[float, float],
        mode_key: str,
        is_continuous: bool,
        color: str,
    ) -> None:
        lo, hi = region
        if mode_key in ("under", "above"):
            x = hi if mode_key == "under" else lo
            ax.axvline(x, color=color, linestyle="--", alpha=0.7)
        else:
            ax.axvline(lo, color=color, linestyle="--", alpha=0.7)
            ax.axvline(hi, color=color, linestyle="--", alpha=0.7)

    def _draw_eval_marker_pdf(self, ax, eval_x: float) -> None:
        ax.axvline(eval_x, color="orange", linestyle=":", alpha=0.9)

    def _draw_eval_marker_cdf(self, ax, eval_x: float) -> None:
        ax.axvline(eval_x, color="orange", linestyle=":", alpha=0.9)


def main() -> None:
    root = tk.Tk()
    app = DistributionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

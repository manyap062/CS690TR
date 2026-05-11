#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


from _common import SRC_ROOT
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from personalization.config import METHOD_COLORS, METHOD_LABELS, METHOD_STYLES


def ensure_summary(output_root, preset, methods, out_dir):
    """
    Execute the summarize_results.py script to aggregate and summarize experimental results.
    
    This function acts as a subprocess wrapper that invokes the results summarization script
    with the specified configuration. It constructs and runs a command-line call to process
    results from multiple experimental methods and generate consolidated summary outputs.
    
    Args:
        output_root: Root directory containing the raw experimental output data
        preset: Name of the experiment preset/configuration to summarize
        methods: List of method names whose results should be included in the summary
        out_dir: Destination directory where the generated summary files will be saved
    
    Raises:
        subprocess.CalledProcessError: If the summarization script fails to execute successfully
    """
    script = Path(__file__).resolve().parent / "summarize_results.py"
    cmd = [sys.executable, str(script), "--experiment_preset", preset,
           "--methods", ",".join(methods), "--output_root", output_root,
           "--out_dir", str(out_dir)]
    subprocess.run(cmd, check=True)


def plot_feedback(summary, fig_dir):
    """
    Generate and save a line plot showing how model performance varies with feedback budget.
    
    Creates a visualization comparing multiple methods' macro-F1 scores across different
    feedback budget values (K). Each method is plotted as a separate line with error bands
    representing standard error across subjects. The plot uses predefined color schemes and
    line styles from METHOD_COLORS, METHOD_LABELS, and METHOD_STYLES dictionaries.
    
    Args:
        summary: DataFrame containing columns ['method', 'K', 'mean', 'se'] where:
                 - method: identifier for each experimental method
                 - K: feedback budget (x-axis values)
                 - mean: average macro-F1 score across subjects
                 - se: standard error of the macro-F1 score
        fig_dir: Path object specifying the directory where the plot will be saved
    
    Returns:
        None. Saves the plot as 'feedback_curve_macro_f1.png' in fig_dir.
        If summary is empty, returns immediately without creating a plot.
    
    Output:
        PNG file at fig_dir/feedback_curve_macro_f1.png with 220 DPI resolution
    """
    import matplotlib.pyplot as plt
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for method, g in summary.groupby("method"):
        g = g.sort_values("K")
        label = METHOD_LABELS.get(method, method)
        color = METHOD_COLORS.get(method)
        style = METHOD_STYLES.get(method, "-")
        ax.plot(g["K"], g["mean"], marker="o", linestyle=style, color=color, label=label)
        ax.fill_between(g["K"], g["mean"] - g["se"], g["mean"] + g["se"], color=color, alpha=0.15)
    ax.set_xlabel("Feedback budget K")
    ax.set_ylabel("Macro-F1 (subject mean +/- 1 SE)")
    ax.set_title("Performance vs feedback budget")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "feedback_curve_macro_f1.png", dpi=220)
    plt.close(fig)


def plot_delta(delta_summary, fig_dir):
    """
    Generate and save a line plot showing performance improvements relative to baseline (B0).
    
    Creates a visualization comparing methods' performance gains over the baseline method B0
    across different feedback budgets. Each method's delta (difference from B0) is plotted
    with error bands, and a horizontal line at y=0 marks the baseline performance level.
    The B0 method itself is excluded from the plot since its delta would always be zero.
    
    Args:
        delta_summary: DataFrame containing columns ['method', 'K', 'mean', 'se'] where:
                       - method: identifier for each experimental method
                       - K: feedback budget (x-axis values)
                       - mean: average improvement in macro-F1 relative to B0
                       - se: standard error of the delta metric
        fig_dir: Path object specifying the directory where the plot will be saved
    
    Returns:
        None. Saves the plot as 'delta_vs_B0.png' in fig_dir.
        If delta_summary is empty or contains only B0, returns without creating a plot.
    
    Output:
        PNG file at fig_dir/delta_vs_B0.png with 220 DPI resolution showing personalization
        gains with shaded confidence intervals (mean ± 1 SE)
    """
    import matplotlib.pyplot as plt
    if delta_summary.empty:
        return
    ds = delta_summary[delta_summary["method"] != "B0"].copy()
    if ds.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for method, g in ds.groupby("method"):
        g = g.sort_values("K")
        color = METHOD_COLORS.get(method)
        ax.plot(g["K"], g["mean"], marker="o", color=color, label=METHOD_LABELS.get(method, method))
        ax.fill_between(g["K"], g["mean"] - g["se"], g["mean"] + g["se"], color=color, alpha=0.15)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Feedback budget K")
    ax.set_ylabel("Delta macro-F1 vs B0")
    ax.set_title("Personalization gain relative to B0")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "delta_vs_B0.png", dpi=220)
    plt.close(fig)


def plot_variance(psub, fig_dir):
    """
    Generate and save a line plot showing inter-subject variability in model performance.
    
    Creates a visualization displaying how much performance varies across different subjects
    for each method at different feedback budgets. The standard deviation across subjects is
    computed from their averaged macro-F1 scores (averaged over random seeds), providing
    insight into whether methods produce consistent results across the population or show
    high individual variability.
    
    Args:
        psub: DataFrame containing columns ['method', 'K', 'macro_f1_mean_seeds'] where:
              - method: identifier for each experimental method
              - K: feedback budget
              - macro_f1_mean_seeds: macro-F1 score for a subject (averaged across random seeds)
              Each row represents one subject's performance for a given method and K value.
        fig_dir: Path object specifying the directory where the plot will be saved
    
    Returns:
        None. Saves the plot as 'variance_curve_subject_std.png' in fig_dir.
        If psub is empty, returns immediately without creating a plot.
    
    Output:
        PNG file at fig_dir/variance_curve_subject_std.png with 220 DPI resolution showing
        how consistently each method performs across different subjects
    """
    import matplotlib.pyplot as plt
    if psub.empty:
        return
    var = (psub.groupby(["method", "K"])["macro_f1_mean_seeds"].std().reset_index(name="subject_std"))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for method, g in var.groupby("method"):
        g = g.sort_values("K")
        ax.plot(g["K"], g["subject_std"], marker="o", color=METHOD_COLORS.get(method), label=METHOD_LABELS.get(method, method))
    ax.set_xlabel("Feedback budget K")
    ax.set_ylabel("Across-subject std. dev. of macro-F1")
    ax.set_title("Subject variability vs feedback budget")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "variance_curve_subject_std.png", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Make report plots from BioPM personalization summaries.")
    ap.add_argument("--experiment_preset", default="main_contiguous_perclass")
    ap.add_argument("--methods", default="B0,M2,M3,M4,M5,M6")
    ap.add_argument("--output_root", default=os.environ.get("BIOPM_OUTPUT_ROOT", "."))
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    import pandas as pd
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    out_dir = Path(args.out_dir or (Path(args.output_root).expanduser() / "outputs" / args.experiment_preset / "report"))
    ensure_summary(args.output_root, args.experiment_preset, methods, out_dir)
    tables = out_dir / "tables"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(tables / "metrics_summary.csv") if (tables / "metrics_summary.csv").exists() else pd.DataFrame()
    delta_summary = pd.read_csv(tables / "personalization_gain_summary.csv") if (tables / "personalization_gain_summary.csv").exists() else pd.DataFrame()
    psub = pd.read_csv(tables / "per_subject_metrics.csv") if (tables / "per_subject_metrics.csv").exists() else pd.DataFrame()
    plot_feedback(summary, fig_dir)
    plot_delta(delta_summary, fig_dir)
    plot_variance(psub, fig_dir)
    print("Saved report-ready plots to", fig_dir)


if __name__ == "__main__":
    main()

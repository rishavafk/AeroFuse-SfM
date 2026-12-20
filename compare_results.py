#!/usr/bin/env python3
# ============================================================
# compare_results.py
# Generate comparison plots and analysis from experiment results.
# Run AFTER run_experiment.py completes.
#
# Usage: python compare_results.py
# ============================================================

import json
import sys
from pathlib import Path

import config

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for servers
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    _MPL_OK = True
except ImportError:
    _MPL_OK = False
    print("matplotlib not installed — skipping plots")


def load_results() -> dict:
    if not config.RESULTS_JSON.exists():
        print(f"Results not found: {config.RESULTS_JSON}")
        print("Run `python run_experiment.py` first.")
        sys.exit(1)
    with open(config.RESULTS_JSON) as f:
        return json.load(f)


def plot_comparison(results: dict):
    if not _MPL_OK:
        return

    baseline = results.get("baseline", {})
    proposed = results.get("proposed", {})

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("UAV SfM Pipeline: Baseline vs Proposed", fontsize=16, fontweight="bold")

    style = {
        "baseline": {"color": "#4C72B0", "label": "Baseline (SIFT+COLMAP)"},
        "proposed": {"color": "#DD8452", "label": "Proposed (SP+LG+Depth)"},
    }

    # ── Plot 1: Images ────────────────────────────────────────────
    ax = axes[0, 0]
    keys = ["num_input_images", "num_selected_images", "num_registered_images"]
    labels = ["Input", "Selected\n(proposed)", "Registered"]

    b_vals = [baseline.get(k, 0) for k in keys]
    p_vals = [proposed.get(k, 0) for k in keys]
    # Baseline has no "selected" — use input
    b_vals[1] = b_vals[0]

    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, b_vals, w, color=style["baseline"]["color"], label="Baseline", alpha=0.85)
    ax.bar(x + w/2, p_vals, w, color=style["proposed"]["color"], label="Proposed", alpha=0.85)
    ax.set_title("Image Counts")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    _add_value_labels(ax)

    # ── Plot 2: 3D Points ─────────────────────────────────────────
    ax = axes[0, 1]
    b_pts = baseline.get("num_3d_points", 0) or 0
    p_pts = proposed.get("num_3d_points", 0) or 0
    bars = ax.bar(
        ["Baseline", "Proposed"], [b_pts, p_pts],
        color=[style["baseline"]["color"], style["proposed"]["color"]],
        alpha=0.85, width=0.5
    )
    ax.set_title("Number of 3D Points")
    ax.set_ylabel("Count")
    _add_value_labels(ax)

    # ── Plot 3: Reprojection Error ────────────────────────────────
    ax = axes[0, 2]
    b_err = baseline.get("mean_reprojection_error", 0) or 0
    p_err = proposed.get("mean_reprojection_error", 0) or 0
    bars = ax.bar(
        ["Baseline", "Proposed"], [b_err, p_err],
        color=[style["baseline"]["color"], style["proposed"]["color"]],
        alpha=0.85, width=0.5
    )
    ax.set_title("Mean Reprojection Error (px)")
    ax.set_ylabel("Pixels (lower is better)")
    _add_value_labels(ax, fmt=".4f")
    # Add annotation: is proposed better?
    if b_err > 0 and p_err > 0:
        improvement = (b_err - p_err) / b_err * 100
        color = "green" if improvement > 0 else "red"
        sign = "+" if improvement < 0 else "-"
        ax.text(0.5, 0.95, f"{sign}{abs(improvement):.1f}% {'better' if improvement > 0 else 'worse'}",
                ha="center", va="top", transform=ax.transAxes,
                color=color, fontweight="bold", fontsize=11)

    # ── Plot 4: Registration Rate ─────────────────────────────────
    ax = axes[1, 0]
    b_rate = (baseline.get("registration_rate", 0) or 0) * 100
    p_rate = (proposed.get("registration_rate", 0) or 0) * 100
    bars = ax.bar(
        ["Baseline", "Proposed"], [b_rate, p_rate],
        color=[style["baseline"]["color"], style["proposed"]["color"]],
        alpha=0.85, width=0.5
    )
    ax.set_title("Registration Rate (%)")
    ax.set_ylabel("% of input images registered")
    ax.set_ylim(0, 110)
    _add_value_labels(ax, fmt=".1f", suffix="%")

    # ── Plot 5: Runtime ───────────────────────────────────────────
    ax = axes[1, 1]
    b_t = baseline.get("runtime_seconds", 0) or 0
    p_t = proposed.get("runtime_seconds", 0) or 0
    bars = ax.bar(
        ["Baseline", "Proposed"], [b_t, p_t],
        color=[style["baseline"]["color"], style["proposed"]["color"]],
        alpha=0.85, width=0.5
    )
    ax.set_title("Total Runtime (s)")
    ax.set_ylabel("Seconds")
    _add_value_labels(ax, fmt=".1f", suffix="s")

    # ── Plot 6: Proposed breakdown ────────────────────────────────
    ax = axes[1, 2]
    time_keys = [
        ("time_frame_selection", "Frame Selection"),
        ("time_feature_extract", "Feature Extraction"),
        ("time_matching",        "Matching"),
        ("time_mapper",          "Mapper"),
    ]
    p_times = [proposed.get(k, 0) or 0 for k, _ in time_keys]
    labels  = [l for _, l in time_keys]

    if sum(p_times) > 0:
        colors = ["#5ab4d6", "#e8843a", "#8cc56f", "#c86dd4"]
        wedges, texts, autotexts = ax.pie(
            p_times, labels=labels, autopct="%1.1f%%",
            colors=colors, startangle=90
        )
        ax.set_title("Proposed Pipeline\nTime Breakdown")
    else:
        ax.text(0.5, 0.5, "No timing data", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("Proposed Pipeline Time Breakdown")

    plt.tight_layout()
    output_path = config.RESULTS_PLOT
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved: {output_path}")
    plt.close()


def _add_value_labels(ax, fmt="g", suffix=""):
    """Add value labels on top of bar chart bars."""
    for bar in ax.patches:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + ax.get_ylim()[1] * 0.01,
                f"{h:{fmt}}{suffix}",
                ha="center", va="bottom", fontsize=9
            )


def print_full_report(results: dict):
    """Print a detailed text report."""
    print("\n" + "=" * 70)
    print("  FULL EXPERIMENT REPORT")
    print("=" * 70)

    for pipeline_name, metrics in results.items():
        print(f"\n── {pipeline_name.upper()} ──────────────────────────────")
        if "error" in metrics:
            print(f"  ERROR: {metrics['error']}")
            continue

        rows = [
            ("Input images",        metrics.get("num_input_images")),
            ("Selected images",     metrics.get("num_selected_images", "N/A")),
            ("Registered images",   metrics.get("num_registered_images")),
            ("Registration rate",   f"{metrics.get('registration_rate', 0):.1%}"),
            ("3D points",           metrics.get("num_3d_points")),
            ("Mean reproj. error",  f"{metrics.get('mean_reprojection_error', float('nan')):.4f} px"),
            ("Mean track length",   f"{metrics.get('mean_track_length', 0):.2f}"),
            ("Observations",        metrics.get("num_observations")),
            ("Runtime",             f"{metrics.get('runtime_seconds', 0):.1f}s"),
        ]

        for label, val in rows:
            print(f"  {label:<25} {val}")

        # Proposed-specific stats
        if pipeline_name == "proposed":
            sel = metrics.get("frame_selection_stats", {})
            if sel:
                print(f"\n  Frame Selection:")
                print(f"    Rejected (blur):      {sel.get('rejected_blur', 0)}")
                print(f"    Rejected (redundant): {sel.get('rejected_redundant', 0)}")
                print(f"    Mean blur score:      {sel.get('mean_blur_score', 0):.1f}")

            df = metrics.get("depth_filter_stats", {})
            if df and df.get("total_input", 0) > 0:
                ratio = df["total_kept"] / max(df["total_input"], 1)
                print(f"\n  Depth Filtering:")
                print(f"    Input matches:   {df.get('total_input', 0)}")
                print(f"    Kept matches:    {df.get('total_kept', 0)} ({ratio:.1%})")
                print(f"    Rejected:        {df.get('total_rejected', 0)}")

    # Delta comparison
    b = results.get("baseline", {})
    p = results.get("proposed", {})

    if b and p and "error" not in b and "error" not in p:
        print("\n── IMPROVEMENTS ──────────────────────────────────────────")

        def delta(key, lower_is_better=False, pct=False):
            bv = b.get(key, 0) or 0
            pv = p.get(key, 0) or 0
            if bv == 0:
                return "N/A"
            d = pv - bv
            rel = d / bv * 100
            better = (d < 0) if lower_is_better else (d > 0)
            symbol = "✓" if better else "✗"
            if pct:
                return f"{symbol}  {rel:+.1f}%"
            return f"{symbol}  {d:+.1f} ({rel:+.1f}%)"

        print(f"  3D Points:            {delta('num_3d_points')}")
        print(f"  Reproj. Error:        {delta('mean_reprojection_error', lower_is_better=True)}")
        print(f"  Registration Rate:    {delta('registration_rate', pct=True)}")
        print(f"  Runtime:              {delta('runtime_seconds', lower_is_better=True)}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    results = load_results()
    print_full_report(results)
    if _MPL_OK:
        plot_comparison(results)
        print(f"\nPlot saved to: {config.RESULTS_PLOT}")
    else:
        print("Install matplotlib to generate plots: pip install matplotlib")

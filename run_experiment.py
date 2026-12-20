#!/usr/bin/env python3
# ============================================================
# run_experiment.py
# Main experiment runner.
# Runs baseline → proposed → comparison report.
#
# Usage:
#   python run_experiment.py           # 20 images (test mode)
#   python run_experiment.py --all     # All 195 images
#   python run_experiment.py --baseline-only
#   python run_experiment.py --proposed-only
#   python run_experiment.py --n 50    # Custom image count
# ============================================================

import argparse
import json
import logging
import shutil
import sys

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, 'reconfigure'):
        stream.reconfigure(encoding='utf-8', errors='replace')
import time
from pathlib import Path

import config
from core.utils import ensure_dirs, get_image_paths, setup_logger
from pipelines.baseline import run_baseline
from pipelines.proposed import run_proposed


def parse_args():
    p = argparse.ArgumentParser(description="UAV SfM Pipeline Experiment")
    p.add_argument("--all",            action="store_true", help="Use all images (ignore NUM_IMAGES in config)")
    p.add_argument("--n",              type=int, default=None, help="Override number of images")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true", help="Run only baseline")
    mode.add_argument("--proposed-only", action="store_true", help="Run only proposed")
    p.add_argument("--learned-baseline", action="store_true", help="Also run fixed SuperPoint/LightGlue without filtering")
    p.add_argument("--no-frame-filter", action="store_true", help="Disable frame filtering in proposed run")
    p.add_argument("--no-adaptive", action="store_true", help="Use a fixed matching threshold in proposed run")
    p.add_argument("--no-depth",       action="store_true", help="Disable depth filtering")
    p.add_argument("--gpu",            action="store_true", help="Use CUDA GPU")
    p.add_argument("--clean",          action="store_true", help="Delete existing workspace first")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Setup ─────────────────────────────────────────────────────
    ensure_dirs(config.WORKSPACE_DIR, config.RESULTS_DIR)

    logger = setup_logger(
        "experiment",
        log_file=config.LOG_FILE,
        verbose=config.VERBOSE
    )

    logger.info("=" * 60)
    logger.info("  UAV SfM Pipeline — Experiment Runner")
    logger.info("=" * 60)

    # ── Clean workspace if requested ──────────────────────────────
    if args.clean:
        logger.info("Cleaning workspace...")
        for d in [config.BASELINE_DIR, config.PROPOSED_DIR]:
            if d.exists():
                shutil.rmtree(d)
                logger.info(f"  Deleted {d}")

    # ── Resolve number of images ──────────────────────────────────
    if args.all:
        n_images = None
    elif args.n is not None:
        n_images = args.n
    else:
        n_images = config.NUM_IMAGES

    # ── Resolve device ────────────────────────────────────────────
    device = "cuda" if args.gpu else config.DEVICE

    # ── Load image paths ──────────────────────────────────────────
    logger.info(f"Dataset directory: {config.DATASET_DIR}")

    try:
        all_image_paths = get_image_paths(
            directory=config.DATASET_DIR,
            extensions=config.IMAGE_EXTENSIONS,
            limit=n_images,
        )
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Failed to load images: {e}")
        logger.error("Please check DATASET_DIR in config.py")
        sys.exit(1)

    logger.info(f"Images selected: {len(all_image_paths)} "
                f"{'(all)' if n_images is None else f'(from {config.DATASET_DIR})'}")
    for p in all_image_paths[:5]:
        logger.info(f"  {p.name}")
    if len(all_image_paths) > 5:
        logger.info(f"  ... and {len(all_image_paths) - 5} more")

    # ── Results store ─────────────────────────────────────────────
    results = {}

    # ── Baseline ─────────────────────────────────────────────────
    if not args.proposed_only:
        logger.info("")
        logger.info("═" * 60)
        logger.info("  RUNNING: BASELINE PIPELINE")
        logger.info("═" * 60)
        t0 = time.time()

        try:
            baseline_metrics = run_baseline(
                image_paths=all_image_paths,
                workspace=config.BASELINE_DIR,
                colmap_binary=config.COLMAP_BINARY,
                camera_model=config.CAMERA_MODEL,
                single_camera=config.SINGLE_CAMERA,
            )
            results["baseline"] = baseline_metrics
        except Exception as e:
            logger.error(f"Baseline failed: {e}", exc_info=True)
            results["baseline"] = {"error": str(e), "pipeline": "baseline"}

        logger.info(f"Baseline wall time: {time.time() - t0:.1f}s")

    # ── Proposed ──────────────────────────────────────────────────
    if not args.baseline_only:
        logger.info("")
        logger.info("═" * 60)
        logger.info("  RUNNING: PROPOSED PIPELINE")
        logger.info("═" * 60)
        t0 = time.time()

        try:
            proposed_metrics = run_proposed(
                image_paths=all_image_paths,
                workspace=config.PROPOSED_DIR,
                device=device,
                colmap_binary=config.COLMAP_BINARY,
                camera_model=config.CAMERA_MODEL,
                single_camera=config.SINGLE_CAMERA,
                blur_threshold=config.BLUR_THRESHOLD,
                min_overlap_matches=config.MIN_OVERLAP_MATCHES,
                max_overlap_matches=config.MAX_OVERLAP_MATCHES,
                use_depth_filter=config.USE_DEPTH_FILTER and not args.no_depth,
                depth_threshold=config.DEPTH_CONSISTENCY_THRESHOLD,
                min_matches_after_filter=config.MIN_MATCHES_AFTER_FILTER,
                max_keypoints=config.MAX_KEYPOINTS,
                lightglue_threshold=config.LIGHTGLUE_THRESHOLD,
                resize_max_dim=config.RESIZE_MAX_DIM,
                use_frame_filter=not args.no_frame_filter,
                adaptive_matching=not args.no_adaptive,
            )
            results["proposed"] = proposed_metrics
        except Exception as e:
            logger.error(f"Proposed pipeline failed: {e}", exc_info=True)
            results["proposed"] = {"error": str(e), "pipeline": "proposed"}

        logger.info(f"Proposed wall time: {time.time() - t0:.1f}s")

    if args.learned_baseline:
        try:
            learned = run_proposed(
                image_paths=all_image_paths, workspace=config.WORKSPACE_DIR / "learned_baseline",
                device=device, colmap_binary=config.COLMAP_BINARY,
                camera_model=config.CAMERA_MODEL, single_camera=config.SINGLE_CAMERA,
                use_depth_filter=False, use_frame_filter=False, adaptive_matching=False,
                max_keypoints=config.MAX_KEYPOINTS, lightglue_threshold=config.LIGHTGLUE_THRESHOLD,
                resize_max_dim=config.RESIZE_MAX_DIM)
            learned["pipeline"] = "learned_baseline"
            results["learned_baseline"] = learned
        except Exception as e:
            logger.error("Learned baseline failed: %s", e, exc_info=True)
            results["learned_baseline"] = {"error": str(e), "pipeline": "learned_baseline"}

    # ── Save all results ──────────────────────────────────────────
    results_path = config.RESULTS_JSON
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved: {results_path}")

    # ── Print comparison table ────────────────────────────────────
    if len(results) >= 2:
        print_comparison_table(results, logger)

    if any("error" in result for result in results.values()):
        logger.error("One or more pipelines failed; inspect the log and comparison JSON.")
        sys.exit(1)
    logger.info("\nDone. Run `python compare_results.py` to generate plots.")


def print_comparison_table(results: dict, logger):
    """Print a formatted comparison table to console."""
    try:
        from tabulate import tabulate
    except ImportError:
        tabulate = None

    metrics_keys = [
        ("num_input_images",         "Input images"),
        ("num_selected_images",      "Selected images"),
        ("num_registered_images",    "Registered images"),
        ("registration_rate",        "Registration rate"),
        ("num_3d_points",            "3D points"),
        ("mean_reprojection_error",  "Mean reproj. error (px)"),
        ("mean_track_length",        "Mean track length"),
        ("runtime_seconds",          "Total runtime (s)"),
    ]

    rows = []
    headers = ["Metric", "Baseline", "Proposed", "Δ (Proposed − Baseline)"]

    for key, label in metrics_keys:
        b_val = results.get("baseline", {}).get(key, "N/A")
        p_val = results.get("proposed", {}).get(key, "N/A")

        # Format
        def fmt(v):
            if isinstance(v, float):
                if key == "registration_rate":
                    return f"{v:.1%}"
                return f"{v:.4f}"
            return str(v) if v != "N/A" else "N/A"

        # Delta
        delta = "—"
        if isinstance(b_val, (int, float)) and isinstance(p_val, (int, float)):
            d = p_val - b_val
            sign = "+" if d >= 0 else ""
            if key == "registration_rate":
                delta = f"{sign}{d:.1%}"
            elif isinstance(d, float):
                delta = f"{sign}{d:.4f}"
            else:
                delta = f"{sign}{d}"

        rows.append([label, fmt(b_val), fmt(p_val), delta])

    logger.info("")
    logger.info("=" * 70)
    logger.info("  COMPARISON TABLE")
    logger.info("=" * 70)

    if tabulate:
        table = tabulate(rows, headers=headers, tablefmt="grid")
    else:
        # Manual fallback
        table = "\n".join(
            f"  {row[0]:<30} | {row[1]:<12} | {row[2]:<12} | {row[3]}"
            for row in rows
        )
        table = f"  {'Metric':<30} | {'Baseline':<12} | {'Proposed':<12} | Delta\n" + \
                "  " + "-" * 65 + "\n" + table

    logger.info("\n" + table)
    logger.info("")


if __name__ == "__main__":
    main()

# ============================================================
# pipelines/baseline.py
# Baseline Pipeline:
#   SIFT feature extraction → Exhaustive matching → COLMAP mapper
#
# This represents the standard 2024 classical SfM baseline.
# ============================================================

import logging
import shutil
import time
from pathlib import Path
from typing import List, Optional

from core.colmap_runner import (
    check_colmap_available,
    run_baseline_pipeline,
    run_pycolmap_pipeline,
)
from core.metrics import collect_metrics, save_metrics
from core.utils import Timer, ensure_dirs, get_image_paths

logger = logging.getLogger(__name__)


def run_baseline(
    image_paths: List[Path],
    workspace: Path,
    colmap_binary: str = "colmap",
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
    resize_max_dim: Optional[int] = None,
) -> dict:
    """
    Run the full SIFT + COLMAP baseline pipeline.

    Args:
      image_paths:    List of image paths to use
      workspace:      Output directory
      colmap_binary:  Path to COLMAP binary
      camera_model:   COLMAP camera model string
      single_camera:  Whether all images share one camera

    Returns:
      metrics dict with all evaluation results
    """
    workspace = Path(workspace)
    image_dir = workspace / "images"
    sparse    = workspace / "sparse"

    ensure_dirs(workspace, image_dir, sparse)

    # ── Copy selected images into workspace ──────────────────────
    logger.info(f"Baseline: copying {len(image_paths)} images to workspace...")
    for p in image_paths:
        dst = image_dir / p.name
        if not dst.exists():
            shutil.copy2(str(p), str(dst))

    logger.info(f"Baseline: {len(image_paths)} images ready in {image_dir}")

    # ── Run COLMAP ───────────────────────────────────────────────
    with Timer("baseline_total") as t:
        recon_path = _run_colmap(
            image_dir=image_dir,
            workspace=workspace,
            colmap_binary=colmap_binary,
            camera_model=camera_model,
            single_camera=single_camera,
        )

    logger.info(f"Baseline completed in {t.elapsed:.1f}s")

    # ── Collect metrics ──────────────────────────────────────────
    metrics = collect_metrics(
        recon_path=recon_path,
        num_input_images=len(image_paths),
        runtime_seconds=t.elapsed,
        pipeline_name="baseline",
        colmap_binary=colmap_binary,
    )

    save_metrics(metrics, workspace / "metrics.json")

    _log_metrics(metrics)
    return metrics


def _run_colmap(image_dir, workspace, colmap_binary, camera_model, single_camera):
    """Try COLMAP binary first, fall back to pycolmap."""
    if check_colmap_available(colmap_binary):
        logger.info("Using COLMAP binary...")
        return run_baseline_pipeline(
            image_dir=image_dir,
            workspace=workspace,
            binary=colmap_binary,
            camera_model=camera_model,
            single_camera=single_camera,
        )
    else:
        logger.warning("COLMAP binary not found — using pycolmap Python API")
        return run_pycolmap_pipeline(
            image_dir=image_dir,
            workspace=workspace,
            camera_model=camera_model,
            single_camera=single_camera,
        )


def _log_metrics(m: dict):
    logger.info("=" * 45)
    logger.info("  BASELINE RESULTS")
    logger.info("=" * 45)
    logger.info(f"  Input images:        {m.get('num_input_images', '?')}")
    logger.info(f"  Registered images:   {m.get('num_registered_images', '?')}")
    logger.info(f"  Registration rate:   {m.get('registration_rate', 0):.1%}")
    logger.info(f"  3D points:           {m.get('num_3d_points', '?')}")
    logger.info(f"  Mean reproj. error:  {m.get('mean_reprojection_error', float('nan')):.4f} px")
    logger.info(f"  Mean track length:   {m.get('mean_track_length', 0):.2f}")
    logger.info(f"  Runtime:             {m.get('runtime_seconds', 0):.1f}s")
    logger.info("=" * 45)

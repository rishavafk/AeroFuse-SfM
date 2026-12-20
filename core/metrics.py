# ============================================================
# core/metrics.py
# Parse COLMAP reconstruction outputs and compute metrics:
#   - Registered images count
#   - 3D points count
#   - Mean reprojection error
#   - Track length statistics
#   - Runtime
# ============================================================

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Read from COLMAP binary model_analyzer
# ─────────────────────────────────────────────────────────────

def run_model_analyzer(
    recon_path: Path,
    colmap_binary: str = "colmap"
) -> Optional[Dict]:
    """
    Run `colmap model_analyzer` and parse its output.
    Returns a dict of metrics or None on failure.
    """
    try:
        result = subprocess.run(
            [colmap_binary, "model_analyzer",
             "--path", str(recon_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        output = result.stdout + result.stderr
        return _parse_model_analyzer_output(output)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        logger.warning(f"model_analyzer failed: {e}")
        return None


def _parse_model_analyzer_output(text: str) -> Dict:
    """Parse colmap model_analyzer text output into a dict."""
    metrics = {}
    for line in text.splitlines():
        line = line.strip()
        if "Cameras:" in line:
            try: metrics["num_cameras"] = int(line.split(":")[-1].strip())
            except: pass
        elif "Images:" in line:
            try: metrics["num_registered_images"] = int(line.split(":")[-1].strip())
            except: pass
        elif "Points:" in line:
            try: metrics["num_3d_points"] = int(line.split(":")[-1].strip())
            except: pass
        elif "Observations:" in line:
            try: metrics["num_observations"] = int(line.split(":")[-1].strip())
            except: pass
        elif "Mean track length:" in line:
            try: metrics["mean_track_length"] = float(line.split(":")[-1].strip())
            except: pass
        elif "Mean reprojection error" in line:
            try:
                # Format: "Mean reprojection error: 0.532"
                val = line.split(":")[-1].strip().replace("px", "").strip()
                metrics["mean_reprojection_error"] = float(val)
            except: pass
        elif "Mean observations per image:" in line:
            try: metrics["mean_obs_per_image"] = float(line.split(":")[-1].strip())
            except: pass

    return metrics


# ─────────────────────────────────────────────────────────────
# Parse from pycolmap Reconstruction object
# ─────────────────────────────────────────────────────────────

def metrics_from_pycolmap(recon_path: Path) -> Dict:
    """
    Parse reconstruction metrics directly from COLMAP binary files.
    Works without the colmap binary (reads .bin files via pycolmap).
    """
    try:
        import pycolmap
        recon = pycolmap.Reconstruction(str(recon_path))

        images = recon.images
        points = recon.points3D

        n_images = len(images)
        n_points = len(points)

        # Mean reprojection error
        errors = []
        for pt_id, pt in points.items():
            if hasattr(pt, "error"):
                errors.append(pt.error)

        mean_error = float(sum(errors) / len(errors)) if errors else float("nan")

        # Track length
        track_lengths = []
        for pt_id, pt in points.items():
            if hasattr(pt, "track"):
                track_lengths.append(len(pt.track.elements))

        mean_track = float(sum(track_lengths) / len(track_lengths)) if track_lengths else 0.0

        return {
            "num_registered_images": n_images,
            "num_3d_points":         n_points,
            "mean_reprojection_error": mean_error,
            "mean_track_length":     mean_track,
            "num_observations":      sum(track_lengths),
        }

    except Exception as e:
        logger.warning(f"pycolmap metrics failed: {e}")
        return {}


# ─────────────────────────────────────────────────────────────
# Parse from text files (models_txt export)
# ─────────────────────────────────────────────────────────────

def metrics_from_txt_files(recon_path: Path) -> Dict:
    """
    Parse metrics from COLMAP text format (cameras.txt, images.txt, points3D.txt).
    Works even without pycolmap or COLMAP binary.
    """
    recon_path = Path(recon_path)

    # Export to txt if only .bin files exist
    _try_export_txt(recon_path)

    images_txt  = recon_path / "images.txt"
    points_txt  = recon_path / "points3D.txt"

    metrics = {}

    # Count registered images
    if images_txt.exists():
        n_images = 0
        with open(images_txt) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    # Images have 2 lines each: metadata line + points line
                    # Count metadata lines (they start with an integer image_id)
                    parts = line.split()
                    if len(parts) > 1:
                        try:
                            int(parts[0])  # image_id
                            float(parts[1])  # qw (quaternion)
                            n_images += 1
                        except (ValueError, IndexError):
                            pass
        metrics["num_registered_images"] = n_images // 2  # 2 lines per image

    # Count 3D points and mean reprojection error
    if points_txt.exists():
        n_points = 0
        total_error = 0.0
        track_lengths = []

        with open(points_txt) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split()
                    if len(parts) >= 8:
                        try:
                            error = float(parts[7])
                            total_error += error
                            n_points += 1
                            # Track length = number of (image_id, point2D_idx) pairs
                            n_track = (len(parts) - 8) // 2
                            track_lengths.append(n_track)
                        except (ValueError, IndexError):
                            pass

        metrics["num_3d_points"] = n_points
        metrics["mean_reprojection_error"] = (
            total_error / n_points if n_points > 0 else float("nan")
        )
        metrics["mean_track_length"] = (
            sum(track_lengths) / len(track_lengths) if track_lengths else 0.0
        )
        metrics["num_observations"] = sum(track_lengths)

    return metrics


def _try_export_txt(recon_path: Path):
    """Export binary reconstruction to text format if not already done."""
    if (recon_path / "images.txt").exists():
        return  # Already exported

    # Check if binary files exist
    if not (recon_path / "images.bin").exists():
        return

    try:
        import pycolmap
        recon = pycolmap.Reconstruction(str(recon_path))
        recon.write_text(str(recon_path))
        logger.debug("Exported reconstruction to text format")
    except Exception as e:
        logger.debug(f"Could not export to text: {e}")

    try:
        subprocess.run(
            ["colmap", "model_converter",
             "--input_path", str(recon_path),
             "--output_path", str(recon_path),
             "--output_type", "TXT"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=30,
        )
        logger.debug("Exported reconstruction to text format via binary")
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────

def collect_metrics(
    recon_path: Path,
    num_input_images: int,
    runtime_seconds: float,
    pipeline_name: str,
    colmap_binary: str = "colmap",
    extra: Optional[Dict] = None,
) -> Dict:
    """
    Collect all metrics for a reconstruction.
    Tries multiple methods in order of reliability.
    """
    recon_path = Path(recon_path)

    # Try different methods
    metrics = {}

    # Method 1: model_analyzer
    result = run_model_analyzer(recon_path, colmap_binary)
    if result:
        metrics.update(result)
        logger.debug("Metrics collected via model_analyzer")

    # Method 2: pycolmap
    if not metrics:
        result = metrics_from_pycolmap(recon_path)
        if result:
            metrics.update(result)
            logger.debug("Metrics collected via pycolmap")

    # Method 3: text files
    if not metrics:
        result = metrics_from_txt_files(recon_path)
        if result:
            metrics.update(result)
            logger.debug("Metrics collected via text files")

    if not metrics:
        logger.warning(f"Could not collect metrics from {recon_path}")

    # Add pipeline metadata
    metrics["pipeline"]          = pipeline_name
    metrics["num_input_images"]  = num_input_images
    metrics["runtime_seconds"]   = round(runtime_seconds, 2)

    # Derived metrics
    n_reg = metrics.get("num_registered_images", 0)
    metrics["registration_rate"] = (
        round(n_reg / num_input_images, 3) if num_input_images > 0 else 0.0
    )

    if extra:
        metrics.update(extra)

    return metrics


# ─────────────────────────────────────────────────────────────
# Save / load
# ─────────────────────────────────────────────────────────────

def save_metrics(metrics: Dict, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {path}")


def load_metrics(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)

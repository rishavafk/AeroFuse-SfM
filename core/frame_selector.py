# ============================================================
# core/frame_selector.py
# Adaptive Frame Selection:
#   1. Blur detection via Laplacian variance
#   2. Overlap estimation via ORB matching
# ============================================================

import logging
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


def laplacian_variance(gray: np.ndarray) -> float:
    """
    Compute sharpness of a grayscale image using Laplacian variance.
    Higher = sharper. Below threshold = blurry.
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_orb_matches(gray1: np.ndarray, gray2: np.ndarray, max_features: int = 500) -> int:
    """
    Count good ORB matches between two grayscale images.
    Returns the number of matches passing Lowe's ratio test.
    """
    orb = cv2.ORB_create(nfeatures=max_features)

    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        raw_matches = bf.knnMatch(des1, des2, k=2)
    except cv2.error:
        return 0

    good = []
    for match in raw_matches:
        if len(match) == 2:
            m, n = match
            if m.distance < 0.75 * n.distance:
                good.append(m)

    return len(good)


def select_frames(
    image_paths: List[Path],
    blur_threshold: float = 80.0,
    min_overlap_matches: int = 20,
    max_overlap_matches: int = 800,
    max_dim: int = 640,          # Resize for speed during selection only
) -> Tuple[List[Path], dict]:
    """
    Select a high-quality, non-redundant subset of frames.

    Strategy:
      - Remove blurry frames (Laplacian variance < blur_threshold)
      - Remove frames with too few matches to previous frame (no overlap)
      - Remove frames with too many matches to previous frame (redundant)

    Returns:
      selected_paths: filtered list of image paths
      stats: dictionary with selection statistics
    """
    if not image_paths:
        return [], {}

    logger.info(f"Frame selection: {len(image_paths)} input images")
    logger.info(f"  blur_threshold={blur_threshold}, "
                f"overlap=[{min_overlap_matches}, {max_overlap_matches}]")

    selected = []
    rejected_blur = []
    rejected_overlap_low = []
    rejected_overlap_high = []
    blur_scores = []

    prev_gray = None

    for path in tqdm(image_paths, desc="Selecting frames", unit="img"):
        # Load at reduced resolution for speed
        img = cv2.imread(str(path))
        if img is None:
            logger.warning(f"  Could not load {path.name} — skipping")
            continue

        h, w = img.shape[:2]
        scale = max_dim / max(h, w)
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # ── Blur check ──
        blur_score = laplacian_variance(gray)
        blur_scores.append(blur_score)

        if blur_score < blur_threshold:
            rejected_blur.append(path)
            logger.debug(f"  BLUR   {path.name:40s}  score={blur_score:.1f}")
            continue

        # ── Overlap check (against previous SELECTED frame) ──
        if prev_gray is not None:
            n_matches = compute_orb_matches(prev_gray, gray)

            if n_matches < min_overlap_matches:
                rejected_overlap_low.append(path)
                logger.debug(f"  LOW_OV {path.name:40s}  matches={n_matches}")
                # Keep anyway if it's the start of a new flight leg
                # (we don't discard completely — just warn)
                # Comment the continue below to be more permissive
                # continue

            elif n_matches > max_overlap_matches:
                rejected_overlap_high.append(path)
                logger.debug(f"  HIGH_OV {path.name:40s}  matches={n_matches}")
                continue  # Truly redundant — discard

        selected.append(path)
        prev_gray = gray

    stats = {
        "input_count":         len(image_paths),
        "selected_count":      len(selected),
        "rejected_blur":       len(rejected_blur),
        "rejected_redundant":  len(rejected_overlap_high),
        "rejected_no_overlap": len(rejected_overlap_low),
        "mean_blur_score":     float(np.mean(blur_scores)) if blur_scores else 0.0,
        "selection_ratio":     len(selected) / len(image_paths) if image_paths else 0.0,
    }

    logger.info(f"Frame selection complete:")
    logger.info(f"  Selected:          {stats['selected_count']} / {stats['input_count']}")
    logger.info(f"  Rejected (blur):   {stats['rejected_blur']}")
    logger.info(f"  Rejected (redund): {stats['rejected_redundant']}")
    logger.info(f"  Mean blur score:   {stats['mean_blur_score']:.1f}")

    return selected, stats

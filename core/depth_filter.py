# ============================================================
# core/depth_filter.py
# Monocular depth estimation via MiDaS (torch.hub)
# + depth-consistency filtering of feature matches
# ============================================================

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Try importing torch ───────────────────────────────────────
try:
    import torch
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — depth filtering disabled")


class MiDaSDepthEstimator:
    """
    Lightweight MiDaS wrapper.
    Downloads model on first use via torch.hub (cached afterwards).
    Uses MiDaS Small for CPU speed; auto-upgrades to DPT_Large on GPU.
    """

    def __init__(self, device: str = "cpu"):
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for depth estimation.")

        self.device = torch.device(device)

        # Choose model: small for CPU (faster), large for GPU (better)
        model_type = "MiDaS_small" if str(device) == "cpu" else "DPT_Large"

        logger.info(f"Loading MiDaS ({model_type}) on {device} ...")
        try:
            self.model = torch.hub.load(
                "intel-isl/MiDaS", model_type, trust_repo=True
            ).eval().to(self.device)

            transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms", trust_repo=True
            )
            self.transform = (
                transforms.small_transform if model_type == "MiDaS_small"
                else transforms.dpt_transform
            )
            logger.info("MiDaS loaded successfully.")
            self._available = True
        except Exception as e:
            logger.warning(f"MiDaS load failed ({e}) — depth filtering will be skipped")
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def estimate(self, image_path: Path, max_dim: int = 384) -> Optional[np.ndarray]:
        """
        Estimate a relative depth map for an image.

        Returns:
          depth: (H, W) float32 array, values in arbitrary relative scale.
                 Higher = farther (MiDaS convention).
                 Returns None if estimation fails.
        """
        if not self._available:
            return None

        img = cv2.imread(str(image_path))
        if img is None:
            return None

        h, w = img.shape[:2]
        scale = max_dim / max(h, w)
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        input_tensor = self.transform(img_rgb).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_tensor)

        # Resize back to original (pre-resize) resolution
        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=(img.shape[0], img.shape[1]),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth = prediction.cpu().numpy().astype(np.float32)

        # Normalize to [0, 1]
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min > 1e-6:
            depth = (depth - d_min) / (d_max - d_min)

        return depth

    def estimate_batch(
        self, image_paths: list, max_dim: int = 384
    ) -> Dict[str, Optional[np.ndarray]]:
        """
        Estimate depth for a list of image paths.
        Returns {path_str: depth_map}.
        """
        result = {}
        for p in image_paths:
            result[str(p)] = self.estimate(Path(p), max_dim=max_dim)
        return result


# ─────────────────────────────────────────────────────────────
# Match filtering
# ─────────────────────────────────────────────────────────────

def sample_depth(depth: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
    """
    Sample depth values at keypoint locations.

    Args:
      depth:     (H, W) float32 depth map
      keypoints: (N, 2) float32 array of (x, y) pixel coordinates

    Returns:
      depths: (N,) float32 sampled depth values
    """
    H, W = depth.shape
    xs = np.clip(keypoints[:, 0].astype(int), 0, W - 1)
    ys = np.clip(keypoints[:, 1].astype(int), 0, H - 1)
    return depth[ys, xs]


def filter_matches_by_depth(
    matches: np.ndarray,
    kpts_a: np.ndarray,
    kpts_b: np.ndarray,
    depth_a: np.ndarray,
    depth_b: np.ndarray,
    threshold: float = 0.3,
    min_keep: int = 15,
) -> Tuple[np.ndarray, dict]:
    """
    Remove matches whose corresponding keypoints have inconsistent
    relative depth values between the two views.

    Consistency check:
      |d_a - d_b| / (max(d_a, d_b) + eps) > threshold → reject

    Args:
      matches:   (M, 2) int32 — [idx_in_a, idx_in_b]
      kpts_a:    (N_a, 2) keypoints in image A
      kpts_b:    (N_b, 2) keypoints in image B
      depth_a:   (H, W) depth map for image A (normalized [0, 1])
      depth_b:   (H, W) depth map for image B (normalized [0, 1])
      threshold: rejection threshold (0.3 = 30% relative depth diff)
      min_keep:  always keep at least this many matches (safety floor)

    Returns:
      filtered_matches: (K, 2) int32 — subset of input matches
      stats: dict with filtering statistics
    """
    if len(matches) == 0:
        return matches, {"input": 0, "kept": 0, "rejected": 0, "ratio": 0.0}

    if depth_a is None or depth_b is None:
        return matches, {"input": len(matches), "kept": len(matches),
                         "rejected": 0, "ratio": 1.0, "skipped": True}

    idx_a = matches[:, 0]
    idx_b = matches[:, 1]

    d_a = sample_depth(depth_a, kpts_a[idx_a])
    d_b = sample_depth(depth_b, kpts_b[idx_b])

    denom = np.maximum(d_a, d_b) + 1e-6
    rel_diff = np.abs(d_a - d_b) / denom

    consistent = rel_diff <= threshold
    filtered = matches[consistent]

    # Safety: never drop below min_keep
    if len(filtered) < min_keep and len(matches) >= min_keep:
        logger.debug(f"  Depth filter would drop below {min_keep} matches — relaxing")
        # Keep best (most consistent) matches instead
        order = np.argsort(rel_diff)
        filtered = matches[order[:min_keep]]

    stats = {
        "input":    len(matches),
        "kept":     len(filtered),
        "rejected": len(matches) - len(filtered),
        "ratio":    len(filtered) / max(len(matches), 1),
    }

    return filtered, stats

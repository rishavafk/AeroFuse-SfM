# ============================================================
# core/matcher.py
# Feature matching:
#   - LightGlue (SuperPoint keypoints) — proposed pipeline
#   - BFMatcher SIFT                   — baseline pipeline
# ============================================================

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Try importing LightGlue ───────────────────────────────────
try:
    import torch
    from lightglue import LightGlue
    _LIGHTGLUE_AVAILABLE = True
except ImportError:
    _LIGHTGLUE_AVAILABLE = False


# ─────────────────────────────────────────────────────────────
# LightGlue matcher
# ─────────────────────────────────────────────────────────────

class LightGlueMatcher:
    """
    Match SuperPoint features using LightGlue.
    Input: feature dicts from SuperPointExtractor.extract()
    Output: (N, 2) int32 match indices into [kpts_a, kpts_b]
    """

    def __init__(self, threshold: float = 0.1, device: str = "cpu"):
        if not _LIGHTGLUE_AVAILABLE:
            raise RuntimeError("LightGlue not installed.")
        self.device = torch.device(device)
        self.threshold = threshold
        logger.info(f"Loading LightGlue matcher (threshold={threshold}, device={device})...")
        self.matcher = (
            LightGlue(features="superpoint", depth_confidence=-1, width_confidence=-1, filter_threshold=0.0)
            .eval()
            .to(self.device)
        )
        logger.info("LightGlue matcher loaded.")

    def match(
        self,
        feats_a: Dict,
        feats_b: Dict,
        threshold: float | None = None,
    ) -> np.ndarray:
        """
        Returns (M, 2) int32 array: [[idx_in_a, idx_in_b], ...]
        """
        def to_tensor(arr):
            return torch.tensor(arr, device=self.device)

        data0 = {
            "keypoints":    to_tensor(feats_a["keypoints"]).unsqueeze(0),
            "descriptors":  to_tensor(feats_a["descriptors"]).unsqueeze(0),
            "image_size":   torch.tensor(feats_a["image_size"]).unsqueeze(0).to(self.device),
        }
        data1 = {
            "keypoints":    to_tensor(feats_b["keypoints"]).unsqueeze(0),
            "descriptors":  to_tensor(feats_b["descriptors"]).unsqueeze(0),
            "image_size":   torch.tensor(feats_b["image_size"]).unsqueeze(0).to(self.device),
        }

        # Add scores if available
        if "scores" in feats_a:
            data0["keypoint_scores"] = to_tensor(feats_a["scores"]).unsqueeze(0)
            data1["keypoint_scores"] = to_tensor(feats_b["scores"]).unsqueeze(0)

        with torch.no_grad():
            result = self.matcher({"image0": data0, "image1": data1})

        matches = result["matches"][0].cpu().numpy()  # (M, 2)
        scores = result["scores"][0] if "scores" in result else None

        # Filter by score threshold
        if scores is not None:
            scores = scores.cpu().numpy()
            valid = scores > (self.threshold if threshold is None else threshold)
            matches = matches[valid]

        # Filter invalid indices (-1)
        valid = (matches[:, 0] >= 0) & (matches[:, 1] >= 0)
        matches = matches[valid]

        return matches.astype(np.int32)


# ─────────────────────────────────────────────────────────────
# SIFT BFMatcher (fallback / baseline)
# ─────────────────────────────────────────────────────────────

class SIFTMatcher:
    """
    Match SIFT descriptors using BFMatcher + Lowe's ratio test.
    """

    def __init__(self, ratio: float = 0.75):
        self.ratio = ratio
        self.bf = None  # lazy init

    def match(self, feats_a: Dict, feats_b: Dict) -> np.ndarray:
        """
        Returns (M, 2) int32 match indices.
        """
        if self.bf is None:
            import cv2
            self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        des_a = feats_a["descriptors"].astype(np.float32)
        des_b = feats_b["descriptors"].astype(np.float32)

        if len(des_a) < 2 or len(des_b) < 2:
            return np.zeros((0, 2), dtype=np.int32)

        try:
            raw = self.bf.knnMatch(des_a, des_b, k=2)
        except Exception:
            return np.zeros((0, 2), dtype=np.int32)

        good = []
        for pair in raw:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.ratio * n.distance:
                    good.append([m.queryIdx, m.trainIdx])

        if not good:
            return np.zeros((0, 2), dtype=np.int32)

        return np.array(good, dtype=np.int32)


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def get_matcher(method: str = "lightglue", threshold: float = 0.1, device: str = "cpu"):
    if method == "lightglue":
        if _LIGHTGLUE_AVAILABLE:
            return LightGlueMatcher(threshold=threshold, device=device)
        else:
            logger.warning("LightGlue not available — falling back to SIFT matcher")
            return SIFTMatcher()
    elif method == "sift":
        return SIFTMatcher()
    else:
        raise ValueError(f"Unknown matcher: {method}")

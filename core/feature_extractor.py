# ============================================================
# core/feature_extractor.py
# SuperPoint feature extraction via the LightGlue library.
# Falls back to SIFT if LightGlue is not installed.
# ============================================================

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Try importing LightGlue ───────────────────────────────────
try:
    import torch
    from lightglue import SuperPoint
    from lightglue.utils import load_image as lg_load_image
    _LIGHTGLUE_AVAILABLE = True
    logger.debug("LightGlue available — using SuperPoint extractor")
except ImportError:
    _LIGHTGLUE_AVAILABLE = False
    logger.warning("LightGlue not available — falling back to SIFT extractor")


# ─────────────────────────────────────────────────────────────
# SuperPoint extractor
# ─────────────────────────────────────────────────────────────

class SuperPointExtractor:
    """
    Wraps the LightGlue SuperPoint extractor.
    Caches the model so it's only loaded once.
    """

    def __init__(self, max_keypoints: int = 2048, device: str = "cpu"):
        if not _LIGHTGLUE_AVAILABLE:
            raise RuntimeError("LightGlue is not installed. Run: "
                               "pip install git+https://github.com/cvg/LightGlue.git")
        self.device = torch.device(device)
        self.max_keypoints = max_keypoints
        logger.info(f"Loading SuperPoint model (device={device}, max_kp={max_keypoints})...")
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(self.device)
        logger.info("SuperPoint loaded.")

    def extract(self, image_path: Path, max_dim: Optional[int] = None
                ) -> Dict[str, object]:
        """
        Extract keypoints and descriptors from an image.

        Returns dict with:
          "keypoints"   : (N, 2) float32 — pixel coordinates (x, y)
          "descriptors" : (N, 256) float32
          "scores"      : (N,) float32
          "image_size"  : (W, H) tuple[int, int]
        """
        # Load via lightglue utility (returns CHW float tensor [0,1])
        img = cv2.imread(str(image_path))
        if img is None:
            raise IOError(f"Cannot load {image_path}")
        h, w = img.shape[:2]
        if max_dim and max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        image_tensor = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(self.device)
        # Keep coordinates in the explicitly resized image space.
        with torch.no_grad():
            feats = self.extractor.extract(image_tensor.unsqueeze(0), resize=None)

        kpts  = feats["keypoints"][0].cpu().numpy()   # (N, 2)
        descs = feats["descriptors"][0].cpu().numpy() # (N, 256)
        scores = feats.get("keypoint_scores", [None])[0]
        if scores is not None:
            scores = scores.cpu().numpy()
        else:
            scores = np.ones(len(kpts), dtype=np.float32)

        _, h, w = image_tensor.shape

        return {
            "keypoints":   kpts.astype(np.float32),
            "descriptors": descs.astype(np.float32),
            "scores":      scores.astype(np.float32),
            "image_size":  (int(w), int(h)),
        }


# ─────────────────────────────────────────────────────────────
# SIFT fallback extractor
# ─────────────────────────────────────────────────────────────

class SIFTExtractor:
    """
    OpenCV SIFT — used as fallback if LightGlue is not available,
    or for the baseline pipeline.
    """

    def __init__(self, max_keypoints: int = 2048):
        self.max_keypoints = max_keypoints
        self.sift = cv2.SIFT_create(nfeatures=max_keypoints)

    def extract(self, image_path: Path, max_dim: Optional[int] = None
                ) -> Dict[str, object]:
        """
        Returns dict with:
          "keypoints"   : (N, 2) float32 — pixel coordinates (x, y)
          "descriptors" : (N, 128) float32
          "scores"      : (N,) float32
          "image_size"  : (W, H) tuple[int, int]
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise IOError(f"Cannot load {image_path}")

        h, w = img.shape[:2]
        if max_dim is not None:
            scale = max_dim / max(h, w)
            if scale < 1.0:
                w, h = int(w * scale), int(h * scale)
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, descs = self.sift.detectAndCompute(gray, None)

        if kps is None or descs is None or len(kps) == 0:
            return {
                "keypoints":   np.zeros((0, 2), np.float32),
                "descriptors": np.zeros((0, 128), np.float32),
                "scores":      np.zeros(0, np.float32),
                "image_size":  (w, h),
            }

        coords = np.array([[kp.pt[0], kp.pt[1]] for kp in kps], dtype=np.float32)
        scores = np.array([kp.response for kp in kps], dtype=np.float32)

        return {
            "keypoints":   coords,
            "descriptors": descs.astype(np.float32),
            "scores":      scores,
            "image_size":  (w, h),
        }


# ─────────────────────────────────────────────────────────────
# Factory function
# ─────────────────────────────────────────────────────────────

def get_extractor(method: str = "superpoint", max_keypoints: int = 2048, device: str = "cpu"):
    """
    Return the appropriate extractor.
    method: "superpoint" | "sift"
    """
    if method == "superpoint":
        if _LIGHTGLUE_AVAILABLE:
            return SuperPointExtractor(max_keypoints=max_keypoints, device=device)
        else:
            logger.warning("SuperPoint requested but LightGlue not found — using SIFT")
            return SIFTExtractor(max_keypoints=max_keypoints)
    elif method == "sift":
        return SIFTExtractor(max_keypoints=max_keypoints)
    else:
        raise ValueError(f"Unknown extractor method: {method}")
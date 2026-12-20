# ============================================================
# config.py — Central configuration for UAV SfM Pipeline
# Edit ONLY this file to change paths, modes, and parameters
# ============================================================

from pathlib import Path
import os

# ──────────────────────────────────────────────────────────────
# PATHS — Change these to match your setup
# ──────────────────────────────────────────────────────────────

# Folder containing your raw UAV images
DATASET_DIR = Path(os.environ.get("AEROFUSE_DATASET", "data/images"))

# Working directory — all outputs go here
WORKSPACE_DIR = Path(os.environ.get("AEROFUSE_WORKSPACE", "runs"))

# COLMAP binary path — "colmap" if it's in PATH
COLMAP_BINARY = "colmap"

# ──────────────────────────────────────────────────────────────
# EXPERIMENT MODE
# ──────────────────────────────────────────────────────────────

# Number of images to use. Set to None to use ALL images.
NUM_IMAGES = 20

# Device: "cpu" for now, "cuda" when on GPU
DEVICE = "cpu"

# Image extensions to look for
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

# Resize images for processing (keeps reconstruction quality but speeds up feature extraction)
# Set to None to use original resolution
RESIZE_MAX_DIM = 1024  # pixels

# ──────────────────────────────────────────────────────────────
# FRAME SELECTION (Proposed pipeline)
# ──────────────────────────────────────────────────────────────

# Laplacian variance — below this value the frame is considered blurry
BLUR_THRESHOLD = 80.0

# Minimum ORB keypoint matches between consecutive frames (too few = no overlap)
MIN_OVERLAP_MATCHES = 20

# Maximum ORB keypoint matches (too many = redundant frame)
MAX_OVERLAP_MATCHES = 800

# ──────────────────────────────────────────────────────────────
# DEPTH FILTERING (Proposed pipeline)
# ──────────────────────────────────────────────────────────────

# Relative depth difference above which a match is rejected
# E.g. 0.3 means reject if |d1 - d2| / max(d1, d2) > 0.3
DEPTH_CONSISTENCY_THRESHOLD = 0.3

# Minimum number of matches to keep after filtering (safety floor)
MIN_MATCHES_AFTER_FILTER = 15

# Use depth filtering at all (set False to ablate this component)
USE_DEPTH_FILTER = True

# ──────────────────────────────────────────────────────────────
# MATCHING PARAMETERS
# ──────────────────────────────────────────────────────────────

# LightGlue confidence threshold (0–1, higher = stricter)
LIGHTGLUE_THRESHOLD = 0.1

# Maximum number of keypoints per image
MAX_KEYPOINTS = 2048

# ──────────────────────────────────────────────────────────────
# COLMAP PARAMETERS
# ──────────────────────────────────────────────────────────────

# Camera model: SIMPLE_RADIAL is good for UAV with unknown intrinsics
CAMERA_MODEL = "SIMPLE_RADIAL"

# Set True if all images share the same camera (e.g. single drone camera)
SINGLE_CAMERA = True

# Mapper options
MAPPER_MIN_NUM_MATCHES = 15
MAPPER_INIT_MIN_NUM_INLIERS = 25

# ──────────────────────────────────────────────────────────────
# OUTPUT
# ──────────────────────────────────────────────────────────────

# Pipeline output subdirectory names
BASELINE_DIR   = WORKSPACE_DIR / "baseline"
PROPOSED_DIR   = WORKSPACE_DIR / "proposed"
RESULTS_DIR    = WORKSPACE_DIR / "results"

# Results file name
RESULTS_JSON = RESULTS_DIR / "comparison.json"
RESULTS_PLOT = RESULTS_DIR / "comparison.png"

# ──────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────
VERBOSE = True   # Print detailed progress
LOG_FILE = WORKSPACE_DIR / "experiment.log"

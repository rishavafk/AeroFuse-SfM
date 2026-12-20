# ============================================================
# core/colmap_runner.py
# Runs COLMAP stages via subprocess.
# Works with:
#   (A) Full auto pipeline (baseline): SIFT + exhaustive match + map
#   (B) Custom DB pipeline (proposed): custom features already in DB,
#       just run geometric verification + mapper
# ============================================================

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def _run(cmd: List[str], label: str = "", check: bool = True) -> subprocess.CompletedProcess:
    """Run a shell command, logging output on failure."""
    logger.debug(f"Running: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0 and check:
        logger.error(f"COLMAP {label} failed:\n{result.stderr[-2000:]}")
        raise RuntimeError(f"COLMAP {label} failed (code {result.returncode})")
    elif result.returncode != 0:
        logger.warning(f"COLMAP {label} returned code {result.returncode}")
    return result


def check_colmap_available(binary: str = "colmap") -> bool:
    try:
        result = subprocess.run(
            [binary, "--help"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        return True
    except FileNotFoundError:
        return False


# ─────────────────────────────────────────────────────────────
# A. Full automatic pipeline (baseline)
# ─────────────────────────────────────────────────────────────

def run_baseline_pipeline(
    image_dir: Path,
    workspace: Path,
    binary: str = "colmap",
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
) -> Path:
    """
    Run COLMAP's full automatic pipeline:
      feature_extractor → exhaustive_matcher → mapper

    Returns the path to the sparse reconstruction (workspace/sparse/0).
    """
    workspace = Path(workspace)
    db_path   = workspace / "database.db"
    sparse    = workspace / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)

    # Remove old DB
    if db_path.exists():
        db_path.unlink()

    logger.info("COLMAP baseline: feature extraction (SIFT)...")
    _run([
        binary, "feature_extractor",
        "--database_path", str(db_path),
        "--image_path",    str(image_dir),
        "--ImageReader.camera_model", camera_model,
        "--ImageReader.single_camera", "1" if single_camera else "0",
        "--SiftExtraction.use_gpu", "0",  # CPU
    ], label="feature_extractor")

    logger.info("COLMAP baseline: exhaustive matching...")
    _run([
        binary, "exhaustive_matcher",
        "--database_path", str(db_path),
        "--SiftMatching.use_gpu", "0",
    ], label="exhaustive_matcher")

    logger.info("COLMAP baseline: sparse reconstruction (mapper)...")
    _run([
        binary, "mapper",
        "--database_path",  str(db_path),
        "--image_path",     str(image_dir),
        "--output_path",    str(sparse),
        "--Mapper.min_num_matches", "15",
        "--Mapper.init_min_num_inliers", "25",
    ], label="mapper")

    # Find reconstruction directory
    recon_dirs = sorted(sparse.iterdir())
    if not recon_dirs:
        raise RuntimeError("COLMAP mapper produced no output in sparse/")

    best = recon_dirs[0]
    logger.info(f"Reconstruction written to: {best}")
    return best


# ─────────────────────────────────────────────────────────────
# B. Proposed pipeline — custom DB already populated
# ─────────────────────────────────────────────────────────────

def run_geometric_verification(
    db_path: Path,
    binary: str = "colmap",
) -> bool:
    """
    Populate two_view_geometries using OpenCV RANSAC on existing raw matches.
    COLMAP mapper requires this table to be filled before it will run.
    Returns True if at least one pair was verified.
    """
    logger.info("COLMAP: running OpenCV RANSAC geometric verification...")
    return _pycolmap_geometric_verification(db_path)


def _pycolmap_geometric_verification(db_path: Path) -> bool:
    """
    Use OpenCV RANSAC to populate two_view_geometries from existing matches.
    This is the most reliable fallback — works without COLMAP binary commands.
    """
    try:
        import sqlite3
        import cv2
        import numpy as np

        logger.info("  Running OpenCV RANSAC geometric verification...")
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL;")

        # Load all keypoints into memory
        kpts_cache = {}
        for img_id, rows, cols, data in conn.execute(
            "SELECT image_id, rows, cols, data FROM keypoints"
        ).fetchall():
            arr = np.frombuffer(data, dtype=np.float32).reshape(rows, cols)
            kpts_cache[img_id] = arr[:, :2]  # just x, y

        # Process every match pair
        pairs = conn.execute(
            "SELECT pair_id, rows, cols, data FROM matches WHERE rows >= 8"
        ).fetchall()

        logger.info(f"  Verifying {len(pairs)} match pairs via RANSAC...")
        verified = 0
        MAX_ID = 2_147_483_647

        for pair_id, rows, cols, data in pairs:
            matches = np.frombuffer(data, dtype=np.uint32).reshape(rows, cols)

            # Decode image ids
            img_id1 = int(pair_id) // MAX_ID
            img_id2 = int(pair_id) % MAX_ID

            kpts1 = kpts_cache.get(img_id1)
            kpts2 = kpts_cache.get(img_id2)

            if kpts1 is None or kpts2 is None:
                continue

            # Validate match indices are in bounds
            valid_mask = (
                (matches[:, 0] < len(kpts1)) &
                (matches[:, 1] < len(kpts2))
            )
            matches = matches[valid_mask]
            if len(matches) < 8:
                continue

            pts1 = kpts1[matches[:, 0]].astype(np.float64)
            pts2 = kpts2[matches[:, 1]].astype(np.float64)

            # RANSAC fundamental matrix
            try:
                F, mask = cv2.findFundamentalMat(
                    pts1, pts2,
                    method=cv2.FM_RANSAC,
                    ransacReprojThreshold=4.0,
                    confidence=0.999,
                    maxIters=2000,
                )
            except cv2.error:
                continue

            if mask is None or F is None:
                continue

            inlier_mask = mask.ravel().astype(bool)
            inliers = matches[inlier_mask].astype(np.uint32)

            if len(inliers) < 8:
                continue

            # Write verified matches to two_view_geometries
            # config=3 denotes UNCALIBRATED fundamental-matrix geometry.
            inlier_blob = np.ascontiguousarray(inliers).tobytes()
            F_blob = np.ascontiguousarray(F.astype(np.float64)).tobytes() if F is not None else b""

            conn.execute(
                "INSERT OR REPLACE INTO two_view_geometries "
                "(pair_id, rows, cols, data, config, F) VALUES (?,?,?,?,?,?)",
                (pair_id, len(inliers), 2, inlier_blob, 3, F_blob)
            )
            verified += 1

        conn.commit()
        conn.close()
        logger.info(f"  Verified {verified} / {len(pairs)} pairs with RANSAC")
        return verified > 0

    except Exception as e:
        logger.error(f"  OpenCV verification failed: {e}", exc_info=True)
        return False


def run_mapper(
    db_path: Path,
    image_dir: Path,
    output_sparse: Path,
    binary: str = "colmap",
    min_matches: int = 10,
    init_min_inliers: int = 15,
) -> Path:
    """
    Run COLMAP mapper on an existing database.
    Automatically runs geometric verification first if needed.

    Returns path to best reconstruction directory.
    """
    output_sparse = Path(output_sparse)
    output_sparse.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Geometric verification (REQUIRED before mapper) ──
    # Check if two_view_geometries is already populated
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    n_geo = conn.execute(
        "SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0"
    ).fetchone()[0]
    conn.close()

    if n_geo == 0:
        logger.info("  two_view_geometries empty — running geometric verification...")
        run_geometric_verification(db_path, binary)
    else:
        logger.info(f"  two_view_geometries already has {n_geo} verified pairs — skipping verification")

    # ── Step 2: Mapper ────────────────────────────────────────────
    logger.info("COLMAP: running mapper...")
    result = _run([
        binary, "mapper",
        "--database_path",                str(db_path),
        "--image_path",                   str(image_dir),
        "--output_path",                  str(output_sparse),
        "--Mapper.min_num_matches",       str(min_matches),
        "--Mapper.init_min_num_inliers",  str(init_min_inliers),
        "--Mapper.abs_pose_min_num_inliers", "8",
        "--Mapper.abs_pose_min_inlier_ratio", "0.1",
        "--Mapper.init_min_tri_angle",    "3",
    ], label="mapper", check=False)

    if result.returncode != 0:
        logger.error(f"Mapper stderr:\n{result.stderr[-1500:]}")
        raise RuntimeError("COLMAP mapper failed")

    recon_dirs = sorted(output_sparse.iterdir())
    if not recon_dirs:
        raise RuntimeError("Mapper produced no reconstruction in sparse/")

    best = recon_dirs[0]
    logger.info(f"Reconstruction written to: {best}")
    return best


# ─────────────────────────────────────────────────────────────
# Pycolmap fallback (no binary needed)
# ─────────────────────────────────────────────────────────────

def run_pycolmap_pipeline(
    image_dir: Path,
    workspace: Path,
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
) -> Path:
    """
    Full pipeline using pycolmap Python API (no COLMAP binary required).
    Version-safe: handles pycolmap 0.4–0.6+ API differences.
    """
    try:
        import pycolmap
    except ImportError:
        raise RuntimeError("pycolmap not installed. Run: pip install pycolmap")

    workspace = Path(workspace)
    db_path   = workspace / "database.db"
    sparse    = workspace / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)

    if db_path.exists():
        db_path.unlink()

    logger.info("pycolmap: feature extraction (SIFT)...")
    _pycolmap_extract(pycolmap, db_path, image_dir, camera_model, single_camera)

    logger.info("pycolmap: exhaustive matching...")
    _pycolmap_match(pycolmap, db_path)

    logger.info("pycolmap: incremental mapping...")
    best = _pycolmap_map(pycolmap, db_path, image_dir, sparse)
    logger.info(f"Reconstruction written to: {best}")
    return best


def run_pycolmap_mapper_only(
    db_path: Path,
    image_dir: Path,
    output_sparse: Path,
) -> Path:
    """Run pycolmap mapper on an existing database (proposed pipeline fallback)."""
    try:
        import pycolmap
    except ImportError:
        raise RuntimeError("pycolmap not installed.")

    output_sparse = Path(output_sparse)
    output_sparse.mkdir(parents=True, exist_ok=True)

    logger.info("pycolmap: running mapper on custom database...")
    best = _pycolmap_map(pycolmap, db_path, image_dir, output_sparse)
    logger.info(f"Reconstruction written to: {best}")
    return best


# ── pycolmap version-safe helpers ────────────────────────────

def _pycolmap_extract(pycolmap, db_path, image_dir, camera_model, single_camera):
    """Extract SIFT using the pycolmap 4.x API."""
    opts = pycolmap.ImageReaderOptions()
    opts.camera_model = camera_model
    mode = pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO
    pycolmap.extract_features(database_path=db_path, image_path=image_dir,
                             camera_mode=mode, reader_options=opts, device=pycolmap.Device.cpu)


def _pycolmap_match(pycolmap, db_path):
    pycolmap.match_exhaustive(database_path=db_path, device=pycolmap.Device.cpu)


def _pycolmap_map(pycolmap, db_path, image_dir, output_path) -> Path:
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_num_matches = 15
    opts.mapper.init_min_num_inliers = 25
    maps = pycolmap.incremental_mapping(database_path=db_path, image_path=image_dir,
                                         output_path=output_path, options=opts)
    if not maps:
        raise RuntimeError("pycolmap produced no reconstruction")
    best_key = max(maps, key=lambda k: maps[k].num_reg_images())
    best_path = output_path / str(best_key)
    if not best_path.exists():
        maps[best_key].write(str(best_path))
    return best_path

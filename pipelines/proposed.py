# ============================================================
# pipelines/proposed.py
# Proposed Pipeline:
#   1. Adaptive Frame Selection (blur + overlap)
#   2. SuperPoint feature extraction
#   3. LightGlue matching (all pairs)
#   4. Depth-guided match filtering (MiDaS)
#   5. Write custom features to COLMAP DB
#   6. COLMAP mapper
# ============================================================

import logging
import shutil
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from core.colmap_runner import (
    check_colmap_available,
    run_mapper,
    run_pycolmap_mapper_only,
)
from core.database import COLMAPDatabase
from core.depth_filter import MiDaSDepthEstimator, filter_matches_by_depth
from core.feature_extractor import get_extractor
from core.frame_selector import select_frames, compute_orb_matches, laplacian_variance
from core.pair_policy import pair_threshold
import cv2
from core.matcher import get_matcher
from core.metrics import collect_metrics, save_metrics
from core.utils import Timer, ensure_dirs

logger = logging.getLogger(__name__)


def run_proposed(
    image_paths: List[Path],
    workspace: Path,
    device: str = "cpu",
    colmap_binary: str = "colmap",
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
    # Frame selection
    blur_threshold: float = 80.0,
    min_overlap_matches: int = 20,
    max_overlap_matches: int = 800,
    # Depth filtering
    use_depth_filter: bool = True,
    depth_threshold: float = 0.3,
    min_matches_after_filter: int = 15,
    # Feature extraction
    max_keypoints: int = 2048,
    lightglue_threshold: float = 0.1,
    resize_max_dim: Optional[int] = 1024,
    use_frame_filter: bool = True,
    adaptive_matching: bool = True,
) -> dict:
    """
    Full proposed pipeline with adaptive frame selection,
    SuperPoint+LightGlue matching, and depth-guided filtering.

    Returns:
      metrics dict with all evaluation results + selection stats
    """
    workspace = Path(workspace)
    image_dir = workspace / "images"
    sparse    = workspace / "sparse"
    db_path   = workspace / "database.db"

    ensure_dirs(workspace, image_dir, sparse)

    if db_path.exists():
        db_path.unlink()

    total_timer = Timer("proposed_total")
    total_timer.__enter__()

    # ── Stage 1: Frame Selection ─────────────────────────────────
    logger.info("=" * 50)
    logger.info("STAGE 1: Adaptive Frame Selection")
    logger.info("=" * 50)

    with Timer("frame_selection") as t_sel:
        if use_frame_filter:
            selected_paths, sel_stats = select_frames(
                image_paths=image_paths, blur_threshold=blur_threshold,
                min_overlap_matches=min_overlap_matches, max_overlap_matches=max_overlap_matches)
        else:
            selected_paths = list(image_paths)
            sel_stats = {"input_count": len(image_paths), "selected_count": len(image_paths), "disabled": True}

    if len(selected_paths) < 3:
        logger.warning(
            f"Only {len(selected_paths)} frames selected — relaxing thresholds "
            f"and using all input images."
        )
        selected_paths = image_paths
        sel_stats["fallback_used"] = True

    logger.info(f"Selected {len(selected_paths)} / {len(image_paths)} frames "
                f"in {t_sel.elapsed:.1f}s")

    # Copy selected images to workspace
    for p in selected_paths:
        dst = image_dir / p.name
        if not dst.exists():
            shutil.copy2(str(p), str(dst))

    # ── Stage 2: SuperPoint Feature Extraction ───────────────────
    logger.info("=" * 50)
    logger.info("STAGE 2: SuperPoint Feature Extraction")
    logger.info("=" * 50)

    extractor = get_extractor("superpoint", max_keypoints=max_keypoints, device=device)

    with Timer("feature_extraction") as t_feat:
        features: Dict[str, dict] = {}
        image_sizes: Dict[str, Tuple[int, int]] = {}

        for p in tqdm(selected_paths, desc="Extracting features", unit="img"):
            try:
                feats = extractor.extract(p, max_dim=resize_max_dim)
                features[p.name] = feats
                image_sizes[p.name] = feats["image_size"]
                logger.debug(f"  {p.name}: {len(feats['keypoints'])} keypoints")
            except Exception as e:
                logger.warning(f"  Failed to extract from {p.name}: {e}")

    logger.info(f"Feature extraction done in {t_feat.elapsed:.1f}s "
                f"({len(features)}/{len(selected_paths)} images)")

    valid_paths = [p for p in selected_paths if p.name in features]

    # ── Stage 3: Depth Estimation ────────────────────────────────
    depth_maps: Dict[str, Optional[np.ndarray]] = {}

    if use_depth_filter:
        logger.info("=" * 50)
        logger.info("STAGE 3: Monocular Depth Estimation (MiDaS)")
        logger.info("=" * 50)

        with Timer("depth_estimation") as t_depth:
            try:
                depth_model = MiDaSDepthEstimator(device=device)
                if depth_model.available:
                    for p in tqdm(valid_paths, desc="Estimating depth", unit="img"):
                        depth_maps[p.name] = depth_model.estimate(p)
                    logger.info(f"Depth estimation done in {t_depth.elapsed:.1f}s")
                else:
                    logger.warning("MiDaS unavailable — skipping depth filtering")
                    use_depth_filter = False
            except Exception as e:
                logger.warning(f"Depth estimation failed: {e} — skipping depth filtering")
                use_depth_filter = False
    else:
        logger.info("STAGE 3: Depth filtering disabled (USE_DEPTH_FILTER=False)")

    # ── Stage 4: LightGlue Matching + Depth Filtering ────────────
    logger.info("=" * 50)
    logger.info("STAGE 4: LightGlue Matching + Depth Filtering")
    logger.info("=" * 50)

    matcher = get_matcher("lightglue", threshold=lightglue_threshold, device=device)

    # All-pairs matching (exhaustive for ≤30 images, sequential for more)
    # Cache small grayscale images for pair difficulty estimation.
    gray_cache = {}
    sharpness = {}
    for path in valid_paths if adaptive_matching else []:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Cannot read {path}")
        h, w = gray.shape
        scale = min(1.0, 640 / max(h, w))
        if scale < 1:
            gray = cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        gray_cache[path.name] = gray
        sharpness[path.name] = laplacian_variance(gray)
    pairs = _build_pairs(valid_paths)
    logger.info(f"Matching {len(pairs)} pairs...")

    all_matches: Dict[Tuple[str, str], np.ndarray] = {}
    depth_filter_stats = {"total_input": 0, "total_kept": 0, "total_rejected": 0}

    with Timer("matching") as t_match:
        for pa, pb in tqdm(pairs, desc="Matching pairs", unit="pair"):
            if pa.name not in features or pb.name not in features:
                continue

            fa, fb = features[pa.name], features[pb.name]

            try:
                threshold = lightglue_threshold
                if adaptive_matching:
                    overlap = compute_orb_matches(gray_cache[pa.name], gray_cache[pb.name])
                    threshold = pair_threshold(overlap, sharpness[pa.name], sharpness[pb.name], base=lightglue_threshold)
                matches = matcher.match(fa, fb, threshold=threshold)
            except Exception as e:
                logger.debug(f"  Match failed {pa.name}↔{pb.name}: {e}")
                continue

            if len(matches) == 0:
                continue

            # Depth filtering
            if use_depth_filter:
                da = depth_maps.get(pa.name)
                db_ = depth_maps.get(pb.name)

                if da is not None and db_ is not None:
                    # Depth maps and extracted features may have different resolutions.
                    scale_a = np.array([da.shape[1], da.shape[0]]) / np.array(fa["image_size"])
                    scale_b = np.array([db_.shape[1], db_.shape[0]]) / np.array(fb["image_size"])
                    matches, fstats = filter_matches_by_depth(
                        matches=matches,
                        kpts_a=fa["keypoints"] * scale_a,
                        kpts_b=fb["keypoints"] * scale_b,
                        depth_a=da,
                        depth_b=db_,
                        threshold=depth_threshold,
                        min_keep=min_matches_after_filter,
                    )
                    depth_filter_stats["total_input"]    += fstats["input"]
                    depth_filter_stats["total_kept"]     += fstats["kept"]
                    depth_filter_stats["total_rejected"] += fstats["rejected"]

            if len(matches) >= min_matches_after_filter:
                all_matches[(pa.name, pb.name)] = matches

    logger.info(f"Matching done in {t_match.elapsed:.1f}s")
    logger.info(f"  Valid pairs with ≥{min_matches_after_filter} matches: {len(all_matches)}")

    if use_depth_filter and depth_filter_stats["total_input"] > 0:
        keep_ratio = depth_filter_stats["total_kept"] / depth_filter_stats["total_input"]
        logger.info(f"  Depth filter kept {keep_ratio:.1%} of matches "
                    f"({depth_filter_stats['total_rejected']} rejected)")

    if len(all_matches) == 0:
        logger.error("No valid matches found! Cannot run reconstruction.")
        raise RuntimeError("No valid image pairs with sufficient matches.")

    # ── Stage 5: Write COLMAP Database ───────────────────────────
    logger.info("=" * 50)
    logger.info("STAGE 5: Writing COLMAP Database")
    logger.info("=" * 50)

    with Timer("db_write") as t_db:
        _write_colmap_database(
            db_path=db_path,
            valid_paths=valid_paths,
            features=features,
            image_sizes=image_sizes,
            all_matches=all_matches,
            camera_model=camera_model,
            single_camera=single_camera,
        )

    logger.info(f"Database written in {t_db.elapsed:.1f}s")

    # ── Stage 6: COLMAP Mapper ───────────────────────────────────
    logger.info("=" * 50)
    logger.info("STAGE 6: COLMAP Reconstruction (Mapper)")
    logger.info("=" * 50)

    with Timer("mapper") as t_map:
        recon_path = _run_mapper(
            db_path=db_path,
            image_dir=image_dir,
            sparse=sparse,
            colmap_binary=colmap_binary,
        )

    logger.info(f"Mapper done in {t_map.elapsed:.1f}s")

    total_timer.__exit__(None, None, None)

    # ── Collect metrics ──────────────────────────────────────────
    extra = {
        "frame_selection_stats": sel_stats,
        "depth_filter_stats":    depth_filter_stats,
        "num_valid_pairs":       len(all_matches),
        "time_frame_selection":  round(t_sel.elapsed, 2),
        "time_feature_extract":  round(t_feat.elapsed, 2),
        "time_matching":         round(t_match.elapsed, 2),
        "time_mapper":           round(t_map.elapsed, 2),
        "depth_filtering_used":  use_depth_filter,
        "adaptive_matching": adaptive_matching,
        "frame_filter_enabled": use_frame_filter,
    }

    metrics = collect_metrics(
        recon_path=recon_path,
        num_input_images=len(image_paths),
        runtime_seconds=total_timer.elapsed,
        pipeline_name="proposed",
        colmap_binary=colmap_binary,
        extra=extra,
    )
    metrics["num_selected_images"] = len(valid_paths)

    save_metrics(metrics, workspace / "metrics.json")
    _log_metrics(metrics)
    return metrics


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _build_pairs(paths: List[Path]) -> List[Tuple[Path, Path]]:
    """
    Build image pairs for matching.
    Exhaustive for ≤ 30 images, sequential + skip-1 for more.
    """
    n = len(paths)
    if n <= 30:
        return list(combinations(paths, 2))
    else:
        logger.info(f"  Using sequential matching (n={n} > 30)")
        pairs = []
        for i in range(n):
            for j in [i + 1, i + 2]:  # consecutive + skip-1
                if j < n:
                    pairs.append((paths[i], paths[j]))
        return pairs


def _write_colmap_database(
    db_path: Path,
    valid_paths: List[Path],
    features: Dict[str, dict],
    image_sizes: Dict[str, Tuple[int, int]],
    all_matches: Dict[Tuple[str, str], np.ndarray],
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
):
    """
    Write SuperPoint features and LightGlue matches into a COLMAP database.

    Strategy: use pycolmap.extract_features() to bootstrap a schema-valid DB
    (COLMAP 4.x added new tables that must exist), then overwrite keypoints
    and matches with our learned features. This avoids all schema mismatches.
    """
    import pycolmap
    import sqlite3

    db_path = Path(db_path)
    image_dir = db_path.parent / "images"

    # Step 1: pycolmap creates valid schema + registers all images + SIFT keypoints
    logger.info("  Bootstrap: pycolmap creating schema-valid database...")
    _pycolmap_extract_for_bootstrap(pycolmap, db_path, image_dir, camera_model, single_camera)

    # Step 2: Read image name -> id mapping pycolmap assigned
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    name_to_id: Dict[str, int] = {
        name: img_id
        for img_id, name in conn.execute("SELECT image_id, name FROM images").fetchall()
    }
    logger.info(f"  DB has {len(name_to_id)} registered images")

    # Step 3: Overwrite SIFT keypoints with SuperPoint keypoints
    logger.info("  Injecting SuperPoint keypoints...")
    for p in valid_paths:
        if p.name not in features or p.name not in name_to_id:
            continue
        img_id = name_to_id[p.name]
        kpts = features[p.name]["keypoints"].astype(np.float32)
        # COLMAP uses original image coordinates, while extraction may resize.
        original = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if original is None:
            raise ValueError(f"Cannot read {p}")
        h, w = original.shape
        kpts *= np.array([w, h], dtype=np.float32) / np.array(features[p.name]["image_size"], dtype=np.float32)
        n = len(kpts)
        # COLMAP expects (N, 6): [x, y, scale, orientation, ?, ?]
        kpts6 = np.zeros((n, 6), dtype=np.float32)
        kpts6[:, :2] = kpts
        kpts6[:, 2] = 1.0  # scale=1
        conn.execute(
            "UPDATE keypoints SET rows=?, cols=?, data=? WHERE image_id=?",
            (n, 6, np.ascontiguousarray(kpts6).tobytes(), img_id)
        )
    conn.commit()

    # Step 4: Clear SIFT matches and write LightGlue matches
    logger.info("  Injecting LightGlue matches...")
    conn.execute("DELETE FROM matches")
    conn.execute("DELETE FROM two_view_geometries")
    conn.commit()

    MAX_ID = 2_147_483_647
    inserted = 0
    for (name_a, name_b), matches in all_matches.items():
        id_a = name_to_id.get(name_a)
        id_b = name_to_id.get(name_b)
        if id_a is None or id_b is None or len(matches) == 0:
            continue
        if id_a > id_b:
            id_a, id_b = id_b, id_a
            matches = matches[:, ::-1].copy()
        pair_id = id_a * MAX_ID + id_b
        m = np.ascontiguousarray(matches.astype(np.uint32))
        conn.execute(
            "INSERT OR REPLACE INTO matches (pair_id, rows, cols, data) VALUES (?,?,?,?)",
            (pair_id, len(m), 2, m.tobytes())
        )
        inserted += 1

    conn.commit()
    conn.close()
    logger.info(f"  Wrote {inserted} match pairs to database")



def _pycolmap_extract_for_bootstrap(pycolmap, db_path, image_dir, camera_model, single_camera):
    from core.colmap_runner import _pycolmap_extract
    _pycolmap_extract(pycolmap, db_path, image_dir, camera_model, single_camera)


def _run_mapper(db_path, image_dir, sparse, colmap_binary) -> Path:
    """Run mapper via binary or pycolmap fallback."""
    if check_colmap_available(colmap_binary):
        return run_mapper(
            db_path=db_path,
            image_dir=image_dir,
            output_sparse=sparse,
            binary=colmap_binary,
        )
    else:
        logger.warning("COLMAP binary not found — using pycolmap mapper")
        return run_pycolmap_mapper_only(
            db_path=db_path,
            image_dir=image_dir,
            output_sparse=sparse,
        )


def _log_metrics(m: dict):
    logger.info("=" * 50)
    logger.info("  PROPOSED PIPELINE RESULTS")
    logger.info("=" * 50)
    logger.info(f"  Input images:        {m.get('num_input_images', '?')}")
    logger.info(f"  Selected images:     {m.get('num_selected_images', '?')}")
    logger.info(f"  Registered images:   {m.get('num_registered_images', '?')}")
    logger.info(f"  Registration rate:   {m.get('registration_rate', 0):.1%}")
    logger.info(f"  3D points:           {m.get('num_3d_points', '?')}")
    logger.info(f"  Mean reproj. error:  {m.get('mean_reprojection_error', float('nan')):.4f} px")
    logger.info(f"  Mean track length:   {m.get('mean_track_length', 0):.2f}")
    logger.info(f"  Runtime:             {m.get('runtime_seconds', 0):.1f}s")
    logger.info(f"  Depth filtering:     {m.get('depth_filtering_used', False)}")
    logger.info("=" * 50)
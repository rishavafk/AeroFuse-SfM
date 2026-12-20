# ============================================================
# core/database.py
# Lightweight wrapper around the COLMAP SQLite database.
# Allows writing custom keypoints and matches (e.g. from LightGlue)
# into a COLMAP-compatible .db file.
#
# Schema reference: https://colmap.github.io/database.html
# ============================================================

import sqlite3
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# COLMAP constants
MAX_IMAGE_ID = 2_147_483_647  # 2^31 - 1

# Camera models (COLMAP enum values)
CAMERA_MODELS = {
    "SIMPLE_PINHOLE": 0,
    "PINHOLE":        1,
    "SIMPLE_RADIAL":  2,
    "RADIAL":         3,
    "OPENCV":         4,
}

CREATE_CAMERAS_TABLE = """
CREATE TABLE IF NOT EXISTS cameras (
    camera_id    INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    model        INTEGER NOT NULL,
    width        INTEGER NOT NULL,
    height       INTEGER NOT NULL,
    params       BLOB,
    prior_focal_length INTEGER NOT NULL
);
"""

CREATE_IMAGES_TABLE = """
CREATE TABLE IF NOT EXISTS images (
    image_id    INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    name        TEXT    NOT NULL UNIQUE,
    camera_id   INTEGER NOT NULL REFERENCES cameras(camera_id)
);
"""

CREATE_KEYPOINTS_TABLE = """
CREATE TABLE IF NOT EXISTS keypoints (
    image_id INTEGER PRIMARY KEY REFERENCES images(image_id) NOT NULL,
    rows     INTEGER NOT NULL,
    cols     INTEGER NOT NULL,
    data     BLOB
);
"""

CREATE_DESCRIPTORS_TABLE = """
CREATE TABLE IF NOT EXISTS descriptors (
    image_id INTEGER PRIMARY KEY REFERENCES images(image_id) NOT NULL,
    rows     INTEGER NOT NULL,
    cols     INTEGER NOT NULL,
    data     BLOB
);
"""

CREATE_MATCHES_TABLE = """
CREATE TABLE IF NOT EXISTS matches (
    pair_id INTEGER PRIMARY KEY NOT NULL,
    rows    INTEGER NOT NULL,
    cols    INTEGER NOT NULL,
    data    BLOB
);
"""

CREATE_TWO_VIEW_GEOMETRIES_TABLE = """
CREATE TABLE IF NOT EXISTS two_view_geometries (
    pair_id INTEGER PRIMARY KEY NOT NULL,
    rows    INTEGER NOT NULL,
    cols    INTEGER NOT NULL,
    data    BLOB,
    config  INTEGER NOT NULL,
    F       BLOB,
    E       BLOB,
    H       BLOB,
    qvec    BLOB,
    tvec    BLOB
);
"""

CREATE_KEYPOINT_INDEX  = "CREATE UNIQUE INDEX IF NOT EXISTS index_keypoints    ON keypoints(image_id);"
CREATE_DESCRIPTOR_INDEX= "CREATE UNIQUE INDEX IF NOT EXISTS index_descriptors  ON descriptors(image_id);"
CREATE_MATCHES_INDEX   = "CREATE UNIQUE INDEX IF NOT EXISTS index_matches      ON matches(pair_id);"
CREATE_GEO_INDEX       = "CREATE UNIQUE INDEX IF NOT EXISTS index_two_view_geo ON two_view_geometries(pair_id);"


def image_pair_id(id1: int, id2: int) -> int:
    """Compute COLMAP pair_id from two image IDs (id1 < id2)."""
    if id1 > id2:
        id1, id2 = id2, id1
    return id1 * MAX_IMAGE_ID + id2


class COLMAPDatabase:
    """
    Thin wrapper around a COLMAP SQLite database.
    Supports inserting cameras, images, keypoints, and matches.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._conn: Optional[sqlite3.Connection] = None

    # ── Context manager ──────────────────────────────────────────
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()

    # ── Connection management ─────────────────────────────────────
    def open(self):
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._create_tables()

    def close(self):
        if self._conn:
            self._conn.commit()
            self._conn.close()
            self._conn = None

    def _create_tables(self):
        c = self._conn
        c.execute(CREATE_CAMERAS_TABLE)
        c.execute(CREATE_IMAGES_TABLE)
        c.execute(CREATE_KEYPOINTS_TABLE)
        c.execute(CREATE_DESCRIPTORS_TABLE)
        c.execute(CREATE_MATCHES_TABLE)
        c.execute(CREATE_TWO_VIEW_GEOMETRIES_TABLE)
        c.execute(CREATE_KEYPOINT_INDEX)
        c.execute(CREATE_DESCRIPTOR_INDEX)
        c.execute(CREATE_MATCHES_INDEX)
        c.execute(CREATE_GEO_INDEX)
        c.commit()

    # ── Cameras ───────────────────────────────────────────────────
    def add_camera(
        self,
        model: str,
        width: int,
        height: int,
        params: np.ndarray,
        prior_focal_length: bool = True,
        camera_id: Optional[int] = None,
    ) -> int:
        model_id = CAMERA_MODELS.get(model, 2)  # Default SIMPLE_RADIAL
        params_blob = params.astype(np.float64).tobytes()

        if camera_id is None:
            cursor = self._conn.execute(
                "INSERT INTO cameras (model, width, height, params, prior_focal_length) "
                "VALUES (?, ?, ?, ?, ?)",
                (model_id, width, height, params_blob, int(prior_focal_length))
            )
            return cursor.lastrowid
        else:
            self._conn.execute(
                "INSERT OR IGNORE INTO cameras "
                "(camera_id, model, width, height, params, prior_focal_length) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (camera_id, model_id, width, height, params_blob, int(prior_focal_length))
            )
            return camera_id

    def get_camera_id(self, camera_id: int) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT camera_id, model, width, height FROM cameras WHERE camera_id=?",
            (camera_id,)
        ).fetchone()
        if row:
            return {"camera_id": row[0], "model": row[1], "width": row[2], "height": row[3]}
        return None

    # ── Images ────────────────────────────────────────────────────
    def add_image(self, name: str, camera_id: int, image_id: Optional[int] = None) -> int:
        if image_id is None:
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO images (name, camera_id) VALUES (?, ?)",
                (name, camera_id)
            )
            if cursor.lastrowid:
                return cursor.lastrowid
            # Image already exists — fetch id
            return self._conn.execute(
                "SELECT image_id FROM images WHERE name=?", (name,)
            ).fetchone()[0]
        else:
            self._conn.execute(
                "INSERT OR IGNORE INTO images (image_id, name, camera_id) VALUES (?, ?, ?)",
                (image_id, name, camera_id)
            )
            return image_id

    def get_image_id(self, name: str) -> Optional[int]:
        row = self._conn.execute(
            "SELECT image_id FROM images WHERE name=?", (name,)
        ).fetchone()
        return row[0] if row else None

    def get_all_image_ids(self) -> Dict[str, int]:
        rows = self._conn.execute("SELECT name, image_id FROM images").fetchall()
        return {name: img_id for name, img_id in rows}

    # ── Keypoints ─────────────────────────────────────────────────
    def add_keypoints(self, image_id: int, keypoints: np.ndarray):
        """
        keypoints: (N, 2) or (N, 6) float32 array.
        COLMAP expects (N, 6): [x, y, scale, orientation, ?, ?]
        If (N, 2) given, pad with zeros.
        """
        if keypoints.ndim == 1:
            keypoints = keypoints.reshape(-1, 2)

        n = len(keypoints)
        if keypoints.shape[1] == 2:
            pad = np.zeros((n, 4), dtype=np.float32)
            keypoints = np.hstack([keypoints.astype(np.float32), pad])
        else:
            keypoints = keypoints.astype(np.float32)

        self._conn.execute(
            "INSERT OR REPLACE INTO keypoints (image_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (image_id, n, keypoints.shape[1], keypoints.tobytes())
        )

    # ── Descriptors ───────────────────────────────────────────────
    def add_descriptors(self, image_id: int, descriptors: np.ndarray):
        """descriptors: (N, D) uint8 array."""
        descriptors = np.ascontiguousarray(descriptors, dtype=np.uint8)
        n, d = descriptors.shape
        self._conn.execute(
            "INSERT OR REPLACE INTO descriptors (image_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (image_id, n, d, descriptors.tobytes())
        )

    # ── Matches ───────────────────────────────────────────────────
    def add_matches(self, image_id1: int, image_id2: int, matches: np.ndarray):
        """
        matches: (N, 2) int32 array of [keypoint_id_in_image1, keypoint_id_in_image2].
        Ensures image_id1 < image_id2 for pair_id consistency.
        """
        if len(matches) == 0:
            return

        if image_id1 > image_id2:
            image_id1, image_id2 = image_id2, image_id1
            matches = matches[:, ::-1]  # Swap columns

        pair_id = image_pair_id(image_id1, image_id2)
        matches = np.ascontiguousarray(matches, dtype=np.uint32)
        n = len(matches)

        self._conn.execute(
            "INSERT OR REPLACE INTO matches (pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (pair_id, n, 2, matches.tobytes())
        )

    def commit(self):
        self._conn.commit()

"""Deterministic pair difficulty from overlap and sharpness proxies."""
def pair_threshold(overlap_matches: int, sharpness_a: float, sharpness_b: float,
                   base: float = 0.1, strength: float = 0.15,
                   overlap_scale: float = 100.0, sharpness_scale: float = 80.0) -> float:
    if overlap_scale <= 0 or sharpness_scale <= 0:
        raise ValueError("Scales must be positive")
    overlap = min(1.0, max(0.0, overlap_matches / overlap_scale))
    blur = sum(sharpness_scale / (sharpness_scale + max(0.0, x))
               for x in (sharpness_a, sharpness_b)) / 2
    difficulty = (1.0 - overlap + blur) / 2
    return min(1.0, max(0.0, base + strength * difficulty))

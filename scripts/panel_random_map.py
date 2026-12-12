"""Reproducible open maps with clusters and overlapping obstacle shapes."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label, maximum_filter


def _footprint(rng, height: int, width: int, shape: int) -> np.ndarray:
    turns = int(rng.integers(4))
    rows, cols = (width, height) if turns % 2 else (height, width)
    y, x = np.mgrid[:rows, :cols]
    y = (y + 0.5) / rows
    x = (x + 0.5) / cols
    if shape == 0:
        mask = y < rng.uniform(0.52, 0.9)
    elif shape == 1:
        mask = (x < 0.36) | (y < 0.34)
    elif shape == 2:
        mask = ((x > 0.33) & (x < 0.67)) | (y < 0.30)
    elif shape == 3:
        mask = ((x > 0.35) & (x < 0.65)) | ((y > 0.35) & (y < 0.65))
    elif shape == 4:
        mask = ((x - 0.5) / 0.5) ** 2 + ((y - 0.5) / rng.uniform(0.32, 0.49)) ** 2 <= 1
    else:
        mask = (x + y) < 1.0
    if rng.integers(2):
        mask = mask[:, ::-1]
    return np.rot90(mask, turns)


def obstacle_count(blocked: np.ndarray) -> int:
    """Count separate obstacles, excluding the outer map border."""
    return int(label(blocked[1:-1, 1:-1])[1])


def _connected(blocked: np.ndarray, inflation: int) -> bool:
    inflated = maximum_filter(blocked, size=2 * inflation + 1, mode="constant")
    return label(inflated == 0)[1] == 1


def random_obstacle_map(seed: int, inflation: int, size: int = 100) -> np.ndarray:
    """Scatter many obstacles, then add partially overlapping shapes."""
    if not 0 <= seed < 2**32:
        raise ValueError("random map seed must be between 0 and 4294967295")
    margin = 2 * inflation + 2
    if not 0 <= inflation or size - 2 * margin < 60:
        raise ValueError("the search inflation is too large for this random map")
    rng = np.random.default_rng(seed)

    for _ in range(6):
        blocked = np.zeros((size, size), dtype=np.uint8)
        blocked[[0, -1], :] = 1
        blocked[:, [0, -1]] = 1
        anchors = rng.uniform(margin + 8, size - margin - 8, size=(4, 2))
        total = int(rng.integers(20, 24))
        shapes = rng.permutation(np.resize(np.arange(6), total))

        for index, shape in enumerate(shapes):
            # Mix larger landmarks and small obstacles. Clusters and uniformly
            # sampled positions coexist, so open patches are free to vary.
            separate = maximum_filter(blocked, size=3)
            for _ in range(90):
                h, w = rng.integers(10, 19, size=2) if index < 6 else rng.integers(7, 14, size=2)
                mask = _footprint(rng, int(h), int(w), int(shape))
                span = np.array([h, w])
                if rng.random() < .58:
                    centre = rng.normal(anchors[int(rng.integers(len(anchors)))], 12, size=2)
                    pos = np.rint(centre - span / 2).astype(int)
                else:
                    pos = rng.integers(margin, size - margin - span + 1)
                r, c = pos
                if np.any(pos < margin) or np.any(pos + span > size - margin):
                    continue
                window = np.s_[r:r + h, c:c + w]
                if np.any(separate[window][mask]):
                    continue
                candidate = blocked.copy()
                candidate[window] |= mask
                if _connected(candidate, inflation):
                    blocked = candidate
                    break

        if obstacle_count(blocked) < 20:
            continue
        added = 0
        overlay_goal = int(rng.integers(7, 11))
        for _ in range(220):
            h, w = rng.integers(7, 15, size=2)
            mask = _footprint(rng, int(h), int(w), int(rng.integers(6)))
            existing = np.argwhere(blocked[margin:size - margin, margin:size - margin]) + margin
            support = np.argwhere(mask)
            pos = existing[int(rng.integers(len(existing)))] - support[int(rng.integers(len(support)))]
            r, c = pos
            if np.any(pos < margin) or r + h > size - margin or c + w > size - margin:
                continue
            window = np.s_[r:r + h, c:c + w]
            overlap = int(blocked[window][mask].sum())
            if overlap < max(4, len(support) * .18) or overlap > len(support) * .72:
                continue
            candidate = blocked.copy()
            candidate[window] |= mask
            if obstacle_count(candidate) >= 20 and _connected(candidate, inflation):
                blocked = candidate
                added += 1
                if added == overlay_goal:
                    return blocked
    raise ValueError("could not place enough overlapping obstacles at this clearance")

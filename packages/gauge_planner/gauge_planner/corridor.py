"""The convex corridor of a plan: 160 regions in metres, plus their unit-box form."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class CorridorRegion:
    """One convex region of the corridor, all geometry in metres."""

    index: int
    kind: str                       # original | overlap | terminal_copy | copied_*
    centre_m: np.ndarray            # (2,) Gauge reference point
    vertices_m: np.ndarray          # (k, 2) counter-clockwise polygon
    A: np.ndarray                   # (m, 2) unit outward normals: A @ x <= bias
    bias: np.ndarray                # (m,)
    radius_m: float                 # boundary distance at the centre

    @property
    def area_m2(self) -> float:
        vertices = np.asarray(self.vertices_m, dtype=np.float64)
        if len(vertices) < 3:
            return 0.0
        x, y = vertices[:, 0], vertices[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    def contains(self, points_m: Any, tol: float = 1e-9) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points_m, dtype=np.float64))
        return np.all(points @ self.A.T <= self.bias + tol, axis=1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": int(self.index),
            "kind": self.kind,
            "centre_m": [round(float(v), 6) for v in self.centre_m],
            "radius_m": round(float(self.radius_m), 6),
            "area_m2": round(self.area_m2, 6),
            "vertices_m": [[round(float(x), 6), round(float(y), 6)] for x, y in self.vertices_m],
            "halfspaces": {"A": [[round(float(a), 6) for a in row] for row in self.A],
                           "bias": [round(float(b), 6) for b in self.bias]},
        }


@dataclass
class Corridor:
    """The 160-region sequence a plan is constrained to."""

    regions: List[CorridorRegion]
    stations_m: np.ndarray              # (80, 2) guide stations, metres
    A_unit: np.ndarray                  # (160, m, 2) unit-box halfspaces the network saw
    bias_unit: np.ndarray               # (160, m)
    centre_unit: np.ndarray             # (160, 2)
    mask_unit: np.ndarray               # (160, m) bool

    @classmethod
    def from_sequence(cls, sequence, stations_m: np.ndarray,
                      unit_arrays: Sequence[np.ndarray], scale: float = 1.0,
                      origin: Sequence[float] = (0.0, 0.0)) -> "Corridor":
        """Build from a `RegionSequence` in map metres, then move it to the world frame.

        The region sequence lives in the map frame, whose lower-left corner is the
        origin of the pixel grid. `frame_shift` is the world coordinate of that
        corner, so `world = map + frame_shift`; a halfspace `A x <= bias` in the
        map frame becomes `A x <= bias + A . frame_shift` in the world frame.
        """
        A_unit, bias_unit, centre_unit, mask_unit = (np.asarray(a) for a in unit_arrays)
        factor = float(scale)
        shift = np.asarray(origin, dtype=np.float64).reshape(2)
        regions = [
            CorridorRegion(index=index, kind=str(getattr(region, "kind", "region")),
                           centre_m=(np.asarray(region.centre, dtype=np.float64) * factor
                                     + shift),
                           vertices_m=(np.asarray(region.vertices, dtype=np.float64) * factor
                                       + shift),
                           A=np.asarray(region.A, dtype=np.float64),
                           bias=(np.asarray(region.bias, dtype=np.float64) * factor
                                 + np.asarray(region.A, dtype=np.float64) @ shift),
                           radius_m=float(getattr(region, "radius", 0.0)) * factor)
            for index, region in enumerate(sequence.regions)
        ]
        return cls(regions=regions, stations_m=np.asarray(stations_m, dtype=np.float64),
                   A_unit=A_unit, bias_unit=bias_unit, centre_unit=centre_unit,
                   mask_unit=mask_unit)

    def __len__(self) -> int:
        return len(self.regions)

    def polygons(self) -> List[np.ndarray]:
        """One (k, 2) vertex array per region, all metres."""
        return [region.vertices_m for region in self.regions]

    def contains(self, trajectory_m: Any, tol: float = 1e-9) -> np.ndarray:
        """Which trajectory points sit inside their own region (point i in region i)."""
        points = np.asarray(trajectory_m, dtype=np.float64)
        count = min(len(points), len(self.regions))
        inside = np.zeros(count, dtype=bool)
        for index in range(count):
            inside[index] = bool(self.regions[index].contains(points[index][None, :], tol=tol)[0])
        return inside

    def to_dict(self, map_summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "count": len(self.regions),
            "regions": [region.to_dict() for region in self.regions],
            "stations_m": [[round(float(x), 6), round(float(y), 6)] for x, y in self.stations_m],
        }
        if map_summary is not None:
            payload["map"] = map_summary
        return payload

    def to_geojson(self) -> Dict[str, Any]:
        features = []
        for region in self.regions:
            ring = [[round(float(x), 6), round(float(y), 6)] for x, y in region.vertices_m]
            if ring and ring[0] != ring[-1]:
                ring.append(ring[0])
            features.append({"type": "Feature",
                             "properties": {"index": region.index, "kind": region.kind,
                                            "area_m2": round(region.area_m2, 6),
                                            "radius_m": round(float(region.radius_m), 6)},
                             "geometry": {"type": "Polygon", "coordinates": [ring]}})
        return {"type": "FeatureCollection", "features": features}

    def save(self, directory: str | Path,
             map_summary: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        json_path = directory / "corridor.json"
        geojson_path = directory / "corridor.geojson"
        json_path.write_text(json.dumps(self.to_dict(map_summary), indent=2, ensure_ascii=False),
                             encoding="utf-8")
        geojson_path.write_text(json.dumps(self.to_geojson(), indent=1, ensure_ascii=False),
                                encoding="utf-8")
        return {"corridor_json": str(json_path), "corridor_geojson": str(geojson_path)}

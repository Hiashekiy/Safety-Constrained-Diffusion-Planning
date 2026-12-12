"""Vendored ray-initialised ellipse module (ray_iris).

Self-contained: numpy and torch only, no import of Neural-IRIS or src.neural_iris.
Every public entry point is re-exported here so callers import from the package root.
"""

from .geometry import (
    cand_centers,
    d_eff_from_ranges,
    direction_target,
    extract_obstacle_boundary_points,
    get_ellipse_points,
    parse_neural_iris_output,
    ray_feature_map,
    render_soft_ellipse_mask,
    sample_scalar,
)
from .metrics import ellipse_cell_min_quadratic, ellipse_collision_flags
from .model import RayEllipseNet, out_to_vector
from .rays import cast_rays
from .runtime import (
    infer_ray_region_batch,
    infer_ray_region_batch_ex,
    infer_ray_region_halfspaces,
    load_ray_model,
)
from .safe_region import generate_safe_region

__all__ = [
    "cast_rays",
    "d_eff_from_ranges",
    "cand_centers",
    "ray_feature_map",
    "direction_target",
    "sample_scalar",
    "RayEllipseNet",
    "out_to_vector",
    "ellipse_collision_flags",
    "ellipse_cell_min_quadratic",
    "load_ray_model",
    "infer_ray_region_batch",
    "infer_ray_region_batch_ex",
    "infer_ray_region_halfspaces",
    "generate_safe_region",
    "render_soft_ellipse_mask",
]

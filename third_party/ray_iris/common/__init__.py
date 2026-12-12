"""Geometry shared by both algorithms."""
from .ellipse import (
    AXIS_EPSILON_CELLS,
    ellipse_from_vector,
    ellipse_points,
    ellipse_quadratic,
    quadratic_form,
    render_soft_ellipse_mask,
    sample_scalar,
    soft_ellipse_mask,
    unit_ellipse_template,
    ellipse_template_points,
    vector_from_ellipse,
)
from .halfspaces import (
    constraints_to_vertices,
    generate_safe_region,
    points_in_halfspaces,
    polygon_area,
)
from .metrics import (
    ellipse_center_safe_flags,
    ellipse_collision_flags,
    ellipse_errors,
    ellipse_iou,
    evaluate_predictions,
    make_grid,
)
from .raster import (
    crop_padded_patch,
    distance_field_cells,
    obstacle_boundary_points,
    resample_occupancy_patch,
)
from .rays import cast_rays, cast_rays_batch, cast_rays_detail

__all__ = [
    "AXIS_EPSILON_CELLS",
    "cast_rays",
    "cast_rays_batch",
    "cast_rays_detail",
    "constraints_to_vertices",
    "crop_padded_patch",
    "distance_field_cells",
    "ellipse_center_safe_flags",
    "ellipse_collision_flags",
    "ellipse_errors",
    "ellipse_from_vector",
    "ellipse_iou",
    "ellipse_points",
    "ellipse_quadratic",
    "ellipse_template_points",
    "evaluate_predictions",
    "generate_safe_region",
    "make_grid",
    "obstacle_boundary_points",
    "points_in_halfspaces",
    "polygon_area",
    "quadratic_form",
    "render_soft_ellipse_mask",
    "resample_occupancy_patch",
    "sample_scalar",
    "soft_ellipse_mask",
    "unit_ellipse_template",
    "vector_from_ellipse",
]

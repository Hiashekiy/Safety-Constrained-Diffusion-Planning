"""DiPPeR inference reproduction (ROS-free).

Public surface:
    DiPPERPolicy        -- the two-module network (ResNet-18 encoder + 1-D U-Net)
    load_policy         -- strict checkpoint loader with an actionable mismatch report
    DDPMSchedule        -- squaredcos_cap_v2 DDPM schedule and ancestral step
    MapSpec, load_map   -- occupancy-map decoding and world/pixel transforms
    plan                -- the sampling loop (endpoint clamping included)
    evaluate_path       -- collision / clearance / smoothness of a plan
    render_path         -- figure output
"""

from .checkpoint import (
    REFERENCE_PARAM_COUNT,
    CheckpointMismatch,
    compare_state_dict,
    load_policy,
    load_state_dict,
    parameter_count,
)
from .metrics import PathMetrics, clearance_field, evaluate_path, resample_path
from .nets import DiPPERPolicy, ConditionalUnet1D, build_nets
from .planner import PlanOutput, estimate_path_steps, plan, plan_global
from .preprocess import (
    ENCODINGS,
    IMAGE_SCALES,
    MapSpec,
    detect_encoding,
    load_cost_map,
    load_map,
    normalized_to_world,
    scale_image,
    to_cost,
    world_to_normalized,
)
from .schedule import DDPMSchedule
from .viz import render_grid, render_path

__all__ = [
    "CheckpointMismatch",
    "ConditionalUnet1D",
    "DDPMSchedule",
    "DiPPERPolicy",
    "ENCODINGS",
    "IMAGE_SCALES",
    "MapSpec",
    "PathMetrics",
    "PlanOutput",
    "REFERENCE_PARAM_COUNT",
    "build_nets",
    "clearance_field",
    "compare_state_dict",
    "detect_encoding",
    "estimate_path_steps",
    "evaluate_path",
    "load_cost_map",
    "load_map",
    "load_policy",
    "load_state_dict",
    "normalized_to_world",
    "parameter_count",
    "plan",
    "plan_global",
    "render_grid",
    "render_path",
    "resample_path",
    "scale_image",
    "to_cost",
    "world_to_normalized",
]

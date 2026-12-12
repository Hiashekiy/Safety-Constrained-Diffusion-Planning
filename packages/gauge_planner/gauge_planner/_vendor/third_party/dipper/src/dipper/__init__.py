"""DiPPeR inference reproduction (ROS-free).

Only the parts this project uses are kept: the network, the weight loader, the
map decoding and the DDPM schedule. The reproduction's own sampling loop
(`planner`), path metrics, figures and CLI were removed - they are not part of
the upstream DiPPeR code (`RPL-CS-UCL/DiPPER_code_public`) and nothing here
imports them.

Public surface:
    DiPPERPolicy        -- the two-module network (ResNet-18 encoder + 1-D U-Net)
    load_policy         -- strict checkpoint loader with an actionable mismatch report
    DDPMSchedule        -- squaredcos_cap_v2 DDPM schedule and ancestral step
    MapSpec, load_map   -- occupancy-map decoding and world/pixel transforms
"""

from .checkpoint import (
    REFERENCE_PARAM_COUNT,
    CheckpointMismatch,
    compare_state_dict,
    load_policy,
    load_state_dict,
    parameter_count,
)
from .nets import DiPPERPolicy, ConditionalUnet1D, build_nets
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

__all__ = [
    "CheckpointMismatch",
    "ConditionalUnet1D",
    "DDPMSchedule",
    "DiPPERPolicy",
    "ENCODINGS",
    "IMAGE_SCALES",
    "MapSpec",
    "REFERENCE_PARAM_COUNT",
    "build_nets",
    "compare_state_dict",
    "detect_encoding",
    "load_cost_map",
    "load_map",
    "load_policy",
    "load_state_dict",
    "normalized_to_world",
    "parameter_count",
    "scale_image",
    "to_cost",
    "world_to_normalized",
]

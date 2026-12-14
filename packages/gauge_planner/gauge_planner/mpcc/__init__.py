"""Model predictive contouring controller (MPCC) package.

Public entry point::

    from mpcc import MPCCController

HPIPM itself is imported lazily inside :mod:`mpcc.solver`, so importing this
package stays possible on machines without the bindings.  The rest of the
package only depends on NumPy.
"""

from .types import (
    Command, VehicleState, ControlRequest,
    ControllerConfig,
    ControllerState,
    ControlResult,
    Corridor,
    MPCCRequest,
    Reason,
    Region,
    StepDebug,
)
from .path import (
    InvalidPlan,
    NormalizedCorridor,
    NormalizedRegion,
    Polyline,
    RegionPlan,
    interval_violation,
    normalise_corridor,
    plan_regions,
    speed_profile,
)
from .solver import SolveOutcome, solve_hold, solve_tracking
from .controller import MPCCController

__all__ = [
    "Command", "VehicleState", "ControlRequest",
    "ControllerConfig",
    "ControllerState",
    "ControlResult",
    "Corridor",
    "InvalidPlan",
    "MPCCController",
    "MPCCRequest",
    "NormalizedCorridor",
    "Polyline",
    "Reason",
    "Region",
    "RegionPlan",
    "SolveOutcome",
    "StepDebug",
    "interval_violation",
    "normalise_corridor",
    "plan_regions",
    "solve_hold",
    "solve_tracking",
    "speed_profile",
]

"""iris_region: one convex safe-region library for the two Neural-IRIS algorithms.

The shared geometry lives in ``iris_region.common``; each algorithm keeps its own
model, features, loss, config and training entry:

* ``free_center`` regresses the ellipse centre directly from the occupancy patch.
* ``ray_center`` restricts the centre to one of R rays through the patch centre.

Both are reached through ``load_predictor`` and return ``Region`` objects.
"""
from .region import Region, RegionError, make_region
from .predictor import Predictor, load_predictor

__version__ = "1.1.0"

ALGORITHMS = ("free_center", "ray_center")

__all__ = [
    "ALGORITHMS",
    "Predictor",
    "Region",
    "RegionError",
    "load_predictor",
    "make_region",
    "__version__",
]

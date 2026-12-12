# ray_iris

Self-contained packaging of the ray-initialised ellipse region module. One square
occupancy patch in, one inscribed ellipse plus a convex safe region out.

The ellipse centre is restricted to one of 32 rays through the patch centre. The
network scores the rays, predicts the position along the selected ray, and the centre is
`cand[argmax(pi)]` rather than an expectation, so the decoded centre always lies on a
ray. Weights: `models/ray_ellipse_net_safe.pth` (fine-tuned checkpoint, argmax(pi)
decode).

## Install and import

```python
import sys
sys.path.insert(0, r"<repo>/third_party")
import ray_iris
```

The package depends on numpy and torch only. The resnet18 backbone is expressed with
`torch.nn` alone, so torchvision is not required at import or inference time.

## Quick start

```python
import numpy as np
import ray_iris

patch = np.zeros((128, 128), dtype=np.uint8)     # 1 = blocked, cell (row i, col j) at (x, y) = (j, i)
patch[40:90, 20:45] = 1

A, b, P, c = ray_iris.infer_ray_region_halfspaces(patch, patch_size=128, device="cpu")
print(A.shape, b.shape, P.shape, c)              # halfspaces A @ x <= b, ellipse form P, centre c
```

Batch and detailed forms:

- `infer_ray_region_batch(masks, patch_size=128, ...) -> (A_list, b_list, P_list, c_list)`
  with `None` entries for degenerate inputs, the same shape contract as the baseline
  Neural-IRIS helper.
- `infer_ray_region_batch_ex(...)` adds `feasible`, `index`, `pi` and `vec` from the
  contract 5.1 safety filter.
- `load_ray_model(path=None, device=None)` returns the cached eval-mode model.

## Coordinate convention

Cell (row i, column j) covers `[j-0.5, j+0.5) x [i-0.5, i+0.5)`, so integer coordinates
sit at cell centres and the patch centre is `(W/2, H/2)`. Anything outside the patch
counts as blocked. Ranges are in cells; `d_eff = clamp(ranges - ray_margin_cells, min=0)`
with `ray_margin_cells` read from `config.json`.

## Decode

`config.json` sets `decode.default = "argmax_pi"`, so the filter is off by default. Pass
`safety_filter=True` to test every candidate with the exact quadratic-form collision
criterion (`ellipse_collision_flags`) and keep the collision-free candidate with the
largest `pi`, falling back to `argmax(pi)` with `feasible=False` when all candidates
collide.

## Files

- `rays.py`: supercover DDA ray casting on a 2-D occupancy grid.
- `geometry.py`: patch geometry, ray feature map, ellipse sampling and the soft mask.
- `model.py`: `RayEllipseNet` and `out_to_vector`.
- `metrics.py`: exact ellipse/cell collision tests and the evaluation metrics.
- `runtime.py`: cached loader and the batch inference entry points.
- `safe_region.py`: separating halfspaces around the obstacle boundary points.
- `config.json`: deployment configuration (`data`, `model`, `decode`).
- `PROVENANCE.md`: source paths, copy date and weight checksum.

The training loss (`ray_loss.py` in the source project) is not packaged: inference does
not need it. `render_soft_ellipse_mask` is kept in `geometry.py` because the metrics
module uses it.

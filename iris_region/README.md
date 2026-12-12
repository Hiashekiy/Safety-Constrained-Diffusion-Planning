# iris_region

**English** | [中文](README.zh-CN.md)

Fast obstacle-free convex region generation for local trajectory planning.

`iris_region` grows out of the Neural-IRIS work on ellipse safe regions: it wraps the two
region algorithms that used to live apart in this project into one library. Give it a 128×128
local occupancy patch and one station, and it returns an inscribed ellipse plus the separating
half-spaces of a collision-free convex region

$$\mathcal{P}=\{x\in\mathbb{R}^2 \mid Ax\le b\}$$

in world metres, ready to be used as linear safety constraints in a trajectory optimiser. The
classical IRIS-style iteration is replaced by one network forward pass plus an analytic
half-space construction, so a region costs milliseconds instead of an online optimisation loop.

Full documentation: [`docs/library.md`](docs/library.md). Experiment write-up:
[`docs/ray_experiment_report.md`](docs/ray_experiment_report.md).

## What you get

| | |
| --- | --- |
| Input | one 128×128 occupancy patch (1 = obstacle), or a whole map plus $N$ station positions |
| Output | one `Region` per station: centre, two semi-axes, angle, half-spaces $(A, b)$ with $Ax\le b$, polygon vertices, area, `station_inside` |
| Algorithms | `free_center` (direct centre regression) and `ray_center` (centre constrained to one of 32 rays) |
| Units | metres everywhere, with a parallel set of patch-cell fields so no caller converts by hand |
| Runtime | CPU or CUDA; batch, thread and half-precision switches in one config block |

## Layout

```text
iris_region/                    project directory
├── iris_region/                the package: common/ free_center/ ray_center/ region.py
│                               predictor.py accelerate.py cli.py
├── models/                     free_center.pth  ray_center.pth
├── tools/                      build_dataset.py  build_ray_features.py  visualize_dataset.py
│                               build_vendored_snapshot.py
├── docs/                       library.md  ray_experiment_report.md  ray_contract.md
├── data/                       iris-dataset (patches, labels, splits) and ray-cache (sdf, rays)
└── tests/                      test_common  test_free_center  test_ray_center  test_predictor
```

`third_party/iris_region/` is not part of this tree. It is the deployed copy the workspace
runs: the `iris_region` package extracted from the built wheel
(`dist/iris_region-1.1.0-py3-none-any.whl`), imported by
`src/safety_diffusion/sampling/ray_iris_adapter.py`. `third_party/ray_iris/` stays next to it as
the frozen single-algorithm reference snapshot; `tools/build_vendored_snapshot.py` regenerates
that snapshot, and `--check` only reports drift and writes nothing.

## Installation

Python 3.10 was used for every measurement here. Run the commands from the project directory
`iris_region/`. To import the package from another directory, put the project directory
`iris_region/` on `PYTHONPATH`, not its parent: the nested `iris_region/` subdirectory is the
package itself, while the workspace root only exposes the project directory, which has no
`__init__.py` and therefore yields a namespace package without `load_predictor`.

```bash
pip install -r requirements.txt
```

`requirements.txt` pins numpy, scipy, matplotlib, tqdm, opencv-python, torch, torchvision, cvxpy
and osqp. Only four of them matter for the library itself: **numpy, torch, torchvision** (the
backbone is `resnet18`) and **scipy**. The batch path converts half-spaces to vertices with
its own pairwise-intersection kernel; scipy is only used by the single-region helper
`make_region`. matplotlib, tqdm, cvxpy and osqp belong
to the dataset tools. For CUDA builds install torch and torchvision from the official index:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Install and use

`pyproject.toml` describes the distribution `iris-region` with import name `iris_region`. Build the
wheel into `dist/` or take the one already there, then install it into any environment:

```bash
pip install dist/iris_region-1.1.0-py3-none-any.whl
iris-region --help
```

The wheel bundles `iris_region/assets/models/free_center.pth` and
`iris_region/assets/models/ray_center.pth`, 86 MB together, so an installed copy needs no repository
next to it. It bundles no dataset either: `data/` never enters the artefact, and `tests/` stays out
as well. Declared dependencies are numpy, torch, torchvision and scipy.

```python
import iris_region

predictor = iris_region.load_predictor("ray_center")
regions = predictor.predict_trajectory(occupancy, stations, resolution_metres_per_cell=0.25)
print(predictor.describe()["checkpoint_source"])  # "package" when the bundled weight is used
```

The command line is installed too, reachable as the `iris-region` script or as `python -m iris_region`:

```bash
python -m iris_region predict --algorithm free_center --dataset patches.npz --limit 4
```

### Where the weights come from

`iris_region.assets.resolve_weights` tries four places in this order and reports the winner as
`checkpoint_source` in `describe()`:

1. the `checkpoint=` argument of `load_predictor` or `Predictor`,
2. `IRIS_REGION_FREE_CENTER_CHECKPOINT` or `IRIS_REGION_RAY_CENTER_CHECKPOINT`, picked by algorithm,
3. the bundled `iris_region/assets/models/*.pth`,
4. `models/*.pth` of a source checkout, a branch that does not exist inside an installed wheel.

When none of them resolves, the library raises `RegionError` and the message names the argument and
both variables. To point an installation at weights trained elsewhere:

```bash
export IRIS_REGION_RAY_CENTER_CHECKPOINT=/data/runs/ray_center.pth   # bash
$env:IRIS_REGION_RAY_CENTER_CHECKPOINT = "D:\runs\ray_center.pth"   # PowerShell
```

## Quick start

Four CLI subcommands, all thin wrappers over the library:

```bash
# predict: one Region per patch, first 4 of the test split
python -m iris_region predict --algorithm ray_center \
    --dataset data/iris-dataset/splits/test_iris.npz --limit 4

# train: forwards to that algorithm's own train.py, hyper-parameters from --config
python -m iris_region train --algorithm ray_center \
    --config iris_region/ray_center/config.json

# evaluate: shared metrics on one split
python -m iris_region evaluate --algorithm free_center --split test --limit 200

# benchmark: stations/s for serial vs batched
python -m iris_region benchmark --algorithm ray_center --stations 80 --repeat 1
```

In your own code:

```python
from iris_region import load_predictor

predictor = load_predictor(algorithm="ray_center", device="cpu")

# patches: (N, 128, 128) uint8, 1 = obstacle. One Region per patch, in patch cells.
regions = predictor.predict_regions(patches)   # 256 per forward by default

# or give it a whole map and N stations in metres: it crops, batches and converts back
regions = predictor.predict_trajectory(occupancy, positions_metres,
                                       resolution_metres_per_cell=0.25,
                                       crop_metres=2.0, batch_size=80)

for region in regions:
    A, b = region.halfspaces        # metres, A @ x <= b, one inequality per row
    print(region.center_metres, region.semi_axis_major_metres, region.area_square_metres)
```

`crop_metres` is a **half** extent: 2.0 means a $4\times4$ m window resampled to 128 cells, so one
patch cell is 2 × 2.0 / 128 m. `predict_regions` receives already-cropped patches with no metric
information, so it reports 1 cell = 1 m; `predict_trajectory` is the metric entry point.

## Which algorithm

Both share the input, the output type, the geometry code and the config layout. They differ in
where the ellipse centre comes from.

- `free_center` regresses the centre offset $(\Delta x, \Delta y)$ directly and emits
  $[dx, dy, a, b, \sin\theta, \cos\theta]$.
- `ray_center` casts 32 equiangular rays from the patch centre, places one candidate centre per
  ray at $q_j = O + \alpha\, d_j\, u_j$ with $d_j = \mathrm{clamp}(r_j - 1, 0)$, scores the
  candidates with $\pi_j$ and returns $q_{\arg\max\pi}$. The centre therefore always lands on a
  free cell, by construction and independent of training.

Measured on the same 11,986-sample test split with $\arg\max$ decoding and one exact
ellipse/obstacle criterion:

| Algorithm | Weights | Centre safe | IoU | Centre error | Axis error | Angle error | Collision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `free_center` | `models/free_center.pth` | 99.98% | 83.34% | 2.53 px | 1.61 px | 8.48° | 16.84% |
| `ray_center` | `models/ray_center.pth` | 100.00% | 79.00% | 3.84 px | 1.70 px | 9.33° | 20.57% |

- Pick `ray_center` when the centre must never sit inside an obstacle. The guarantee is
  structural, not learned, and needs no post-filter.
- Pick `free_center` when label fidelity matters more: 4.34 IoU points better and 1.31 px less
  centre error, at the cost of 0.02% unsafe centres and no mechanism to catch them.
- `ray_center` can additionally run the exact safety filter (`decode = "safety_filter"` in its
  config): every one of the 32 candidates is tested against the obstacles and the collision-free
  candidate with the largest $\pi$ wins. Collision drops from 20.57% to 6.23% and IoU rises to
  79.60%, at 3.04 ms/sample on CPU. It is off by default.

## Acceleration

Three switches live in each algorithm config under `accelerate`:

| Switch | Effect | Measurement |
| --- | --- | --- |
| `batch_size` | samples per network forward, default 256 | works: 80 stations on CPU went from 101.6 to 165.6 station/s (1.63×) end to end when batching was introduced. 256 random patches, CPU, best of two: default 1.20 s against 1.32 s at 64 (1.10×). Phase one measured 2.2× to 2.9× on a GPU |
| `ray_workers` | threads for the ray casting, default 1 | does not work: 8 threads alone gave 0.97×, and with batching 1.56×, below batching alone. `cast_rays` is NumPy scalar work and the threading overhead eats the gain, so the default is serial and the switch stays only for experiments |
| `half_precision` | `torch.autocast(float16)` on CUDA | limited: the gain was inside the noise band in phase one. It never applies on CPU, because `autocast_context` only opens for cuda devices, and it defaults to `false` |

Tune `batch_size` first. Ray casting is a small share of the 80-station call; the batching win
comes from the network.

## Region and units

`Region` carries the same geometry twice: `center_metres`, `semi_axis_major_metres`,
`semi_axis_minor_metres`, `angle_rad`, `halfspaces`, `vertices_metres`,
`area_square_metres` for the planner, and `center_cells`, `semi_axis_major_cells`,
`semi_axis_minor_cells` for the patch frame. The semi-axes come back sorted by length, so
`semi_axis_major_metres` is always the longer one regardless of the training label convention.
`halfspaces` is the authoritative boundary: rows are unit normals, so `bias` is a metric
distance. Field-by-field reference and the unit rules: [`docs/library.md`](docs/library.md).

## Data, weights and the deployment snapshot

- `data/iris-dataset/` holds `full_iris_dataset.npz`, `filtered_iris_dataset.npz` and the
  three splits; `data/ray-cache/` holds the sdf and rays sidecar features that `ray_center`
  training reads. Both are fixed assets, so the filter and split scripts were removed.
- `models/free_center.pth` and `models/ray_center.pth` are the two frozen checkpoints. The four
  intermediate training snapshots were deleted once their content was confirmed to be carried by
  these two (matching md5).
- Neither the training scripts nor the library keep per-epoch weights any more: only the best
  checkpoint is written, plus a `last` snapshot that `ray_center/train.py` rewrites every
  `train.save_every` epochs, which is what the fine-tune run leaves behind.
- `third_party/iris_region/` is the deployment copy the main project imports through
  `src/safety_diffusion/sampling/ray_iris_adapter.py`; it is the package extracted from the
  wheel, so replacing it means reinstalling the wheel, not editing files in place.
- `third_party/ray_iris/` is the frozen ray-only reference snapshot. The geometry test still
  imports its `rays` module, so it stays in the tree. It is generated, not hand-edited:

```bash
python tools/build_vendored_snapshot.py           # regenerate
python tools/build_vendored_snapshot.py --check   # report drift only
```

  The adapter's default backend is `ray_iris`. `GAUGE_IRIS_BACKEND=neural_iris` still selects the
  older Neural-IRIS model, which now resolves to `third_party/Neural-IRIS`. The generated snapshot
  reproduces the pre-generation outputs on 20 stations bit for bit, including the half-space face
  counts.

## Ray-initialised centre: results and limits

The full write-up, formulas and attribution are in
[`docs/ray_experiment_report.md`](docs/ray_experiment_report.md). The table above is the summary;
these are the conclusions that came with it.

- Centre safety is structural for both ray rows: ray lengths are clipped to free space and a
  1-cell margin is kept, so the result does not depend on training. The baseline is 99.98%, not
  100%.
- Safety fine-tuning started from the 200-epoch weights and trained 40 more epochs at
  $5\times10^{-5}$, with `lambda_coll` raised from 2 to 5 and `w_area` lowered from 0.05 to
  0.02. It buys 10.09 collision points (30.66% to 20.57%) and pays 1.68 IoU points (80.68% to
  79.00%) plus 0.31 px of centre error (3.53 px to 3.84 px).
- The optional filter takes the reported collision rate from 20.57% to 6.23% and IoU from 79.00%
  to 79.60%, with `feasible=True` for 93.77% of the samples. It cannot go below the candidate-set
  floor: 747 test samples have all 32 candidates in collision, which is exactly the rate it still
  reports.
- The filter is a per-sample Python loop: 36.49 s for the whole test set, 3.04 ms/sample, against
  0.1493 ms/sample for the forward pass. Vectorise it before putting it in a closed loop.
- Centre error is 3.84 px against a reachable bound of 0.83 px, the mean perpendicular distance
  from the label centre to the nearest ray. Ray initialisation buys a provable centre safety
  guarantee at the cost of centre accuracy, and no amount of training removes that gap.
- `ray_workers` buys nothing: 8 threads alone gave 0.97x and threads on top of batching 1.56x,
  below batching alone, because the bottleneck is the serial NumPy half-space construction and
  ray casting, not the degree of parallelism. Tune `batch_size` instead.

This repository ships no figures: the plots produced during the experiment were removed on request, and the numbers they illustrated are all in the tables of this README and of `docs/ray_experiment_report.md`.

## Tests

```bash
python -m pytest tests -q
```

53 tests pass and none is skipped. The parity gates no longer depend on the removed
`src/neural_iris` tree: the region parity is checked against `tests/data/parity_baseline.npz`,
frozen on 2026-12-12 from output that had already been verified bit for bit, and `free_center`
additionally against the vendored original under `third_party/Neural-IRIS`.

## Documentation

| Document | Content |
| --- | --- |
| [`docs/library.md`](docs/library.md) | structure, algorithm choice, every config key, acceleration numbers, CLI, `Region` fields, unit conventions, known limits |
| [`docs/ray_experiment_report.md`](docs/ray_experiment_report.md) | the ray-centre experiment: training curves, test results, diagnostics |
| [`docs/iris_region_contract.md`](docs/iris_region_contract.md) | frozen directory, naming and interface contract |
| [`docs/ray_contract.md`](docs/ray_contract.md) | frozen ray-algorithm interface from the experiment |

## Citation

If this work is helpful to your research, please cite:

```bibtex
@misc{neural_iris,
  title  = {Neural-IRIS: Fast Obstacle-Free Convex Region Generation for Local Trajectory Planning},
  author = {to be added},
  year   = {2026},
  note   = {Replace with the official citation once the paper is published}
}
```

## License

This project is released under the [MIT License](LICENSE).

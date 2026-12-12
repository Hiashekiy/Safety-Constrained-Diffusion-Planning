# Provenance

Copied on 2026-12-12 from `Neural-IRIS/` in this repository (source project: Neural-IRIS,
src/neural_iris). The vendored copy is read-only for inference use; changes made during
packaging are listed per file.

| vendored file | source | change on copy |
| --- | --- | --- |
| `rays.py` | `Neural-IRIS/src/neural_iris/rays.py` | none (byte-identical) |
| `safe_region.py` | `Neural-IRIS/src/neural_iris/safe_region.py` | none (byte-identical) |
| `metrics.py` | `Neural-IRIS/src/neural_iris/ray_metrics.py` | none (byte-identical, `from .geometry import` already package-relative) |
| `geometry.py` | `Neural-IRIS/src/neural_iris/geometry.py` plus `Neural-IRIS/src/neural_iris/ray_geometry.py` | merged into one module (geometry.py had a bare `import numpy/torch` header, ray_geometry.py its own docstring and imports); function bodies unchanged |
| `model.py` | `Neural-IRIS/src/neural_iris/ray_model.py` | `from .ray_geometry` repointed to `from .geometry`; the torchvision `resnet18` constructor replaced by `_BasicBlock`/`_make_layer`/`_resnet18_backbone`, which build the same stages with `torch.nn` and the same parameter and buffer names, so the checkpoint still loads strictly; `feat_dim` now comes from `_FEAT_DIM = 512` |
| `runtime.py` | `Neural-IRIS/src/neural_iris/ray_runtime.py` | `from .ray_geometry`/`.ray_metrics`/`.ray_model` repointed to `.geometry`/`.metrics`/`.model`; `_ROOT` replaced by `_PKG_DIR`, so the default weights are `models/ray_ellipse_net_safe.pth` and the config is `config.json` inside this package; one docstring mention renamed |
| `config.json` | `Neural-IRIS/config/ray_config.json` | keeps only `data`, `model`, `decode`; `loss`, `train`, `eval`, `finetune` dropped as training-only |
| `__init__.py` | new | package surface, `__all__` only |
| `README.md` | new | usage |
| `PROVENANCE.md` | new | this file |

Not copied: `ray_loss.py` (training only).

## Weights

| vendored path | source path | bytes | sha256 |
| --- | --- | --- | --- |
| `models/ray_ellipse_net_safe.pth` | `Neural-IRIS/models/ray_ellipse_net_safe.pth` | 45511673 | `fa23e5942ac839982e13f2c01763ade673aa2fd603684b83f6e456dfcfb97a43` |

The checkpoint is the fine-tuned model; the runtime decodes with `argmax(pi)`, which
matches `decode.default` in `config.json`.

## Dependencies

numpy and torch only. No scipy, cvxpy or matplotlib import exists in this package.

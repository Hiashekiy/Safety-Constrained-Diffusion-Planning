"""Where the frozen weights come from.

One algorithm's weights are resolved in this order, first hit wins:

1. the checkpoint argument of load_predictor / Predictor;
2. the algorithm's environment variable, IRIS_REGION_FREE_CENTER_CHECKPOINT or
   IRIS_REGION_RAY_CENTER_CHECKPOINT;
3. the copy bundled inside the wheel, iris_region/assets/models/<algorithm>.pth;
4. the repository copy, models/<algorithm>.pth (or the path the algorithm's own
   config.json declares, which is relative to the project directory iris_region/);
5. RegionError naming the three ways to point at weights.

Step 3 goes through importlib.resources instead of __file__, so it also resolves when the
package is imported from a zip or from anything else that is not a plain directory. Step 4 is
the only place that uses __file__: by definition it looks at the repository around the package,
which exists only in a source checkout.
"""
from __future__ import annotations

import contextlib
import os
from typing import Dict, Optional, Tuple

from importlib.resources import as_file, files

from .region import RegionError

ALGORITHMS = ("free_center", "ray_center")

ENV_VARS: Dict[str, str] = {
    "free_center": "IRIS_REGION_FREE_CENTER_CHECKPOINT",
    "ray_center": "IRIS_REGION_RAY_CENTER_CHECKPOINT",
}

FILENAMES: Dict[str, str] = {
    "free_center": "free_center.pth",
    "ray_center": "ray_center.pth",
}

#: Directory inside the installed package that holds the bundled weights.
PACKAGE_ASSET_DIRECTORY = "assets/models"

# as_file() extracts a zip-packaged asset into a temporary directory; holding the context
# open for the whole process keeps that file readable when torch.load runs later on.
_ASSET_CONTEXTS = contextlib.ExitStack()

_REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _known(algorithm) -> str:
    name = str(algorithm)
    if name not in ALGORITHMS:
        raise RegionError("unknown algorithm %r, expected one of %s"
                          % (algorithm, ", ".join(ALGORITHMS)))
    return name


def package_asset_path(algorithm) -> Optional[str]:
    """Absolute path of the weight bundled in the installed wheel, or None when absent."""
    name = _known(algorithm)
    resource = files("iris_region") / "assets" / "models" / FILENAMES[name]
    if not resource.is_file():
        return None
    return str(_ASSET_CONTEXTS.enter_context(as_file(resource)))


def repository_asset_path(algorithm) -> Optional[str]:
    """Absolute path of the repository copy models/<algorithm>.pth, or None when absent."""
    name = _known(algorithm)
    path = os.path.join(_REPOSITORY_ROOT, "models", FILENAMES[name])
    return path if os.path.isfile(path) else None


def _argument_path(value) -> str:
    return os.path.abspath(os.path.expanduser(str(value)))


def _repository_path(value) -> str:
    text = os.path.expanduser(str(value))
    if not os.path.isabs(text):
        text = os.path.join(_REPOSITORY_ROOT, text)
    return os.path.abspath(text)


def _require(path, source, algorithm) -> Tuple[str, str]:
    if not os.path.isfile(path):
        raise RegionError("%s weights taken from the %s do not exist: %s"
                          % (algorithm, source, path))
    return path, source


def _missing_message(algorithm) -> str:
    return ("no %s weights found. Do one of these:\n"
            "  * pass checkpoint=<path> to load_predictor();\n"
            "  * set %s=<path>;\n"
            "  * install a wheel that bundles iris_region/%s/%s."
            % (algorithm, ENV_VARS[algorithm], PACKAGE_ASSET_DIRECTORY, FILENAMES[algorithm]))


def resolve_weights(algorithm, checkpoint=None, config_checkpoint=None,
                    environ=None) -> Tuple[str, str]:
    """(absolute path, source); source is argument, environment, package or repository."""
    name = _known(algorithm)
    environment = os.environ if environ is None else environ

    if checkpoint:
        return _require(_argument_path(checkpoint), "argument", name)

    from_environment = environment.get(ENV_VARS[name])
    if from_environment:
        return _require(_argument_path(from_environment), "environment", name)

    bundled = package_asset_path(name)
    if bundled is not None:
        return bundled, "package"

    if config_checkpoint:
        path = _repository_path(config_checkpoint)
        if os.path.isfile(path):
            return path, "repository"

    repository = repository_asset_path(name)
    if repository is not None:
        return repository, "repository"

    raise RegionError(_missing_message(name))

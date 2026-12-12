"""Loader for the vendored Neural-IRIS reference that still lives in third_party/Neural-IRIS.

The 2026 cleanup moved the old reference tree out of this package but did not delete it: the
old network, its runtime, the shared geometry and the dataset helper are still there. The
tests load them under a private package name, so no sys.path entry has to point into
third_party and the vendored copy can never shadow the iris_region package being tested.
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDORED = os.path.join(os.path.dirname(ROOT), "third_party", "Neural-IRIS")
PACKAGE = "vendored_neural_iris"
DATASET_MODULE = "vendored_generate_dataset"


def _load(name, path, search_locations=None):
    spec = importlib.util.spec_from_file_location(name, path,
                                                  submodule_search_locations=search_locations)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def neural_iris():
    """The vendored package: geometry, model, runtime and safe_region.

    Imported once per process; the package __init__ pulls in torchvision, which is why the
    tests that do not need the network never call this.
    """
    if PACKAGE in sys.modules:
        return sys.modules[PACKAGE]
    package_dir = os.path.join(VENDORED, "src", "neural_iris")
    return _load(PACKAGE, os.path.join(package_dir, "__init__.py"), [package_dir])


def generate_dataset():
    """The vendored dataset builder, whose get_padded_patch the crop test compares against."""
    if DATASET_MODULE in sys.modules:
        return sys.modules[DATASET_MODULE]
    return _load(DATASET_MODULE,
                 os.path.join(VENDORED, "src", "dataset", "generate_dataset.py"))

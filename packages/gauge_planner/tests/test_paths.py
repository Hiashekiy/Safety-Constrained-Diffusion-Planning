"""Resolution of the maze dataset the browser panel offers."""

import shutil
from pathlib import Path
from uuid import uuid4

import pytest

from gauge_planner import paths

SCRATCH = Path(__file__).resolve().parents[1] / ".pytest-scratch"


@pytest.fixture()
def workdir():
    SCRATCH.mkdir(exist_ok=True)
    path = SCRATCH / ("paths-%s" % uuid4().hex[:8])
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_data_search_dirs_puts_the_override_first(workdir, monkeypatch) -> None:
    monkeypatch.setenv(paths.ENV_DATA, str(workdir))
    assert paths.data_search_dirs()[0] == workdir / paths.DATA_DIR_NAME


def test_data_search_dirs_accepts_the_dataset_itself(workdir, monkeypatch) -> None:
    inside = workdir / paths.DATA_DIR_NAME
    inside.mkdir()
    monkeypatch.setenv(paths.ENV_DATA, str(inside))
    assert paths.data_search_dirs()[0] == inside


def test_resolve_data_dir_keeps_an_explicit_directory(workdir) -> None:
    assert paths.resolve_data_dir(workdir) == workdir


def test_resolve_data_dir_reports_a_missing_explicit_path(workdir) -> None:
    with pytest.raises(paths.DataNotFound):
        paths.resolve_data_dir(workdir / "absent")


def test_pairing_csv_for_prefers_the_sibling_copy(workdir) -> None:
    inside = workdir / paths.DATA_DIR_NAME
    inside.mkdir()
    assert paths.pairing_csv_for(inside) is None
    (workdir / paths.PAIRING_CSV_NAME).write_text("a,b\n", encoding="utf-8")
    assert paths.pairing_csv_for(inside) == workdir / paths.PAIRING_CSV_NAME
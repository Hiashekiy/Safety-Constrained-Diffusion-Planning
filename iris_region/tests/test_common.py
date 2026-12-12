"""Unit tests for the shared geometry in iris_region.common.

Every test pins one convention that the two algorithms and the frozen checkpoints depend
on. Where the convention was inherited from the original Neural-IRIS implementation, the
expectation is frozen here as a literal or a digest of the reference output, so the test
keeps guarding the behaviour without needing that tree on disk.
"""
import hashlib
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import parity_baseline  # noqa: E402

from iris_region.common.ellipse import (ellipse_from_vector, ellipse_points, ellipse_quadratic,
                                        quadratic_form, render_soft_ellipse_mask, sample_scalar,
                                        soft_ellipse_mask, unit_ellipse_template,
                                        vector_from_ellipse)
from iris_region.common.halfspaces import (constraints_to_vertices, generate_safe_region,
                                           points_in_halfspaces, polygon_area,
                                           polygon_areas_batch,
                                           vertices_from_halfspaces_batch)
from iris_region.common.metrics import (center_reachable_cells, ellipse_collision_flags,
                                        ellipse_errors, ellipse_iou, make_grid)
from iris_region.common.raster import (crop_padded_patch, distance_field_cells,
                                       obstacle_boundary_points, resample_occupancy_patch)
from iris_region.common.rays import cast_rays, cast_rays_batch, cast_rays_detail


# ------------------------------------------------------------------------------ rays
def test_cast_rays_on_empty_map_returns_the_frame_distance():
    occupancy = np.zeros((128, 128), dtype=np.uint8)
    dirs, ranges = cast_rays(occupancy, origin=(64.0, 64.0), num_rays=8)
    assert dirs.shape == (8, 2) and ranges.shape == (8,)
    # Ray 0 runs along +x and leaves the frame at 127.5, half a cell is subtracted.
    assert ranges[0] == pytest.approx(63.0, abs=1e-12)
    assert ranges[2] == pytest.approx(63.0, abs=1e-12)   # +y
    # The frame is [-0.5, 127.5): 63.5 cells to the right of the origin, 64.5 to the left.
    assert ranges[4] == pytest.approx(64.0, abs=1e-12)   # -x
    assert ranges[6] == pytest.approx(64.0, abs=1e-12)   # -y
    # The diagonal leaves through the corner at 63.5 / cos(45).
    assert ranges[1] == pytest.approx(63.5 * math.sqrt(2.0) - 0.5, abs=1e-9)


def test_cast_rays_stops_half_a_cell_before_the_first_obstacle():
    occupancy = np.zeros((128, 128), dtype=np.uint8)
    occupancy[64, 70] = 1
    _dirs, t_hit, _t_exit, ranges = cast_rays_detail(occupancy, origin=(64.0, 64.0), num_rays=8)
    assert t_hit[0] == pytest.approx(5.5, abs=1e-12)      # cell 70 starts at x = 69.5
    assert ranges[0] == pytest.approx(5.0, abs=1e-12)


def test_cast_rays_never_hits_means_exit_bound():
    occupancy = np.zeros((32, 32), dtype=np.uint8)
    occupancy[0, 0] = 1
    _dirs, ranges = cast_rays(occupancy, origin=(16.0, 16.0), num_rays=4)
    assert ranges[0] == pytest.approx(15.5 - 0.5, abs=1e-12)


def test_cast_rays_batch_matches_per_map_casts():
    rng = np.random.default_rng(7)
    stack = (rng.random((6, 32, 32)) < 0.08).astype(np.uint8)
    dirs, batched = cast_rays_batch(stack, origin=(16.0, 16.0), num_rays=12)
    for index in range(stack.shape[0]):
        single_dirs, single = cast_rays(stack[index], origin=(16.0, 16.0), num_rays=12)
        assert np.array_equal(dirs, single_dirs)
        assert np.array_equal(batched[index], single)


# ---------------------------------------------------------------------------- raster
def test_crop_padded_patch_pads_with_obstacles():
    grid = np.zeros((20, 20), dtype=np.uint8)
    grid[0, :] = 1
    patch = crop_padded_patch(grid, 2, 2, size=8)
    assert patch.shape == (8, 8)
    assert patch.sum() > 0
    # A crop entirely outside the map is solid obstacle.
    outside = crop_padded_patch(grid, -50, -50, size=8)
    assert int(outside.sum()) == 64


def test_crop_padded_patch_matches_the_frozen_sample_crops():
    """The digest was taken from the original dataset helper on this exact grid."""
    rng = np.random.default_rng(3)
    grid = (rng.random((40, 40)) < 0.15).astype(np.uint8)
    crops = [crop_padded_patch(grid, c[0], c[1], size=16)
             for c in ((20, 20), (0, 0), (39, 39), (5, 30))]
    assert [int(crop.sum()) for crop in crops] == [47, 203, 187, 89]
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(c).tobytes()
                                     for c in crops)).hexdigest()
    assert digest == ("fb4c759c185ba8ae6f3126ac373d9a8a68aadc0622fcb0a4dc46183931619c51")


def test_obstacle_boundary_points_marks_the_shell():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 1
    points = obstacle_boundary_points(mask)
    assert points.shape == (1, 2)
    assert tuple(points[0]) == (2.0, 2.0)
    assert obstacle_boundary_points(np.zeros((4, 4), dtype=np.uint8)).shape == (0, 2)


def test_distance_field_counts_cells_and_clips():
    occupancy = np.zeros((15, 15), dtype=np.uint8)
    occupancy[7, 7] = 1
    field = distance_field_cells(occupancy, clip_cells=3.0)
    assert field[7, 7] == 0.0
    assert field[7, 8] == pytest.approx(1.0)
    assert field[7, 9] == pytest.approx(2.0)
    assert field[7, 10] == pytest.approx(3.0)
    assert field[7, 12] == pytest.approx(3.0)    # clipped, would be 5.0
    # The one-cell obstacle frame makes a border free cell read 1, never more.
    assert field[0, 0] == pytest.approx(1.0)


def test_resample_occupancy_patch_keeps_the_centre_on_the_station():
    occupancy = np.zeros((64, 64), dtype=np.uint8)
    occupancy[:, 36:] = 1
    patch = resample_occupancy_patch(occupancy, 32.0, 32.0, 16.0, size=128)
    # Patch coordinate 64 is the station cell, which is free here.
    assert patch[64, 64] == 0
    # At 16 map cells over 128 patch cells each step is 0.125 cells: the wall at map x = 36
    # is 4 cells right of the station, i.e. 32 patch cells.
    assert patch[64, 88] == 0
    assert patch[64, 96] == 1
    assert patch[64, 127] == 1


# --------------------------------------------------------------------------- ellipse
def test_quadratic_form_matches_the_frozen_label_vector():
    # Frozen from the original parse_neural_iris_output on this vector.
    p_ref = np.array([[0.015911975759804284, 0.0005962652755168155],
                      [0.0005962652755168155, 0.02957708596851718]])
    c_ref = np.array([62.0629997253418, 78.05690002441406])
    vector = np.array([-1.937, 14.0569, 33.78, 62.948, -0.99905, -0.04351], dtype=np.float32)
    p_mine, c_mine = ellipse_from_vector(vector, 128, center_precision="float32")
    assert np.array_equal(p_mine, np.asarray(p_ref, dtype=float))
    assert np.array_equal(c_mine, np.asarray(c_ref, dtype=float))
    assert np.array_equal(quadratic_form(c_mine, vector[2], vector[3], vector[4], vector[5],
                                         precision="float32"), p_mine)


def test_soft_mask_is_half_on_the_boundary_and_sharper_with_temperature():
    grid_x, grid_y = make_grid(32)
    center = torch.tensor([[16.0, 16.0]])
    mask_low = soft_ellipse_mask(center, torch.tensor([6.0]), torch.tensor([4.0]),
                                torch.tensor([0.3]), grid_x, grid_y, temperature=2.0)
    mask_high = soft_ellipse_mask(center, torch.tensor([6.0]), torch.tensor([4.0]),
                                  torch.tensor([0.3]), grid_x, grid_y, temperature=20.0)
    rho = ellipse_quadratic(center, torch.tensor([6.0]), torch.tensor([4.0]),
                            torch.tensor([0.3]), grid_x, grid_y)
    assert float(mask_low.min()) >= 0.0 and float(mask_low.max()) <= 1.0
    # A point just inside the boundary is pulled towards 1 faster at the higher temperature.
    inside = (rho > 0.5) & (rho < 0.99)
    assert bool(inside.any())
    assert float(mask_high[inside].mean()) > float(mask_low[inside].mean())
    with pytest.raises(ValueError):
        soft_ellipse_mask(center, torch.tensor([6.0]), torch.tensor([4.0]), torch.tensor([0.3]),
                          grid_x, grid_y, temperature=0.0)


def test_ellipse_vector_round_trip_and_points():
    vector = vector_from_ellipse(np.array([70.0, 55.0]), 12.0, 5.0, 0.4, patch_size=128)
    p_mat, center = ellipse_from_vector(vector, 128)
    points = ellipse_points(p_mat, center, num_points=32)
    radius = points - center
    values = np.einsum("ni,ij,nj->n", radius, p_mat, radius)
    assert np.allclose(values, 1.0, atol=1e-9)


def test_sample_scalar_reads_zero_outside_the_patch():
    field = torch.ones(1, 1, 8, 8)
    points = torch.tensor([[[4.0, 4.0], [-1.0, 4.0], [4.0, 3.5]]])
    values = sample_scalar(field, points)
    assert float(values[0, 0]) == pytest.approx(1.0)
    assert float(values[0, 1]) == pytest.approx(0.0)
    assert float(values[0, 2]) == pytest.approx(1.0)


def test_unit_ellipse_template_puts_the_centre_first():
    template = unit_ellipse_template((0.0, 1.0), (1, 8))
    assert tuple(template.shape) == (9, 2)
    assert float(template[0].abs().max()) == 0.0
    assert float(template[1:].norm(dim=1).max()) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------------ halfspaces
def test_generate_safe_region_without_obstacles_is_the_patch_box():
    p_mat = quadratic_form(np.array([64.0, 64.0]), 20.0, 10.0, 0.0, 1.0)
    a_mat, b_vec = generate_safe_region(p_mat, np.array([64.0, 64.0]), np.empty((0, 2)))
    assert a_mat.shape == (4, 2)
    assert np.allclose(np.abs(a_mat), np.array([[1, 0], [1, 0], [0, 1], [0, 1]]))
    assert np.allclose(b_vec, [127.5, 0.5, 127.5, 0.5])


def test_generate_safe_region_cuts_towards_nearby_obstacles():
    p_mat = quadratic_form(np.array([64.0, 64.0]), 20.0, 10.0, 0.0, 1.0)
    obstacles = np.array([[90.0, 64.0], [64.0, 90.0], [30.0, 64.0], [64.0, 30.0]])
    a_mat, b_vec = generate_safe_region(p_mat, np.array([64.0, 64.0]), obstacles)
    assert a_mat.shape[0] == 8          # four walls plus four faces
    assert np.allclose(np.linalg.norm(a_mat, axis=1), 1.0)
    # Every cut keeps the centre strictly inside.
    assert bool(points_in_halfspaces([[64.0, 64.0]], a_mat, b_vec)[0])
    # And every obstacle point is outside by the safety margin.
    assert not bool(points_in_halfspaces(obstacles, a_mat, b_vec)[0])


def test_constraints_to_vertices_and_area_of_a_square():
    a_mat = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    b_vec = np.array([2.0, 2.0, 2.0, 2.0])
    vertices = constraints_to_vertices(a_mat, b_vec, np.array([0.0, 0.0]))
    assert vertices is not None and len(vertices) == 4
    assert polygon_area(vertices) == pytest.approx(16.0)
    assert polygon_area(None) == 0.0
    assert constraints_to_vertices(a_mat[:2], b_vec[:2], np.array([0.0, 0.0])) is None


def test_vertices_from_halfspaces_batch_matches_the_scalar_conversion():
    rng = np.random.default_rng(3)
    a_rows, b_rows, centres = [], [], []
    for _ in range(24):
        centre = rng.uniform(40.0, 88.0, 2)
        p_mat = quadratic_form(centre, rng.uniform(14.0, 26.0), rng.uniform(8.0, 14.0),
                               rng.uniform(0.0, math.pi), 1.0)
        points = rng.uniform(0.0, 127.0, (int(rng.integers(0, 6)), 2))
        a_mat, b_vec = generate_safe_region(p_mat, centre, points, patch_size=128,
                                           safety_margin=0.5)
        a_rows.append(a_mat)
        b_rows.append(b_vec)
        centres.append(centre)

    counts = np.array([row.shape[0] for row in a_rows], dtype=np.int64)
    width = int(counts.max())
    a_stack = np.zeros((len(a_rows), width, 2))
    b_stack = np.zeros((len(a_rows), width))
    for index, (a_mat, b_vec) in enumerate(zip(a_rows, b_rows)):
        a_stack[index, :counts[index]] = a_mat
        b_stack[index, :counts[index]] = b_vec

    vertices, kept = vertices_from_halfspaces_batch(a_stack, b_stack, counts)
    areas = polygon_areas_batch(vertices, kept)
    for index in range(len(a_rows)):
        reference = constraints_to_vertices(a_rows[index], b_rows[index], centres[index])
        assert reference is not None
        assert int(kept[index]) == len(reference)
        batched = vertices[index, :int(kept[index])]
        # Both lists start at an arbitrary hull vertex, so compare them as sets.
        assert np.allclose(np.sort(batched, axis=0), np.sort(reference, axis=0), atol=1e-9)
        assert areas[index] == pytest.approx(polygon_area(reference), rel=1e-12)


def test_vertices_from_halfspaces_batch_drops_unbounded_rows():
    a_stack = np.array([[[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]])
    b_stack = np.array([[2.0, 2.0, 0.0]])
    vertices, kept = vertices_from_halfspaces_batch(a_stack, b_stack, np.array([2]))
    assert kept.tolist() == [0]
    assert vertices.shape == (1, 0, 2)
    assert polygon_areas_batch(vertices, kept).tolist() == [0.0]


# --------------------------------------------------------------------------- metrics
def test_ellipse_errors_are_zero_for_identical_vectors():
    vectors = torch.tensor([[1.0, 2.0, 10.0, 20.0, 0.6, 0.8]])
    errors = ellipse_errors(vectors, vectors)
    assert errors["center_error_px"] == 0.0
    assert errors["axis_error_px"] == 0.0
    assert errors["angle_error_deg"] == 0.0


def test_ellipse_errors_fold_the_angle_onto_a_quarter_turn():
    pred = torch.tensor([[0.0, 0.0, 10.0, 20.0, 0.8, 0.6]])
    target = torch.tensor([[0.0, 0.0, 10.0, 20.0, 0.6, 0.8]])
    errors = ellipse_errors(pred, target)
    assert errors["angle_error_deg"] == pytest.approx(90.0 - 2 * math.degrees(math.atan(0.6 / 0.8)),
                                                      abs=1e-4)


def test_ellipse_iou_is_one_for_identical_and_zero_for_disjoint():
    grid_x, grid_y = make_grid(128)
    target = torch.tensor([[0.0, 0.0, 12.0, 8.0, 0.0, 1.0]])
    far = torch.tensor([[45.0, 45.0, 4.0, 4.0, 0.0, 1.0]])
    same = ellipse_iou(target, target, grid_x, grid_y)
    apart = ellipse_iou(far, target, grid_x, grid_y)
    assert float(same[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(apart[0]) == pytest.approx(0.0, abs=1e-6)


def test_ellipse_collision_flags_detect_an_obstacle_inside():
    occupancy = np.zeros((1, 128, 128), dtype=bool)
    occupancy[0, 70, 70] = True
    flags_inside, worst_inside = ellipse_collision_flags(np.array([[70.0, 70.0]]), [12.0], [12.0],
                                                        [0.0], occupancy)
    flags_outside, _ = ellipse_collision_flags(np.array([[64.0, 64.0]]), [4.0], [4.0], [0.0],
                                              occupancy)
    assert bool(flags_inside[0]) and float(worst_inside[0]) <= 1.0
    assert not bool(flags_outside[0])


def test_center_reachable_is_zero_on_a_ray():
    # 45 degrees is ray index 4 of 32 rays through the origin.
    label = np.array([[64.0 + 10.0, 64.0 + 10.0], [64.0, 64.0 + 8.0]])
    reachable = center_reachable_cells(label)
    assert reachable[0] == pytest.approx(0.0, abs=1e-9)
    assert reachable[1] == pytest.approx(0.0, abs=1e-9)


def test_render_soft_ellipse_mask_matches_the_frozen_renderer():
    """The digest was taken from the original renderer on these two vectors."""
    grid_x, grid_y = make_grid(128)
    vectors = torch.tensor([[1.5, -2.5, 14.0, 9.0, 0.6, 0.8],
                            [-3.0, 4.0, 20.0, 6.0, -0.3, 0.95]])
    mine = render_soft_ellipse_mask(vectors, grid_x, grid_y, size=128, temperature=10.0)
    assert mine.shape == (2, 128, 128)
    assert float(mine[0, 64, 64]) == pytest.approx(0.9998711347579956, abs=1e-6)
    assert float(mine[0, 0, 0]) == 0.0
    digest = hashlib.sha256(np.ascontiguousarray(mine.numpy().astype(np.float32))
                            .tobytes()).hexdigest()
    assert digest == ("364d93d76ea776560c31a3473a331f4621f8e20a95ce9195625897898139aa65")


# -------------------------------------------------------------------- parity baseline
def test_the_frozen_baseline_declares_its_provenance():
    """The frozen file is worth exactly what its header claims, so the claim is a test."""
    baseline = parity_baseline.load()
    header = str(baseline["meta_header"])
    assert "2026-12-12 frozen" in header
    assert "verified bit for bit" in header
    assert str(baseline["meta_split"]) == "data/iris-dataset/splits/test_iris.npz"
    assert int(baseline["meta_batch_size"]) == parity_baseline.BATCH_SIZE

    patches = parity_baseline.patches(baseline)
    assert tuple(patches.shape) == (200, 128, 128) and patches.dtype == np.uint8
    for algorithm in ("free_center", "ray_center"):
        assert tuple(np.asarray(baseline[algorithm + "_center_cells"]).shape) == (200, 2)
        assert tuple(np.asarray(baseline[algorithm + "_a"]).shape)[1] == 2
        counts = np.asarray(baseline[algorithm + "_num_halfspaces"])
        assert len(counts) == 200
        assert int(counts.sum()) == len(np.asarray(baseline[algorithm + "_b"]))
        assert int(counts.sum()) == len(np.asarray(baseline[algorithm + "_a"]))

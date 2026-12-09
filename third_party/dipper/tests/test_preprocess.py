"""Map decoding, coordinate frames and normalisation."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import ASSETS
from dipper import (
    MapSpec,
    detect_encoding,
    load_cost_map,
    load_map,
    normalized_to_world,
    scale_image,
    to_cost,
    world_to_normalized,
)


def test_official_training_map_keeps_its_greyscale():
    """maze_occu_*.png is the notebook input; it must not be binarised on load."""
    image = load_map(ASSETS / "maze_occu_0.png", spec=MapSpec())
    channel = image[..., 0]
    values = np.unique(channel)
    assert channel.min() == 0.0
    assert channel.max() == 100.0
    assert len(values) > 5, "the official map carries soft cost gradients between free and blocked"
    assert 0.4 < float((channel >= 50).mean()) < 0.5


def test_bundled_ros_map_is_binary():
    image = load_map(ASSETS / "maze_0.png", spec=MapSpec())
    channel = image[..., 0]
    assert set(np.unique(channel)) <= {0.0, 100.0}
    assert 0.05 < float((channel >= 50).mean()) < 0.20


def test_map_spec_round_trip():
    spec = MapSpec()
    assert spec.span == pytest.approx(10.0)
    assert spec.world_to_pixel(-5.0, -5.0) == pytest.approx((0.0, 0.0))
    row, col = spec.world_to_pixel(4.9, -4.9)
    assert (row, col) == pytest.approx((1.0, 99.0))
    for x, y in [(-5.0, 3.0), (0.0, 0.0), (4.95, -4.95)]:
        row, col = spec.world_to_pixel(x, y)
        assert spec.pixel_to_world(row, col) == pytest.approx((x, y))


def test_normalisation_uses_the_paper_stats():
    assert world_to_normalized(np.array([-5.0, 5.0])) == pytest.approx([-1.0, 1.0])
    points = np.array([[-4.5, 2.25], [0.0, 0.0]])
    assert normalized_to_world(world_to_normalized(points)) == pytest.approx(points)


def test_encoding_detection_and_conversion():
    cost_like = np.array([[0, 100], [50, 37]], dtype=np.float32)
    ros_like = np.array([[0, 255], [128, 254]], dtype=np.float32)
    assert detect_encoding(cost_like) == "cost"
    assert detect_encoding(ros_like) == "ros_map"

    converted = to_cost(ros_like, "ros_map")
    assert converted[0, 0] == pytest.approx(100.0)
    assert converted[0, 1] == pytest.approx(0.0)
    assert to_cost(cost_like, "cost") == pytest.approx(cost_like)


def test_costmap_lethal_strips_inflation_halo():
    inflated = load_cost_map(ASSETS / "maze_occu_0.png", encoding="cost")
    lethal = load_cost_map(ASSETS / "maze_occu_0.png", encoding="costmap_lethal")
    assert set(np.unique(lethal)) <= {0.0, 100.0}
    assert float((inflated >= 50).mean()) > 0.4
    assert 0.08 < float((lethal >= 50).mean()) < 0.15


def test_cost_image_above_100_is_rescaled():
    scaled = to_cost(np.array([[255.0, 51.0]]), "cost")
    assert np.allclose(scaled, [[100.0, 20.0]])
    assert np.allclose(to_cost(np.array([[42.0]]), "cost"), [[42.0]])


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError):
        to_cost(np.zeros((2, 2), dtype=np.float32), "heightmap")
    with pytest.raises(ValueError):
        scale_image(np.zeros((2, 2), dtype=np.float32), "percent")


def test_scale_variants_are_proportional():
    cost = np.array([[0.0, 25.0, 100.0]], dtype=np.float32)
    assert scale_image(cost, "raw") == pytest.approx(cost)
    assert scale_image(cost, "unit") == pytest.approx(cost / 100.0)
    assert scale_image(cost, "byte") == pytest.approx(cost / 255.0)


def test_load_map_from_png(scratch):
    import cv2

    grid = np.zeros((100, 100), dtype=np.uint8)
    grid[:10, :] = 100
    path = scratch / "map.png"
    cv2.imwrite(str(path), grid)

    image = load_map(path)
    assert image.shape == (100, 100, 3)
    assert image.dtype == np.float32
    assert image[0, 0, 0] == pytest.approx(100.0)
    assert image[50, 50, 0] == pytest.approx(0.0)
    assert image[..., 0] == pytest.approx(image[..., 2])

    cost = load_cost_map(path)
    assert cost.shape == (100, 100)
    assert cost[:10].max() == pytest.approx(100.0)
    assert cost[10:].max() == pytest.approx(0.0)

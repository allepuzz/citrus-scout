import numpy as np

from undercanopy.camera import (
    aerial_views,
    exterior_views,
    trunk_upward_views,
    undercanopy_views,
    upward_camera,
)
from undercanopy.tree import TreeParams, generate_tree
from undercanopy.visibility import Scene, gap_fraction, visible_from_any, visible_fruits

CAM = dict(hfov_deg=66.0, width=1920, height=1080)
TARGET = np.array([0.0, 0.0, 2.0])


def test_aerial_views():
    views = aerial_views(TARGET, altitude=10.0, n_oblique=4, oblique_deg=45.0, **CAM)
    assert len(views) == 5
    assert all(np.isclose(v.position[2], 10.0) for v in views)
    assert np.allclose(views[0].forward, [0, 0, -1])
    for v in views[1:]:
        assert np.isclose(v.forward[2], -np.sin(np.radians(45)))
        assert np.isclose(np.hypot(*v.position[:2]), 8.0)
        assert v.in_image(TARGET[None])[0]


def test_exterior_views():
    views = exterior_views(TARGET, crown_radius=1.8, standoff=2.5, camera_height=1.5, n_views=8, **CAM)
    assert len(views) == 8
    for v in views:
        assert np.isclose(np.hypot(*v.position[:2]), 4.3)
        assert np.isclose(v.position[2], 1.5)
        uv, _ = v.project(TARGET[None])
        assert np.allclose(uv[0], [960, 540])


def test_undercanopy_views():
    views = undercanopy_views(crown_radius=1.8, camera_height=0.3, spacing=0.6,
                              edge_margin=0.2, trunk_clearance=0.3, **CAM)
    assert len(views) == 20
    for v in views:
        rho = np.hypot(*v.position[:2])
        assert 0.3 <= rho <= 1.6
        assert np.isclose(v.position[2], 0.3)
        assert np.allclose(v.forward, [0, 0, 1])


def test_upward_camera_image_top_points_away_from_trunk():
    cam = upward_camera(0.5, 0.0, 0.3, **CAM)
    uv, _ = cam.project(np.array([[0.9, 0.0, 2.0], [0.5, 0.4, 2.0]]))
    assert np.isclose(uv[0, 0], 960) and uv[0, 1] < 540  # further out is up in the image
    assert np.isclose(uv[1, 1], 540) and uv[1, 0] != 960


def test_gap_fraction_extremes():
    bare = TreeParams(leaf_area_density=0.0, n_fruits=0, n_main_branches=0)
    cam = upward_camera(1.0, 0.0, 0.3, **CAM)  # trunk is out of the frame from here
    assert gap_fraction(Scene(generate_tree(bare, seed=0)), cam) == 1.0
    closed = TreeParams(leaf_area_density=0.0, n_fruits=0, opaque_shell=True)
    assert gap_fraction(Scene(generate_tree(closed, seed=0)), cam) == 0.0


def test_gap_fraction_falls_with_leaf_density():
    cams = trunk_upward_views(distance=0.3, camera_height=0.3, n_azimuth=4, **CAM)
    gaps = []
    for lad in (0.0, 0.5, 2.0, 8.0):
        scene = Scene(generate_tree(TreeParams(leaf_area_density=lad), seed=1))
        gaps.append(np.mean([gap_fraction(scene, c) for c in cams]))
    assert all(a > b for a, b in zip(gaps, gaps[1:]))
    assert gaps[0] < 1.0  # trunk and branches block some sky even without leaves


def test_visible_from_any_is_the_union():
    scene = Scene(generate_tree(TreeParams(), seed=4))
    views = exterior_views(TARGET, crown_radius=1.8, n_views=4, **CAM)
    union = visible_from_any(scene, views)
    stacked = np.any([visible_fruits(scene, v) for v in views], axis=0)
    assert np.array_equal(union, stacked)
    assert union.sum() >= max(visible_fruits(scene, v).sum() for v in views)

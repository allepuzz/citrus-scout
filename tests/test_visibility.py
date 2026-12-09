import numpy as np
import pytest

from undercanopy.camera import Camera
from undercanopy.tree import TreeParams, generate_tree
from undercanopy.visibility import Scene, VisibilityParams, visible_fraction, visible_fruits

# Small image keeps nothing slower; visibility does not depend on resolution
# except through the pixel-size threshold.
CAM = dict(hfov_deg=66.0, width=1920, height=1080)


def tree_with_fruit(positions, **overrides):
    """A default tree whose fruit is replaced by the given positions."""
    params = TreeParams(n_fruits=0, **overrides)
    tree = generate_tree(params, seed=0)
    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    return type(tree)(
        params=tree.params,
        seed=tree.seed,
        vertices=tree.vertices,
        triangles=tree.triangles,
        leaf_centres=tree.leaf_centres,
        fruit_centres=positions,
        fruit_s=np.zeros(len(positions)),
    )


def test_single_fruit_no_leaves_is_visible():
    tree = tree_with_fruit([0.0, 0.0, 2.0], leaf_area_density=0.0)
    cam = Camera.look_at([4.0, 0.0, 1.5], [0.0, 0.0, 2.0], **CAM)
    frac = visible_fraction(Scene(tree), cam, VisibilityParams())
    assert frac[0] == 1.0
    assert visible_fruits(Scene(tree), cam).tolist() == [True]


def test_fruit_behind_trunk_is_hidden():
    # Fruit at trunk height on the far side of the trunk from the camera.
    tree = tree_with_fruit([-0.3, 0.0, 0.25], leaf_area_density=0.0)
    cam = Camera.look_at([3.0, 0.0, 0.25], [0.0, 0.0, 0.25], **CAM)
    assert visible_fraction(Scene(tree), cam, VisibilityParams())[0] == 0.0
    # Control: the same fruit moved sideways out of the trunk's shadow is seen.
    tree = tree_with_fruit([-0.3, 0.5, 0.25], leaf_area_density=0.0)
    assert visible_fruits(Scene(tree), cam).tolist() == [True]


@pytest.mark.parametrize(
    "position, target",
    [
        ([5.0, 0.0, 1.5], [0.0, 0.0, 2.0]),  # exterior, side
        ([0.0, 0.0, 10.0], [0.0, 0.0, 2.0]),  # aerial, nadir
        ([0.8, 0.0, 0.3], [0.8, 0.0, 3.0]),  # under the skirt, looking up
    ],
)
def test_opaque_closed_crown_hides_all_fruit(position, target):
    params = TreeParams(opaque_shell=True, leaf_area_density=0.0, n_fruits=60)
    tree = generate_tree(params, seed=3)
    cam = Camera.look_at(position, target, **CAM)
    vis = VisibilityParams(min_diameter_px=0.0)
    assert not visible_fruits(Scene(tree), cam, vis).any()
    # Control: without the shell the same camera sees fruit, so the test above
    # is not passing just because the camera points the wrong way.
    bare = generate_tree(TreeParams(leaf_area_density=0.0, n_fruits=60), seed=3)
    assert np.array_equal(bare.fruit_centres, tree.fruit_centres)
    assert visible_fruits(Scene(bare), cam, vis).any()


def test_fruit_outside_fov_is_hidden():
    tree = tree_with_fruit([0.0, 0.0, 2.0], leaf_area_density=0.0)
    away = Camera.look_at([4.0, 0.0, 1.5], [8.0, 0.0, 1.5], **CAM)  # fruit behind
    sideways = Camera.look_at([4.0, 0.0, 1.5], [4.0, 5.0, 1.5], **CAM)  # fruit at 90 deg
    for cam in (away, sideways):
        assert visible_fruits(Scene(tree), cam).tolist() == [False]


def test_fruit_too_small_in_pixels_is_hidden():
    tree = tree_with_fruit([0.0, 0.0, 2.0], leaf_area_density=0.0)
    scene = Scene(tree)
    vis = VisibilityParams(min_diameter_px=16.0)
    near = Camera.look_at([4.0, 0.0, 2.0], [0.0, 0.0, 2.0], **CAM)
    far = Camera.look_at([40.0, 0.0, 2.0], [0.0, 0.0, 2.0], **CAM)
    # 6 cm fruit, f = 1478 px: 22 px at 4 m, 2.2 px at 40 m.
    assert visible_fruits(scene, near, vis).tolist() == [True]
    assert visible_fruits(scene, far, vis).tolist() == [False]
    # The far fruit is only rejected for its size: free line of sight otherwise.
    assert visible_fruits(scene, far, VisibilityParams(min_diameter_px=0.0)).tolist() == [True]


def test_fruit_occludes_fruit():
    # Two fruits in line with the camera: the near one hides the far one.
    tree = tree_with_fruit([[1.0, 0.0, 2.0], [0.5, 0.0, 2.0]], leaf_area_density=0.0)
    cam = Camera.look_at([4.0, 0.0, 2.0], [0.0, 0.0, 2.0], **CAM)
    assert visible_fruits(Scene(tree), cam).tolist() == [True, False]


def test_partial_occlusion_respects_threshold():
    # The trunk edge covers part of the fruit; the verdict must follow the threshold.
    tree = tree_with_fruit([-0.3, 0.085, 0.25], leaf_area_density=0.0)
    cam = Camera.look_at([3.0, 0.0, 0.25], [0.0, 0.0, 0.25], **CAM)
    scene = Scene(tree)
    frac = visible_fraction(scene, cam, VisibilityParams(n_samples=256))[0]
    assert 0.05 < frac < 0.95
    lo = VisibilityParams(n_samples=256, min_visible_frac=frac - 0.02)
    hi = VisibilityParams(n_samples=256, min_visible_frac=frac + 0.02)
    assert visible_fruits(scene, cam, lo).tolist() == [True]
    assert visible_fruits(scene, cam, hi).tolist() == [False]


def test_same_seed_same_tree_and_result():
    cam = Camera.look_at([4.0, 0.0, 1.5], [0.0, 0.0, 2.0], **CAM)
    a = generate_tree(TreeParams(), seed=11)
    b = generate_tree(TreeParams(), seed=11)
    c = generate_tree(TreeParams(), seed=12)
    assert np.array_equal(a.vertices, b.vertices)
    assert np.array_equal(a.triangles, b.triangles)
    assert np.array_equal(a.fruit_centres, b.fruit_centres)
    assert not np.array_equal(a.fruit_centres, c.fruit_centres)
    va = visible_fraction(Scene(a), cam, VisibilityParams())
    vb = visible_fraction(Scene(b), cam, VisibilityParams())
    assert np.array_equal(va, vb)

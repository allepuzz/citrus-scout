import numpy as np

from undercanopy.camera import Camera, upward_camera
from undercanopy.leaves import LOWER, UPPER, LeafParams, best_resolution, coverage, observe_leaves
from undercanopy.tree import TreeParams, generate_tree
from undercanopy.visibility import Scene

SPARSE = TreeParams(leaf_area_density=0.05, n_fruits=0, n_main_branches=0)


def _flat_and_steep(tree, cam_pos):
    """Leaves that are close to horizontal and seen from within 45 deg of vertical.

    For these the side facing the camera is decided by whether the camera is
    above or below; a near-vertical leaf can show either side.
    """
    d = tree.leaf_centres - np.asarray(cam_pos, dtype=float)
    steep = np.hypot(d[:, 0], d[:, 1]) < np.abs(d[:, 2])
    return steep & (tree.leaf_upper_normals[:, 2] > 0.9)


def test_camera_below_sees_undersides_of_flat_leaves():
    tree = generate_tree(SPARSE, seed=1)
    cam = upward_camera(0.5, 0.0, 0.1, hfov_deg=120)
    obs = observe_leaves(Scene(tree), cam)
    flat = _flat_and_steep(tree, cam.position)
    assert obs[LOWER, flat].any()
    assert not obs[UPPER, flat].any()


def test_camera_above_sees_upper_sides_of_flat_leaves():
    tree = generate_tree(SPARSE, seed=1)
    cam = Camera.look_at([0, 0, 12.0], tree.params.crown_centre)
    obs = observe_leaves(Scene(tree), cam)
    flat = _flat_and_steep(tree, cam.position)
    assert obs[UPPER, flat].any()
    assert not obs[LOWER, flat].any()


def test_one_camera_sees_at_most_one_side_of_a_leaf():
    tree = generate_tree(TreeParams(leaf_area_density=1.0), seed=2)
    cam = Camera.look_at([4, 0, 1.5], tree.params.crown_centre)
    obs = observe_leaves(Scene(tree), cam)
    assert ((obs > 0).sum(axis=0) <= 1).all()


def test_resolution_never_exceeds_fronto_parallel_bound():
    tree = generate_tree(SPARSE, seed=3)
    cam = Camera.look_at([6, 0, 2.0], tree.params.crown_centre)
    obs = observe_leaves(Scene(tree), cam)
    _, depth = cam.project(tree.leaf_centres)
    bound = cam.focal_px / depth / 1000.0
    assert (obs.max(axis=0) <= bound + 1e-9).all()
    assert obs.max() > 0


def test_opaque_shell_hides_interior_leaves_from_outside():
    tree = generate_tree(TreeParams(leaf_area_density=1.0, opaque_shell=True), seed=4)
    cam = Camera.look_at([5, 0, 2.0], tree.params.crown_centre)
    obs = observe_leaves(Scene(tree), cam)
    assert not obs[:, tree.leaf_is_interior].any()


def test_floor_only_removes_low_resolution_observations():
    tree = generate_tree(TreeParams(leaf_area_density=1.0), seed=5)
    scene = Scene(tree)
    cam = Camera.look_at([4, 0, 1.5], tree.params.crown_centre)
    full = observe_leaves(scene, cam)
    cut = observe_leaves(scene, cam, floor=0.5)
    assert np.array_equal(cut, np.where(full >= 0.5, full, 0.0))


def test_coverage_counts_and_more_cameras_never_see_less():
    tree = generate_tree(TreeParams(leaf_area_density=1.0), seed=6)
    scene = Scene(tree)
    cams = [Camera.look_at([4 * np.cos(a), 4 * np.sin(a), 1.5], tree.params.crown_centre)
            for a in (0.0, np.pi)]
    one = best_resolution(scene, cams[:1], LeafParams())
    two = best_resolution(scene, cams, LeafParams())
    assert (two >= one).all()
    c = coverage(tree, two, 0.25)
    assert 0 < c["upper"] <= 1 and 0 < c["lower"] <= 1
    assert c["either"] >= max(c["upper"], c["lower"])
    assert coverage(tree, two, 1e9)["either"] == 0.0


def test_leaf_axes_are_orthonormal_and_reproducible():
    a = generate_tree(TreeParams(), seed=7)
    b = generate_tree(TreeParams(), seed=7)
    assert np.array_equal(a.leaf_axes, b.leaf_axes)
    gram = np.einsum("lij,lkj->lik", a.leaf_axes, a.leaf_axes)
    assert np.allclose(gram, np.eye(3), atol=1e-9)
    assert (a.leaf_upper_normals[:, 2] >= 0).all()

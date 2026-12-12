import numpy as np

from undercanopy.camera import Camera
from undercanopy.tree import TreeParams, generate_tree


def normalised_radius(params, points):
    return np.linalg.norm((points - params.crown_centre) / params.crown_semi_axes, axis=1)


def test_leaf_count_follows_density():
    params = TreeParams(leaf_area_density=2.0)
    tree = generate_tree(params, seed=0)
    expected = 2.0 * params.crown_volume / params.leaf_size**2
    assert abs(len(tree.leaf_centres) - expected) <= 1
    assert np.all(normalised_radius(params, tree.leaf_centres) <= 1 + 1e-9)


def test_leaf_shell_fraction():
    # With every leaf forced into the shell, none is in the interior.
    params = TreeParams(leaf_shell_frac=1.0)
    s = normalised_radius(params, generate_tree(params, seed=0).leaf_centres)
    assert s.min() >= params.shell_inner - 1e-9
    # With none forced, the interior holds its share of the volume (0.7^3 = 34 %).
    params = TreeParams(leaf_shell_frac=0.0, leaf_area_density=3.0)
    s = normalised_radius(params, generate_tree(params, seed=0).leaf_centres)
    assert abs((s < params.shell_inner).mean() - params.shell_inner**3) < 0.02


def test_fruit_interior_fraction_and_bounds():
    params = TreeParams(n_fruits=200, fruit_interior_frac=0.25)
    tree = generate_tree(params, seed=5)
    assert tree.fruit_is_interior.sum() == 50
    s = normalised_radius(params, tree.fruit_centres)
    assert np.allclose(s, tree.fruit_s)
    assert s.max() < 1
    d = np.linalg.norm(tree.fruit_centres[:, None] - tree.fruit_centres[None], axis=2)
    d[np.diag_indices(len(d))] = np.inf
    assert d.min() >= 2 * params.fruit_radius


def test_leaf_params_do_not_move_fruit():
    a = generate_tree(TreeParams(leaf_area_density=0.5), seed=7)
    b = generate_tree(TreeParams(leaf_area_density=3.0, leaf_shell_frac=0.9), seed=7)
    assert np.array_equal(a.fruit_centres, b.fruit_centres)


def test_camera_projection():
    cam = Camera.look_at([4.0, 0.0, 1.0], [0.0, 0.0, 1.0], hfov_deg=90.0, width=200, height=100)
    uv, depth = cam.project(np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [2.0, 1.0, 1.0]]))
    assert np.allclose(depth, [4.0, 2.0, 2.0])
    assert np.allclose(uv[0], [100, 50])  # target lands on the principal point
    assert np.isclose(uv[1, 0], 100) and uv[1, 1] < 50  # higher in the world is up in the image
    assert np.isclose(uv[2, 1], 50) and uv[2, 0] != 100
    # Looking straight up must not blow up.
    up = Camera.look_at([0.5, 0.0, 0.3], [0.5, 0.0, 3.0])
    assert np.allclose(up.forward, [0, 0, 1])
    assert np.allclose(up.rotation @ up.rotation.T, np.eye(3))


def test_branches_stay_inside_crown_and_clear_of_fruit():
    params = TreeParams(n_fruits=200)
    tree = generate_tree(params, seed=2)
    assert len(tree.branches) == params.n_main_branches * (1 + params.n_sub_branches)
    assert np.all(normalised_radius(params, tree.branches[:, 3:6]) < 1)
    # Sample points along every branch: no fruit centre closer than both radii.
    for b in tree.branches:
        pts = b[:3] + np.linspace(0, 1, 50)[:, None] * (b[3:6] - b[:3])
        d = np.linalg.norm(tree.fruit_centres[:, None] - pts[None], axis=2).min()
        assert d >= b[7] + params.fruit_radius


def test_branch_hides_fruit_behind_it():
    from dataclasses import replace

    from undercanopy.visibility import Scene, visible_fruits

    tree = generate_tree(TreeParams(n_fruits=0, leaf_area_density=0.0, n_sub_branches=0), seed=0)
    b = tree.branches[0]
    mid = (b[:3] + b[3:6]) / 2
    axis = (b[3:6] - b[:3]) / np.linalg.norm(b[3:6] - b[:3])
    side = np.cross(axis, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    # Fruit of 1 cm radius right behind a ~2.6 cm radius branch, camera opposite.
    params = replace(tree.params, fruit_radius=0.01)
    behind = replace(tree, params=params, fruit_centres=(mid - 0.08 * side)[None], fruit_s=np.zeros(1))
    cam = Camera.look_at(mid + 1.0 * side, mid, hfov_deg=66.0, width=1920, height=1080)
    assert visible_fruits(Scene(behind), cam).tolist() == [False]
    front = replace(behind, fruit_centres=(mid + 0.08 * side)[None])
    assert visible_fruits(Scene(front), cam).tolist() == [True]


def test_leaf_params_do_not_move_branches():
    a = generate_tree(TreeParams(leaf_area_density=0.5), seed=7)
    b = generate_tree(TreeParams(leaf_area_density=3.0), seed=7)
    assert np.array_equal(a.branches, b.branches)

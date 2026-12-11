import numpy as np
import pytest

from undercanopy.camera import Camera
from undercanopy.leaves import observe_leaves
from undercanopy.tree import TreeParams, _dome_s, generate_tree
from undercanopy.visibility import Scene


def _inside_dome(params, points, slack=1e-9):
    r, _, h = params.crown_scale
    rho2 = (points[:, 0] ** 2 + points[:, 1] ** 2) / r**2
    z = points[:, 2] - params.trunk_height
    top = h * np.maximum(0.0, 1 - rho2) ** params.crown_exponent
    return (rho2 <= 1 + slack) & (z >= -slack) & (z <= top + slack)


def test_dome_s_matches_half_ellipsoid_closed_form():
    rng = np.random.default_rng(0)
    r, h = rng.uniform(0, 0.7, 500), rng.uniform(0, 0.7, 500)
    assert np.allclose(_dome_s(r, h, 0.5), np.hypot(r, h), atol=1e-9)


@pytest.mark.parametrize("k", [0.5, 1.0])
def test_dome_leaves_and_fruit_lie_inside_the_dome(k):
    params = TreeParams(crown_shape="dome", crown_exponent=k)
    tree = generate_tree(params, seed=1)
    assert _inside_dome(params, tree.leaf_centres).all()
    assert _inside_dome(params, tree.fruit_centres).all()
    assert (tree.leaf_s <= 1 + 1e-6).all()


@pytest.mark.parametrize("k", [0.5, 1.0])
def test_dome_volume_formula_matches_monte_carlo(k):
    params = TreeParams(crown_shape="dome", crown_exponent=k)
    r, _, h = params.crown_scale
    rng = np.random.default_rng(2)
    pts = rng.uniform([-r, -r, params.trunk_height], [r, r, params.tree_height], size=(400_000, 3))
    box = (2 * r) ** 2 * h
    assert _inside_dome(params, pts).mean() * box == pytest.approx(params.crown_volume, rel=0.01)


@pytest.mark.parametrize("k", [0.5, 1.0])
def test_dome_leaves_are_uniform_in_volume(k):
    params = TreeParams(crown_shape="dome", crown_exponent=k, leaf_shell_frac=0.0,
                        leaf_area_density=4.0)
    tree = generate_tree(params, seed=3)
    # Similar shapes: the part with s < 0.7 holds 0.7^3 of the volume.
    assert tree.leaf_is_interior.mean() == pytest.approx(0.7**3, abs=0.02)
    # Uniform density also means the lower half of the height holds its share of volume.
    half = tree.leaf_centres[:, 2] - params.trunk_height < params.crown_scale[2] / 2
    u = np.linspace(0, 1, 20001)
    area = (1 - u ** (1 / k))  # r^2/R^2 available at relative height u
    expected = area[u <= 0.5].sum() / area.sum()
    assert half.mean() == pytest.approx(expected, abs=0.02)


def test_half_ellipsoid_dome_has_the_volume_of_the_default_ellipsoid():
    assert TreeParams(crown_shape="dome").crown_volume == pytest.approx(TreeParams().crown_volume)


def test_dome_branches_end_inside_the_crown():
    params = TreeParams(crown_shape="dome", crown_exponent=1.0)
    tree = generate_tree(params, seed=4)
    assert _inside_dome(params, tree.branches[:, 3:6]).all()


def test_dome_opaque_shell_hides_interior_leaves_from_outside_and_below():
    params = TreeParams(crown_shape="dome", leaf_area_density=1.0, opaque_shell=True)
    tree = generate_tree(params, seed=5)
    scene = Scene(tree)
    for position in ([5, 0, 2.0], [1.0, 0, 0.1]):
        obs = observe_leaves(scene, Camera.look_at(position, params.crown_centre, hfov_deg=100))
        assert not obs[:, tree.leaf_is_interior].any()


def test_bad_shape_is_rejected():
    with pytest.raises(ValueError):
        TreeParams(crown_shape="cone")
    with pytest.raises(ValueError):
        TreeParams(crown_exponent=2.0)

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from locomotion.control import HexapodController, RoverController  # noqa: E402
from locomotion.models import (  # noqa: E402
    HexapodParams, RoverParams, Terrain, TerrainParams, build, leg_ik, sample_terrain,
)
from locomotion.sim import TaskParams, detour, plan_route, simulate  # noqa: E402

FLAT = Terrain(TerrainParams())
START = (0.0, -2.4)  # clear of the trunk, which stands at the origin


def _chassis(model):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")


def test_leg_ik_matches_the_model_kinematics():
    robot = HexapodParams()
    rng = np.random.default_rng(0)
    model, data = build(robot, FLAT, START, 0.0)
    for _ in range(20):
        feet = robot.neutral_feet + rng.uniform(-0.06, 0.06, size=(6, 3))
        data.qpos[7:] = leg_ik(robot, feet).ravel()
        mujoco.mj_forward(model, data)
        rot = data.xmat[_chassis(model)].reshape(3, 3)
        sites = np.array([data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"foot{i}")]
                          for i in range(6)])
        assert np.allclose((sites - data.xpos[_chassis(model)]) @ rot, feet, atol=1e-9)


def test_both_robots_have_the_configured_mass():
    for robot in (RoverParams(), HexapodParams()):
        model, _ = build(robot, FLAT, START, 0.0)
        assert model.body_subtreemass[_chassis(model)] == pytest.approx(robot.total_mass, abs=0.01)


def test_camera_sits_at_the_configured_height_when_standing():
    for robot in (RoverParams(), HexapodParams()):
        model, data = build(robot, FLAT, START, 0.0)
        ctrl = data.ctrl.copy()
        for _ in range(1000):
            data.ctrl[:] = ctrl
            mujoco.mj_step(model, data)
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "camera")
        assert data.xpos[cam, 2] == pytest.approx(robot.camera_height, abs=0.01)


def test_ridged_height_field_matches_the_analytic_profile():
    terrain = sample_terrain(TerrainParams(kind="ridged", ridge_height=0.1), seed=3)
    model, _ = build(RoverParams(), terrain, (0, -2.4), 0.0)
    n = model.hfield_nrow[0]
    grid = model.hfield_data.reshape(n, n) * terrain.params.ridge_height
    ticks = np.linspace(-terrain.params.half_extent, terrain.params.half_extent, n)
    assert grid.min() >= 0 and grid.max() <= 0.1 + 1e-6
    assert grid[10, 40] == pytest.approx(float(terrain.height(ticks[40], ticks[10])), abs=1e-6)
    # MuJoCo agrees about where the ground is: a ray cast down hits at that height.
    geom = np.zeros(1, dtype=np.int32)
    x, y = 0.37, -1.13
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    dist = mujoco.mj_ray(model, data, np.array([x, y, 2.0]), np.array([0, 0, -1.0]), None, 1, -1, geom)
    assert 2.0 - dist == pytest.approx(float(terrain.height(x, y)), abs=0.003)


def test_detour_keeps_clear_of_the_trunk():
    a, b = np.array([0.6, 0.0]), np.array([-0.6, 0.0])
    path = [a, *detour(a, b, 0.5), b]
    assert len(path) > 2
    for p, q in zip(path, path[1:]):
        t = np.linspace(0, 1, 200)[:, None]
        assert np.linalg.norm(p + t * (q - p), axis=1).min() >= 0.5 - 1e-9
    assert detour(np.array([1.0, 1.0]), np.array([1.0, -1.0]), 0.5) == []


def test_route_visits_every_point_once():
    pts = np.array([[0.6, 0], [-0.6, 0], [0, 0.6], [0, -0.6]])
    photos = [i for _, i in plan_route(pts, np.array([0, -2.0]), 0.4) if i >= 0]
    assert sorted(photos) == [0, 1, 2, 3]
    assert photos[0] == 3  # nearest to the start


def test_flat_terrain_ignores_the_seed():
    assert sample_terrain(TerrainParams(), 1) == sample_terrain(TerrainParams(), 2)


@pytest.mark.parametrize("robot", [RoverParams(), HexapodParams()])
def test_robot_reaches_points_on_flat_ground_and_is_deterministic(robot):
    pts = np.array([[0.0, -1.8], [0.6, -1.2]])
    a = simulate(robot, None, FLAT, pts)
    b = simulate(robot, None, FLAT, pts)
    assert a["n_reached"] == 2 and not a["tipped_over"]
    assert a["energy_J"] > 0 and a["distance_m"] > 1.0
    assert all(s["error_m"] <= TaskParams().reach_tolerance + 0.02 for s in a["stops"])
    assert a == b


def test_hexapod_walks_sideways_without_turning():
    robot = HexapodParams()
    model, data = build(robot, FLAT, START, 0.0)
    controller = HexapodController(robot)
    for _ in range(400):
        data.ctrl[:] = controller.step(np.array([0.0, 0.2, 0.0]), 0.01)
        for _ in range(5):
            mujoco.mj_step(model, data)
    assert data.qpos[1] - START[1] > 0.5 and abs(data.qpos[0]) < 0.1


def test_rover_wheel_speeds_follow_the_command():
    c = RoverController(RoverParams())
    assert np.allclose(c.step(np.array([0.5, 0, 0]), 0.01), 5.0)
    left, right = c.step(np.array([0, 0, 1.0]), 0.01)[:2]
    assert left < 0 < right and left == pytest.approx(-right)


def test_scenery_does_not_change_the_results():
    from locomotion.scenery import tree_scenery
    from undercanopy.tree import TreeParams, generate_tree

    pts = np.array([[0.0, -1.8], [0.6, -1.2]])
    scenery = tree_scenery(generate_tree(TreeParams(leaf_area_density=0.5), seed=0), pts)
    robot = HexapodParams()
    assert simulate(robot, None, FLAT, pts, scenery=scenery) == simulate(robot, None, FLAT, pts)


def test_upward_camera_looks_up():
    model, data = build(RoverParams(), FLAT, START, 0.3)
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "up")
    # A MuJoCo camera looks along -z of its own frame.
    assert -data.cam_xmat[cam].reshape(3, 3)[:, 2] == pytest.approx([0, 0, 1], abs=1e-9)

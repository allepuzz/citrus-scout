import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from locomotion.control import HexapodController, RoverController, SteerRoverController  # noqa: E402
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
    assert sample_terrain(TerrainParams(), 1).describe() == sample_terrain(TerrainParams(), 2).describe()


@pytest.mark.parametrize("robot", [RoverParams(), HexapodParams()])
def test_robot_reaches_points_on_flat_ground_and_is_deterministic(robot):
    pts = np.array([[0.0, -1.8], [0.6, -1.2]])
    a = simulate(robot, None, FLAT, pts)
    b = simulate(robot, None, FLAT, pts)
    assert a["n_reached"] == 2 and not a["tipped_over"]
    assert a["energy_J"] > 0 and a["distance_m"] > 1.0
    assert all(s["error_m"] <= TaskParams().reach_tolerance + 0.02 for s in a["stops"])
    assert a == b


def test_each_photograph_carries_the_camera_pose():
    stop = simulate(RoverParams(), None, FLAT, np.array([[0.0, -1.8]]))["stops"][0]
    rot = np.array(stop["camera_rot"])  # rows: image right, image down, optical axis
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9) and np.linalg.det(rot) > 0
    assert rot[2] == pytest.approx([0.0, 0.0, 1.0], abs=0.01)  # looking straight up
    assert rot[0] == pytest.approx([0.0, 1.0, 0.0], abs=0.05)  # the robot drove along +y
    assert stop["camera_pos"] == pytest.approx([0.0, -1.8, RoverParams().camera_height], abs=0.11)
    assert 0.0 <= stop["peak_speed_m_s"] < 0.01


def test_the_shutter_waits_for_a_still_camera_and_not_for_ever():
    point = np.array([[0.0, -1.8]])
    plain = simulate(HexapodParams(), None, FLAT, point)
    assert plain["shutter_wait_s_mean"] == TaskParams().settle_time and plain["n_not_still"] == 0
    waited = simulate(HexapodParams(), None, FLAT, point, TaskParams(still_rate_deg_s=0.25))
    stop = waited["stops"][0]
    assert stop["still"] and 1.0 <= stop["wait_s"] < 5.0 and stop["peak_omega_deg_s"] < 0.25
    never = simulate(HexapodParams(), None, FLAT, point, TaskParams(still_rate_deg_s=0.0))
    assert never["stops"][0]["wait_s"] == pytest.approx(5.0) and never["n_not_still"] == 1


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
    robot = RoverParams()
    model, _ = build(robot, FLAT, START, 0.0)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    assert names == ["wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr"]
    c = RoverController(robot)
    assert np.allclose(c.step(np.array([0.5, 0, 0]), 0.01), 5.0)
    fl, rl, fr, rr = c.step(np.array([0, 0, 1.0]), 0.01)
    assert fl == rl < 0 < fr == rr and fl == pytest.approx(-fr)


def test_rover_rockers_keep_four_wheels_on_a_bump():
    """One wheel on a 6 cm stone: the differential lets the others stay down."""
    robot = RoverParams()
    stone = np.array([[robot.wheelbase / 2, START[1] + robot.track / 2, 0.10, 0.10, 0.05, 0.0]])
    grid = np.zeros((351, 351))
    grid[0, 0] = 1e-3  # a height field needs some relief
    terrain = Terrain(TerrainParams(kind="orchard"), grid=grid, stones=stone)
    model, data = build(robot, terrain, START, 0.0)
    for _ in range(1500):
        mujoco.mj_step(model, data)
    tyres = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tyre_{n}") for n in ("fl", "rl", "fr", "rr")}
    touching = {g for c in data.contact[: data.ncon] for g in (c.geom1, c.geom2) if g in tyres}
    assert touching == tyres
    left = data.joint("rocker_l").qpos[0]
    right = data.joint("rocker_r").qpos[0]
    assert abs(left) > 0.02 and left == pytest.approx(-right, abs=2e-3)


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


# ----------------------------------------------------------------------- orchard ground

ORCHARD = TerrainParams(kind="orchard")


def test_orchard_ground_is_reproducible_and_differs_between_seeds():
    a, b, c = (sample_terrain(ORCHARD, s) for s in (5, 5, 6))
    assert np.array_equal(a.grid, b.grid) and np.array_equal(a.stones, b.stones)
    assert not np.array_equal(a.grid, c.grid)
    assert a.grid.min() == 0.0


def test_orchard_clutter_respects_the_configured_ranges():
    for seed in range(8):
        t = sample_terrain(ORCHARD, seed)
        p = t.params
        assert p.n_stones[0] <= len(t.stones) <= p.n_stones[1]
        assert p.n_hoses[0] <= len(t.hoses) <= p.n_hoses[1]
        for xy in (t.stones[:, :2], t.lemons):
            assert (np.linalg.norm(xy - np.array(p.start_xy), axis=1) > p.start_clear).all()
            assert (np.linalg.norm(xy, axis=1) < p.clutter_radius).all()


def test_orchard_height_lookup_matches_the_simulated_ground():
    terrain = sample_terrain(ORCHARD, 2)
    model, data = build(RoverParams(), terrain, START, 0.0)
    mujoco.mj_forward(model, data)
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    geom = np.zeros(1, dtype=np.int32)
    group = np.zeros(6, dtype=np.uint8)
    for x, y in [(2.9, 2.9), (-2.7, 1.1), (3.1, -3.0)]:  # corners, away from clutter
        dist = mujoco.mj_ray(model, data, np.array([x, y, 3.0]), np.array([0, 0, -1.0]), None, 1, -1, geom)
        if geom[0] == ground:
            assert 3.0 - dist == pytest.approx(float(terrain.height(x, y)), abs=0.004)


def test_planner_goes_round_stones_and_reports_blocked_goals():
    from locomotion.planner import GridMap

    terrain = sample_terrain(ORCHARD, 0)
    robot = RoverParams()
    grid = GridMap(terrain, robot)
    stone = terrain.stones[0]
    assert grid.plan(np.array(START), stone[:2]) is None  # a goal on a stone is blocked
    assert grid.plan(np.array(START), np.zeros(2)) is None  # so is the trunk
    path = grid.plan(np.array(START), np.array([0.0, 2.4]))  # the far side of the tree
    assert path is not None and np.allclose(path[-1], [0.0, 2.4])
    pts = [np.array(START)] + path
    for a, b in zip(pts, pts[1:]):
        for t in np.linspace(0, 1, 50):
            q = a + t * (b - a)
            assert np.linalg.norm(q) >= terrain.params.trunk_radius + robot.half_width
            d = np.linalg.norm(terrain.stones[:, :2] - q, axis=1) - terrain.stones[:, 2:4].max(axis=1)
            assert (d >= grid.params.stone_clearance - grid.params.cell).all()


def test_loose_lemons_do_not_shift_the_robot_joints():
    terrain = sample_terrain(ORCHARD, 1)
    robot = HexapodParams()
    model, data = build(robot, terrain, START, 0.0)
    assert model.nq == 7 + 18 + 7 * len(terrain.lemons)
    assert np.allclose(data.qpos[7:25], leg_ik(robot, robot.neutral_feet).ravel())


# ------------------------------------------------------------- steered rover


def _drive(command, seconds=4.0, yaw=0.0):
    from locomotion.models import SteerRoverParams

    robot = SteerRoverParams()
    model, data = build(robot, FLAT, START, yaw)
    controller = SteerRoverController(robot)
    worst_torque = 0.0
    for _ in range(int(seconds / 0.01)):
        data.ctrl[:] = controller.step(np.array(command), 0.01)
        for _ in range(5):
            mujoco.mj_step(model, data)
        worst_torque = max(worst_torque, float(np.abs(data.actuator_force[4:]).max()))
    return robot, model, data, worst_torque


def _yaw(data):
    w, x, y, z = data.qpos[3:7]
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def test_steered_rover_actuators_and_mass():
    from locomotion.models import SteerRoverParams

    robot = SteerRoverParams()
    model, _ = build(robot, FLAT, START, 0.0)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    corners = ["fl", "rl", "fr", "rr"]
    assert names == [f"wheel_{c}" for c in corners] + [f"steer_{c}" for c in corners]
    chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    assert model.body_subtreemass[chassis] == pytest.approx(robot.total_mass, abs=0.01)  # spokes and axles weigh a few grams
    # Each kingpin passes through its wheel centre.
    for c in corners:
        steer, wheel = model.body(f"steer_{c}"), model.body(f"wheel_{c}")
        assert np.allclose(wheel.pos[:2], 0.0) and steer.id == wheel.parentid[0]


def test_steered_rover_drives_sideways_without_turning():
    robot, model, data, torque = _drive([0.0, 0.3, 0.0])
    moved = data.qpos[:2] - np.array(START)
    assert moved[1] > 0.8 and abs(moved[0]) < 0.05
    assert abs(_yaw(data)) < 0.05
    steer = np.array([data.joint(f"steer_{c}").qpos[0] for c in ("fl", "rl", "fr", "rr")])
    assert np.allclose(np.abs(steer), np.pi / 2, atol=0.05)  # the wheels really turned
    assert torque < robot.max_steer_torque  # and the servos did not saturate


def test_steered_rover_turns_on_the_spot():
    robot, model, data, _ = _drive([0.0, 0.0, 0.8], seconds=3.0)
    assert np.linalg.norm(data.qpos[:2] - np.array(START)) < 0.03
    assert 1.5 < _yaw(data) < 2.4
    # Every wheel is square to the line from the centre to itself.
    steer = np.array([data.joint(f"steer_{c}").qpos[0] for c in ("fl", "rl", "fr", "rr")])
    radial = np.arctan2(robot.wheel_xy[:, 1], robot.wheel_xy[:, 0])
    assert np.allclose(np.abs(np.cos(steer - radial)), 0.0, atol=0.06)


def test_steered_rover_reaches_the_points_on_flat_ground():
    from locomotion.models import SteerRoverParams

    points = np.array([[0.6, -1.2], [-0.6, -1.2], [-0.6, 0.6]])
    result = simulate(SteerRoverParams(), None, FLAT, points)
    assert result["n_reached"] == 3 and not result["tipped_over"]


# ------------------------------------------------------------------ validity


def test_a_flat_run_passes_every_validity_check():
    from locomotion.models import SteerRoverParams

    points = np.array([[0.6, -1.2], [-0.6, -1.2]])
    for robot in (RoverParams(), SteerRoverParams(), HexapodParams()):
        validity = simulate(robot, None, FLAT, points)["validity"]
        assert validity["valid"], (robot.kind, validity["checks"])
        assert 0 < validity["peak_torque_frac"] <= 1.0


def test_the_monitor_catches_a_push_and_free_energy():
    from locomotion.validity import ValidityMonitor

    robot = RoverParams()
    model, data = build(robot, FLAT, START, 0.0)
    monitor = ValidityMonitor(model, data, robot)
    data.xfrc_applied[_chassis(model), 2] = 300.0  # an invisible hand lifts the rover
    for _ in range(200):
        mujoco.mj_step(model, data)
        monitor.step(data)
    checks = monitor.report()["checks"]
    assert not checks["no_external_force"] and not checks["energy_balance"]


def test_the_monitor_catches_a_joint_without_a_motor():
    from locomotion.validity import structure_problems

    model, _ = build(RoverParams(), FLAT, START, 0.0)
    assert structure_problems(model) == []
    model.actuator_trnid[0, 0] = model.actuator_trnid[1, 0]  # wheel fl loses its motor
    assert any("wheel_fl" in p for p in structure_problems(model))


# -------------------------------------------------------------------- photos


def test_photos_light_up_only_hidden_leaves_and_never_twice():
    from locomotion.photos import LeafPlan, Reveal
    from locomotion.scenery import tree_scenery
    from undercanopy.tree import TreeParams, generate_tree

    tree = generate_tree(TreeParams(crown_radius=1.8, leaf_area_density=1.0), seed=0)
    points = np.array([[0.6, 0.0], [-0.6, 0.6]])
    plan = LeafPlan(tree, points)
    # Every leaf is in exactly one set, and no set is a single flat leaf.
    assert sorted(np.concatenate(plan.groups).tolist()) == list(range(len(tree.leaf_centres)))
    assert plan.sizes.min() >= 2
    assert all(not pts for pts, out in zip(plan.points, plan.outside) if out)

    model, data = build(RoverParams(), FLAT, START, 0.0,
                        scenery=tree_scenery(tree, points, None, plan.groups))
    reveal = Reveal(tree, plan, {})
    reveal.update(model, data, [])
    assert reveal.counts["leaves_found_pct"] == 0 and reveal.counts["leaves_outside_pct"] > 0
    stops = [{"point": 0, "reached": True}]
    reveal.update(model, data, stops)
    first = reveal.counts["leaves_found_pct"]
    assert first > 0 and reveal.flashing(data)
    reveal.update(model, data, stops)  # the same stop again changes nothing
    assert reveal.counts["leaves_found_pct"] == first and reveal.n_photos == 1
    stops.append({"point": 1, "reached": False})  # a point never reached takes no photo
    reveal.update(model, data, stops)
    assert reveal.counts["leaves_found_pct"] == first


# ------------------------------------------------------------------- explore


def test_the_explorer_closes_the_outline_of_the_tree():
    from locomotion.explore import CANOPY, UNKNOWN, Explorer
    from locomotion.models import SteerRoverParams
    from undercanopy.tree import TreeParams, generate_tree

    tree = generate_tree(TreeParams(crown_radius=1.0, leaf_area_density=4.0), seed=0)
    explorer = Explorer(tree)
    result = simulate(SteerRoverParams(), None, FLAT, np.zeros((0, 2)), explorer=explorer)
    assert result["exploration"]["edges_left"] == 0 and result["n_reached"] >= 2
    assert result["validity"]["valid"]
    # Every cell well inside the crown's footprint was looked at and found under the tree.
    cells = np.argwhere(np.ones_like(explorer.map, dtype=bool))
    r = np.linalg.norm(explorer.xy_of(cells), axis=1).reshape(explorer.map.shape)
    assert (explorer.map[r < 0.6] == CANOPY).all()
    # And far outside it nothing was called tree.
    assert not (explorer.map[r > 1.6] == CANOPY).any()
    assert (explorer.map == UNKNOWN).any()  # it did not wander over the whole field


def test_a_photo_under_known_tree_is_worth_more_and_less_once_taken():
    from locomotion.explore import CANOPY, Explorer
    from undercanopy.tree import TreeParams, generate_tree

    explorer = Explorer(generate_tree(TreeParams(crown_radius=1.0, leaf_area_density=4.0), seed=0))
    assert explorer.value((0.0, 0.0)) == 0.0  # nothing is known yet
    explorer.map[np.linalg.norm(explorer.centres, axis=2) < 1.0] = CANOPY
    inside, edge, outside = (explorer.value(xy) for xy in ((0.0, 0.0), (1.0, 0.0), (3.0, 0.0)))
    assert inside == 1.0 and 0.0 < edge < inside and outside == 0.0
    explorer.covered += explorer.footprint((0.0, 0.0))
    assert explorer.value((0.0, 0.0)) == 0.5


def test_every_photo_of_an_exploring_robot_carries_its_value():
    from locomotion.explore import Explorer
    from locomotion.models import SteerRoverParams
    from undercanopy.tree import TreeParams, generate_tree

    tree = generate_tree(TreeParams(crown_radius=1.0, leaf_area_density=4.0), seed=0)
    result = simulate(SteerRoverParams(), None, FLAT, np.zeros((0, 2)), explorer=Explorer(tree))
    values = [s["value"] for s in result["stops"] if s["reached"]]
    assert len(values) >= 2 and all(0.0 <= v <= 1.0 for v in values) and max(values) > 0.2


def test_steered_wheel_settles_when_one_way_is_out_of_range():
    """A heading out of range one way and a long turn the other must not stall the wheels."""
    from locomotion.models import SteerRoverParams

    controller = SteerRoverController(SteerRoverParams())
    controller.angle[:] = controller.target[:] = 1.5
    command = np.array([0.4, -0.28, 0.0])  # heading -0.6 rad: its opposite, 2.5, is out of range
    for _ in range(300):
        out = controller.step(command, 0.01)
    assert np.all(np.abs(out[:4]) > 1.0)  # the wheels drive
    assert np.allclose(out[4:], np.arctan2(-0.28, 0.4), atol=0.01)


def test_exploring_robot_gives_up_on_a_goal_it_cannot_approach():
    from locomotion.explore import Explorer, ExploreParams
    from locomotion.models import RoverParams, TerrainParams, sample_terrain
    from locomotion.control import DriveParams
    from locomotion.sim import TaskParams, simulate
    from undercanopy.tree import TreeParams, generate_tree

    class Stuck(Explorer):
        def next_goal(self, xy):
            self.asked = getattr(self, "asked", 0) + 1
            return np.array([0.0, 2.0]) if self.asked == 1 else None

    tree = generate_tree(TreeParams(leaf_area_density=0.5), seed=0)
    explorer = Stuck(tree, ExploreParams(give_up_after=2.0))
    robot = RoverParams(max_wheel_torque=1e-6)  # motors too weak to move it
    result = simulate(robot, DriveParams(), sample_terrain(TerrainParams(kind="flat"), 0),
                      np.zeros((0, 2)), TaskParams(), explorer=explorer)
    stop = result["stops"][0]
    assert not stop["reached"] and stop["travel_time"] < 4.0


# ------------------------------------------------------- hexapod that feels the ground


def test_touch_feet_reach_down_only_while_they_feel_nothing():
    from locomotion.control import HexapodTouchController
    from locomotion.models import HexapodParams

    controller = HexapodTouchController(HexapodParams())
    controller.sense(np.array([1, 1, 1, 0, 1, 1], dtype=bool), np.zeros(2))
    for _ in range(40):
        controller.step(np.zeros(3), 0.01)
    assert controller.z[3] < -0.05  # the foot in the air went down for the ground
    assert np.allclose(np.delete(controller.z, 3), 0.0, atol=0.01)  # the others stayed


def test_touch_hexapod_crosses_ridges_that_stop_the_blind_one():
    from locomotion.models import HexapodParams, TerrainParams, sample_terrain
    from locomotion.control import GaitParams, TouchGaitParams
    from locomotion.sim import simulate

    terrain = sample_terrain(TerrainParams(kind="ridged", ridge_height=0.15), seed=0)
    points = np.array([[0.0, -1.2], [0.6, -0.6], [0.6, 0.6]])
    blind = simulate(HexapodParams(), GaitParams(), terrain, points)
    touch = simulate(HexapodParams(), TouchGaitParams(), terrain, points)
    assert touch["n_reached"] == 3 and touch["n_reached"] > blind["n_reached"]
    assert touch["validity"]["valid"], touch["validity"]["checks"]
    assert touch["shutter_tilt_deg_mean"] < 3.0  # it photographs level


def test_project_puts_a_point_ahead_at_the_centre_and_scales_with_depth():
    from locomotion.photos import project

    position, forward, up = np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    points = np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 1.0], [4.0, 0.0, 1.0], [2.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])
    xy, depth = project(points, position, forward, up, focal_px=100.0, size=(640, 480))
    assert np.allclose(xy[0], [320, 240])
    assert np.allclose(xy[1], [320, 190])  # above the centre: smaller y
    assert np.allclose(xy[2], [320, 215])  # twice as far, half the offset
    assert xy[3][0] > 320  # forward x up points to the camera's right
    assert depth[4] < 0


# --------------------------------------------------------------- leaves seen


def test_blur_leaves_a_still_camera_sharp_and_grows_with_speed_and_nearness():
    from locomotion.leaves_seen import blur_px
    from undercanopy.camera import upward_camera

    cam = upward_camera(0.0, 0.0, 0.3)
    points = np.array([[0.0, 0.0, 1.3], [0.0, 0.0, 2.3], [0.0, 0.0, 0.0]])
    assert blur_px(cam, points, 0.0, 0.0, 0.01)[:2] == pytest.approx([0.0, 0.0])
    turning = blur_px(cam, points, 0.1, 0.0, 0.01)
    assert turning[:2] == pytest.approx([0.1 * 0.01 * cam.focal_px] * 2)  # depth does not matter
    sliding = blur_px(cam, points, 0.0, 0.1, 0.01)
    assert sliding[0] == pytest.approx(2 * sliding[1]) and np.isinf(sliding[2])


def test_a_level_robot_camera_sees_what_the_leaf_study_camera_sees():
    from locomotion.leaves_seen import leaves_seen, stop_camera, undersides
    from undercanopy.camera import upward_camera
    from undercanopy.leaves import LeafParams
    from undercanopy.tree import TreeParams, generate_tree
    from undercanopy.visibility import Scene

    tree = generate_tree(TreeParams(leaf_area_density=1.0), seed=0)
    intrinsics = {"hfov_deg": 66.0, "width": 4608, "height": 2592}
    cfg = {"camera": intrinsics, "exposure_s": [0.01],
           "leaves": {"n_side": 3, "min_visible_frac": 0.5, "min_px_per_mm": [0.25, 0.5]}}
    grid = [upward_camera(0.6, 0.0, 0.3, **intrinsics), upward_camera(-0.6, 0.6, 0.3, **intrinsics)]
    still = {"reached": True, "peak_omega_deg_s": 0.0, "peak_speed_m_s": 0.0}
    stops = [{**still, "point": 0, "camera_pos": grid[0].position.tolist(),
              "camera_rot": grid[0].rotation.tolist()},
             {"point": 1, "reached": False}]
    assert np.array_equal(undersides(Scene(tree), stop_camera(stops[0], intrinsics), LeafParams(), 0.25),
                          undersides(Scene(tree), grid[0], LeafParams(), 0.25))
    outside = np.zeros(len(tree.leaf_centres))
    seen = leaves_seen(tree, stops, grid, cfg, outside)
    for t in ("0.25", "0.5"):
        assert seen["posed"][t] == seen["reached"][t] == seen["blurred_10ms"][t]
        assert 0 < seen["reached"][t]["lower"] < seen["grid"][t]["lower"]
        assert seen["grid"][t]["hidden"] == seen["grid"][t]["lower"]  # nothing seen from outside
    # A camera that turns during the exposure sees less sharply, never more.
    stops[0]["peak_omega_deg_s"] = 30.0
    shaken = leaves_seen(tree, stops, grid, cfg, outside)
    assert shaken["blurred_10ms"]["0.5"]["lower"] < seen["blurred_10ms"]["0.5"]["lower"]
    assert shaken["posed"] == seen["posed"]
    # A tree on a raised bed is lifted with the ground the robot stands on.
    lifted = [{**stops[0], "camera_pos": (grid[0].position + [0.0, 0.0, 0.2]).tolist(),
               "peak_omega_deg_s": 0.0}, stops[1]]
    assert leaves_seen(tree, lifted, grid, cfg, outside, ground=0.2)["posed"] == seen["posed"]

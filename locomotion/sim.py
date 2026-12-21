"""One robot, one terrain, one photo route: simulate and measure."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from .control import (HexapodController, HexapodTouchController, NavParams, RoverController,
                      SteerRoverController, TouchGaitParams, navigate)
from .models import Terrain, build
from .validity import ValidityMonitor, speed_limits
from .planner import GridMap, PlannerParams


@dataclass(frozen=True)
class TaskParams:
    reach_tolerance: float = 0.10  # camera within this of a photo point counts as there [m]
    via_tolerance: float = 0.15  # same for the detour points around the trunk [m]
    point_timeout: float = 60.0  # give up on a point after this long [s]
    settle_time: float = 1.0  # wait after the stop command before the shutter [s]
    shutter_window: float = 0.2  # length of the measurement window [s]
    # With a rate given, the robot goes on waiting after ``settle_time`` until its
    # gyroscope has read below it for ``still_window``, and for ``settle_max`` at most.
    still_rate_deg_s: float | None = None
    still_window: float = 0.2  # [s]
    settle_max: float = 5.0  # [s] after the stop command
    trunk_margin: float = 0.10  # clearance kept between the robot side and the trunk [m]
    start_xy: tuple[float, float] = (0.0, -2.4)
    start_yaw: float = float(np.pi / 2)
    warmup: float = 1.0  # let the robot settle on the ground before the clock starts [s]
    control_dt: float = 0.01
    timestep: float = 0.002
    tipped_over_deg: float = 60.0  # the run ends if the chassis tilts beyond this

    def describe(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- route


def order_points(points: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Greedy nearest-neighbour order, starting from ``start``. Returns indices."""
    left = list(range(len(points)))
    here, order = np.asarray(start, dtype=float), []
    while left:
        nxt = min(left, key=lambda i: (round(float(np.linalg.norm(points[i] - here)), 9), i))
        order.append(nxt)
        left.remove(nxt)
        here = points[nxt]
    return np.array(order)


def _closest_on_segment(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(-(a @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return a + t * ab


def detour(a: np.ndarray, b: np.ndarray, clearance: float, depth: int = 0) -> list[np.ndarray]:
    """Via points so that a -> vias -> b stays ``clearance`` away from the trunk axis."""
    c = _closest_on_segment(a, b)
    d = float(np.linalg.norm(c))
    if d >= clearance or depth >= 4:
        return []
    if d > 1e-6:
        out = c / d
    else:  # the segment passes through the axis: step aside, to the left of travel
        ab = (b - a) / np.linalg.norm(b - a)
        out = np.array([-ab[1], ab[0]])
    via = out * clearance * 1.4
    return detour(a, via, clearance, depth + 1) + [via] + detour(via, b, clearance, depth + 1)


def plan_route(points: np.ndarray, start: np.ndarray, clearance: float) -> list[tuple[np.ndarray, int]]:
    """Waypoints as (xy, photo index), with -1 for detour points."""
    route, here = [], np.asarray(start, dtype=float)
    for i in order_points(points, here):
        route += [(v, -1) for v in detour(here, points[i], clearance)]
        route.append((points[i], int(i)))
        here = points[i]
    return route


# --------------------------------------------------------------------------- simulation


def _pose(data: mujoco.MjData, chassis: int):
    rot = data.xmat[chassis].reshape(3, 3)
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    tilt = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1))))
    return data.xpos[chassis, :2].copy(), yaw, tilt


def simulate(robot, controller_params, terrain: Terrain, points: np.ndarray,
             task: TaskParams | None = None, nav: NavParams | None = None,
             on_frame=None, scenery=None, planner: PlannerParams | None = None,
             build_options: dict | None = None, explorer=None) -> dict:
    """Drive the route and return the metrics of HYPOTHESES.md (addendum of 2026-12-12).

    ``on_frame(model, data, stops)`` is called after every control step, for
    rendering; ``stops`` is the list of photo stops so far. ``scenery`` is
    passed to ``build`` and does not change the physics.

    On orchard ground each leg is planned with A* from where the robot actually
    is (``planner``); a point with no path to it is recorded as blocked. On the
    other terrains legs are straight, with a detour around the trunk.
    """
    task, nav = task or TaskParams(), nav or NavParams()
    model, data = build(robot, terrain, task.start_xy, task.start_yaw, task.timestep, scenery,
                        **(build_options or {}))
    if robot.kind == "rover":
        controller = RoverController(robot, controller_params)
    elif robot.kind == "steer_rover":
        controller = SteerRoverController(robot, controller_params)
    elif isinstance(controller_params, TouchGaitParams):
        controller = HexapodTouchController(robot, controller_params)
    else:
        controller = HexapodController(robot, controller_params)
    chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "camera")
    velocity = np.zeros(6)  # of the camera, angular then linear
    act_dof = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    substeps = int(round(task.control_dt / task.timestep))
    clearance = terrain.params.trunk_radius + robot.half_width + task.trunk_margin
    orchard = terrain.params.kind == "orchard"
    grid = GridMap(terrain, robot, planner) if orchard else None
    order = order_points(points, np.array(task.start_xy)) if len(points) else []
    if explorer is not None:
        explorer.bind(grid, clearance)

    monitor = ValidityMonitor(model, data, robot)
    torque_max = model.actuator_forcerange[:, 1].copy()
    speed_max = speed_limits(robot)

    inertia = np.zeros(model.nu)  # what each motor turns, taken at the starting pose
    for k, dof in enumerate(act_dof):
        unit, out = np.zeros(model.nv), np.zeros(model.nv)
        unit[dof] = 1.0
        mujoco.mj_mulM(model, data, out, unit)
        inertia[k] = out[dof]

    def motor_limits() -> None:
        """A motor's torque falls in a straight line from its maximum at rest to
        nothing at its top speed, so it cannot drive a joint faster than that.
        Within one time step it also gets no more torque than would take the
        joint exactly to top speed, or a light joint would jump past it."""
        speed = data.qvel[act_dof]
        frac = speed / speed_max
        room = inertia / model.opt.timestep
        up = np.minimum(torque_max * np.clip(1.0 - frac, 0.0, 1.0), room * (speed_max - speed))
        down = np.minimum(torque_max * np.clip(1.0 + frac, 0.0, 1.0), room * (speed_max + speed))
        model.actuator_forcerange[:, 1] = np.maximum(up, 0.0)
        model.actuator_forcerange[:, 0] = -np.maximum(down, 0.0)

    state = {"energy": 0.0, "distance": 0.0, "last_xy": None, "tipped": False}
    stops: list[dict] = []

    feet = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"foot{i}"): i for i in range(6)}
    force = np.zeros(6)

    def sensors() -> tuple:
        """Foot switches, closed above 2 N, and how much the body leans along its x and y."""
        closed = np.zeros(6, dtype=bool)
        for j in range(data.ncon):
            con = data.contact[j]
            leg = feet.get(con.geom1, feet.get(con.geom2))
            if leg is not None:
                mujoco.mj_contactForce(model, data, j, force)
                closed[leg] |= force[0] > 2.0
        return closed, data.xmat[chassis].reshape(3, 3)[2, :2].copy()

    def advance(command: np.ndarray, moving_log: list | None = None) -> tuple:
        if hasattr(controller, "sense"):
            controller.sense(*sensors())
        data.ctrl[:] = controller.step(command, task.control_dt)
        for _ in range(substeps):
            motor_limits()
            mujoco.mj_step(model, data)
            monitor.step(data)
            power = np.abs(data.actuator_force * data.qvel[act_dof]).sum()
            state["energy"] += power * task.timestep
        xy, yaw, tilt = _pose(data, chassis)
        if state["last_xy"] is not None:
            state["distance"] += float(np.linalg.norm(xy - state["last_xy"]))
        state["last_xy"] = xy
        omega = float(np.degrees(np.linalg.norm(data.qvel[3:6])))
        if moving_log is not None:
            moving_log.append(omega)
        if tilt > task.tipped_over_deg:
            state["tipped"] = True
        if on_frame is not None:
            on_frame(model, data, stops)
        return xy, yaw, tilt, omega

    zero = np.zeros(3)
    for _ in range(int(round(task.warmup / task.control_dt))):
        xy, yaw, tilt, _ = advance(zero)
    t0, hold_yaw = data.time, yaw
    state.update(energy=0.0, distance=0.0)

    moving_omega, n_waypoints = [], 0
    here = np.array(task.start_xy, dtype=float)  # last planned position, for the straight legs
    def goals():
        """The fixed photo points in order or, with an explorer, wherever it asks to go next."""
        if explorer is None:
            yield from ((int(k), points[k]) for k in order)
            return
        k = 0
        while (goal := explorer.next_goal(xy)) is not None:
            yield k, goal
            k += 1

    for photo, goal in goals():
        if state["tipped"]:
            break
        if orchard:
            path = grid.plan(xy, goal)
        else:
            path = detour(here, goal, clearance) + [goal]
            here = goal
        if path is None:
            stops.append({"point": int(photo), "reached": False, "blocked": True, "travel_time": 0.0})
            if explorer is not None:
                explorer.failed()
            continue
        n_waypoints += len(path)
        t_start, reached, k = data.time, False, 0
        # An exploring robot gives up on a goal once it has stopped getting nearer.
        patience = explorer.params.give_up_after if explorer is not None else np.inf
        best, t_best = (0, np.inf), data.time
        while data.time - t_start < task.point_timeout and not state["tipped"]:
            last = k == len(path) - 1
            left = float(np.linalg.norm(path[k] - xy))
            if k > best[0] or left < best[1] - 0.05:
                best, t_best = (k, left), data.time
            elif data.time - t_best > patience:
                break
            if np.linalg.norm(path[k] - xy) <= (task.reach_tolerance if last else task.via_tolerance):
                if last:
                    reached = True
                    break
                k += 1
                continue
            xy, yaw, tilt, _ = advance(navigate(controller, nav, xy, yaw, path[k], hold_yaw),
                                       moving_omega)
        stop = {"point": int(photo), "reached": reached, "blocked": False,
                "travel_time": data.time - t_start}
        if reached:
            turning = []  # the gyroscope since the stop command
            for _ in range(int(round(task.settle_time / task.control_dt))):
                xy, yaw, tilt, omega = advance(zero)
                turning.append(omega)
            if task.still_rate_deg_s is not None:
                n_still = int(round(task.still_window / task.control_dt))
                while (max(turning[-n_still:]) >= task.still_rate_deg_s
                       and len(turning) * task.control_dt < task.settle_max):
                    turning.append(advance(zero)[3])
                stop.update(wait_s=len(turning) * task.control_dt,
                            still=bool(max(turning[-n_still:]) < task.still_rate_deg_s))
            window, speed = [], 0.0
            for _ in range(int(round(task.shutter_window / task.control_dt))):
                window.append(advance(zero))
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, camera, velocity, 0)
                speed = max(speed, float(np.linalg.norm(velocity[3:])))
            xy, yaw = window[-1][0], window[-1][1]
            # The lens: x forward, y left, z up in the chassis, looking along z.
            stop.update(camera_pos=data.xpos[camera].tolist(),
                        camera_rot=data.xmat[camera].reshape(3, 3).T.tolist(),
                        peak_speed_m_s=speed)
            stop.update(peak_omega_deg_s=max(w[3] for w in window),
                        tilt_deg=float(np.mean([w[2] for w in window])),
                        error_m=float(np.linalg.norm(goal - xy)),
                        xy=[float(xy[0]), float(xy[1])])
            if explorer is not None:
                stop["new_cells"] = explorer.photo(model, data)
                stop["value"] = explorer.last_value
        elif explorer is not None:
            explorer.failed()
        stops.append(stop)

    done = [s for s in stops if s["reached"]]
    n = len(points) if explorer is None else len(stops)
    return {
        "n_points": n,
        "n_reached": len(done),
        "n_blocked": sum(s["blocked"] for s in stops),
        "reached_frac": len(done) / n,
        "tipped_over": state["tipped"],
        "route_time_s": float(data.time - t0),
        "distance_m": state["distance"],
        "energy_J": state["energy"],
        "energy_per_m_J": state["energy"] / state["distance"] if state["distance"] > 0 else None,
        "moving_rms_omega_deg_s": float(np.sqrt(np.mean(np.square(moving_omega)))) if moving_omega else None,
        "shutter_peak_omega_deg_s_mean": float(np.mean([s["peak_omega_deg_s"] for s in done])) if done else None,
        "shutter_peak_omega_deg_s_max": float(np.max([s["peak_omega_deg_s"] for s in done])) if done else None,
        "shutter_tilt_deg_mean": float(np.mean([s["tilt_deg"] for s in done])) if done else None,
        "shutter_tilt_deg_max": float(np.max([s["tilt_deg"] for s in done])) if done else None,
        "shutter_wait_s_mean": float(np.mean([s.get("wait_s", task.settle_time) for s in done])) if done else None,
        "n_not_still": sum(not s.get("still", True) for s in done),
        "n_waypoints": n_waypoints,
        "validity": monitor.report(),
        "exploration": explorer.summary() if explorer is not None else None,
        "stops": stops,
    }

"""Native CommonRoad scenario adapter (S38).

Reads a CommonRoad scenario with ``commonroad-io`` and emits the internal
scenario schema used by the S38 harnesses:

    {id, pred, gt, agents, map_data, source, path, planner, route_lanelets}

The ego plan is produced by an in-repo route planner: a lanelet-successor
route (or a goal connector when the graph is disconnected) tracked by a
kinematic pure-pursuit controller. With ``route_provider='official'`` it
first asks a compatible venv's ``commonroad-route-planner`` for the route
lanelet IDs via ``experiments/commonroad_route_provider.py`` and falls back
to the in-repo graph when there is no route. Recorded obstacle predictions
are used when present, otherwise constant-velocity rollouts. The official
2024/2025 route planners need ``commonroad-drivability-checker`` (C++,
Boost, CMake) and are not installed here; the 2022.3 pure-Python planner is
the supported official option (see requirements-s38.txt). ``gt`` equals the
planned path, so L2 is not meaningful for this source; safety and repair
metrics are.

``build_selftest_scenario`` constructs a minimal CommonRoad XML in the
standard format, so the adapter can be exercised without downloading a
dataset. ``commonroad-io`` is imported lazily.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def commonroad_available() -> bool:
    try:
        import commonroad  # noqa: F401
    except Exception:
        return False
    return True


def _scalar(value) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    start = getattr(value, "start", None)
    if start is not None:
        return float(start)
    center = getattr(value, "center", None)
    if center is not None:
        return float(center)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _to_ego(points: np.ndarray, origin: np.ndarray, theta: float) -> np.ndarray:
    rel = np.asarray(points, dtype=float) - origin
    c, s = math.cos(-theta), math.sin(-theta)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    return rel @ rot.T


def _vertices(value) -> np.ndarray:
    """Accept a numpy array or a CommonRoad ``Bound`` object."""
    if value is None:
        return np.zeros((0, 2), dtype=float)
    verts = getattr(value, "vertices", value)
    return np.asarray(verts, dtype=float)


def _xy(value) -> np.ndarray:
    """Accept a numpy array, a shapely Point, or a CommonRoad point."""
    if value is None:
        return np.zeros(2, dtype=float)
    x = getattr(value, "x", None)
    y = getattr(value, "y", None)
    if x is not None and y is not None:
        return np.array([float(x), float(y)], dtype=float)
    arr = np.asarray(value, dtype=float).ravel()
    if arr.size >= 2:
        return arr[:2]
    raise ValueError(f"cannot read a 2-D position from {type(value)!r}")


def _cv_rollout(position, orientation: float, velocity: float, n: int, dt: float):
    steps = np.arange(n, dtype=float) * dt
    heading = np.array([math.cos(orientation), math.sin(orientation)])
    return np.asarray(position, dtype=float) + steps[:, None] * velocity * heading


def build_selftest_scenario(
    path: Optional[str] = None,
    ego_velocity: float = 10.0,
    obstacle_x: float = 9.0,
    obstacle_velocity: float = 0.0,
    lane_length: float = 40.0,
) -> Path:
    """Write a minimal, valid CommonRoad XML and return its path.

    Parameters let the benchmark fixture vary the ego speed and the
    obstacle placement while keeping a native CommonRoad file.
    """
    from commonroad.common.common_lanelet import LaneletType
    from commonroad.common.file_reader import CommonRoadFileReader  # noqa: F401
    from commonroad.common.file_writer import CommonRoadFileWriter
    from commonroad.common.util import FileFormat, Interval
    from commonroad.common.writer.file_writer_interface import (
        OverwriteExistingFile,
    )
    from commonroad.geometry.obstacle_shapes.rect_obstacle_shape import (
        RectObstacleShape,
    )
    from commonroad.geometry.occupancy.rect_occupancy import RectOccupancy
    from commonroad.planning.goal import GoalRegion
    from commonroad.planning.planning_problem import (
        PlanningProblem,
        PlanningProblemSet,
    )
    from commonroad.scenario.lanelet import Lanelet
    from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
    from commonroad.scenario.scenario import Scenario, Tag
    from commonroad.scenario.state import InitialState, State
    from shapely.geometry import Point

    lane_length = max(float(lane_length), float(obstacle_x) + 10.0, 20.0)
    xs = np.arange(0.0, lane_length + 1e-6, 10.0)
    if xs[-1] < lane_length:
        xs = np.append(xs, lane_length)
    center = np.column_stack([xs, np.zeros_like(xs)])
    left = center + np.array([0.0, 1.75])
    right = center - np.array([0.0, 1.75])
    scenario = Scenario(dt=0.1, tags={Tag.URBAN})
    scenario.lanelet_network.add_lanelet(
        Lanelet(left, center, right, 1, lanelet_type={LaneletType.URBAN})
    )
    ego_state = InitialState(
        time_step=0,
        position=np.array([0.0, 0.0]),
        orientation=0.0,
        velocity=float(ego_velocity),
        yaw_rate=0.0,
        slip_angle=0.0,
    )
    scenario.add_objects(
        DynamicObstacle(
            obstacle_id=100,
            obstacle_type=ObstacleType.CAR,
            obstacle_shape=RectObstacleShape(width=1.8, length=4.5),
            initial_state=InitialState(
                time_step=0,
                position=np.array([float(obstacle_x), 0.0]),
                orientation=0.0,
                velocity=float(obstacle_velocity),
                yaw_rate=0.0,
                slip_angle=0.0,
            ),
        )
    )
    goal_state = State(time_step=Interval(0, 10))
    goal_state.position = RectOccupancy(
        Point(max(lane_length - 5.0, 5.0), 0.0), 1.8, 4.5, 0.0
    )
    planning_problem = PlanningProblem(
        planning_problem_id=1,
        initial_state=ego_state,
        goal_region=GoalRegion([goal_state]),
    )
    problem_set = PlanningProblemSet([planning_problem])
    writer = CommonRoadFileWriter(
        scenario,
        problem_set,
        author="asp-safety",
        affiliation="EDI",
        source="selftest",
        tags={Tag.URBAN},
        file_format=FileFormat.XML,
    )
    target = Path(path) if path else Path(tempfile.gettempdir()) / "cr_selftest_s38.xml"
    target.parent.mkdir(parents=True, exist_ok=True)
    writer.write_to_file(
        str(target), overwrite_existing_file=OverwriteExistingFile.ALWAYS
    )
    return target


def _polyline_segments(ref: np.ndarray):
    a = ref[:-1]
    b = ref[1:]
    seg = b - a
    lengths = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lengths)])
    return a, seg, lengths, cum


def _polyline_length(ref: np.ndarray) -> float:
    if ref is None or len(ref) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(ref, axis=0), axis=1)))


def _project_to_polyline(point, ref):
    if ref is None or len(ref) == 0:
        return 0.0, float("inf"), 0
    if len(ref) == 1:
        return 0.0, float(np.linalg.norm(point - ref[0])), 0
    a, seg, lengths, cum = _polyline_segments(ref)
    denom = np.maximum(lengths * lengths, 1e-9)
    t = np.clip(np.sum((point - a) * seg, axis=1) / denom, 0.0, 1.0)
    proj = a + t[:, None] * seg
    dist = np.linalg.norm(point - proj, axis=1)
    idx = int(np.argmin(dist))
    s = float(cum[idx] + t[idx] * lengths[idx])
    return s, float(dist[idx]), idx


def _point_at_arc(ref: np.ndarray, s: float):
    total = _polyline_length(ref)
    s = min(max(float(s), 0.0), total)
    a, seg, lengths, cum = _polyline_segments(ref)
    idx = int(np.searchsorted(cum, s, side="right") - 1)
    idx = min(max(idx, 0), len(a) - 1)
    if lengths[idx] <= 1e-9:
        return ref[idx].copy(), np.array([1.0, 0.0])
    t = (s - cum[idx]) / lengths[idx]
    point = a[idx] + t * seg[idx]
    tangent = seg[idx] / lengths[idx]
    return point, tangent


def _nearest_lanelet_ids(network, point, k: int = 1):
    scored = []
    for lanelet in network.lanelets:
        ref = _vertices(lanelet.center_vertices)
        if len(ref) < 2:
            continue
        _, dist, _ = _project_to_polyline(point, ref)
        scored.append((dist, int(lanelet.lanelet_id)))
    scored.sort(key=lambda item: item[0])
    return [lanelet_id for _, lanelet_id in scored[:k]]


def _lanelet_route(network, start_ids, goal_ids, max_depth=80, max_visited=5000):
    from collections import deque

    goal_set = {int(g) for g in goal_ids}
    if not goal_set or not start_ids:
        return []
    queue = deque()
    for sid in start_ids:
        sid = int(sid)
        if sid in goal_set:
            return [sid]
        queue.append([sid])
    visited = {int(s) for s in start_ids}
    while queue and len(visited) < max_visited:
        path = queue.popleft()
        if len(path) >= max_depth:
            continue
        lanelet = network.find_lanelet_by_id(path[-1])
        if lanelet is None:
            continue
        for nxt in getattr(lanelet, "successor", []) or []:
            nxt = int(nxt)
            if nxt in visited:
                continue
            visited.add(nxt)
            if nxt in goal_set:
                return path + [nxt]
            queue.append(path + [nxt])
    return []


def _goal_targets(problem, network):
    goal = getattr(problem, "goal", None) or getattr(problem, "_goal_region", None)
    if goal is None:
        return [], []
    ids = set()
    lop = getattr(goal, "lanelets_of_goal_position", None)
    if isinstance(lop, dict):
        for key in lop:
            try:
                ids.add(int(key))
            except (TypeError, ValueError):
                continue
    points = []
    for state in getattr(goal, "state_list", []) or []:
        pos = getattr(state, "position", None)
        if pos is None:
            continue
        try:
            if hasattr(pos, "center"):
                pt = _xy(pos.center)
            elif hasattr(pos, "rect_center"):
                pt = _xy(pos.rect_center)
            elif hasattr(pos, "vertices"):
                pt = np.mean(np.asarray(pos.vertices, dtype=float), axis=0)
            else:
                pt = _xy(pos)
        except Exception:
            continue
        points.append(pt)
        found = network.find_lanelet_by_position([pt])
        if found and found[0]:
            ids.update(int(x) for x in found[0])
    return points, sorted(ids)


def _concat_centerlines(network, route):
    parts = []
    for lanelet_id in route:
        lanelet = network.find_lanelet_by_id(int(lanelet_id))
        if lanelet is None:
            continue
        ref = _vertices(lanelet.center_vertices)
        if len(ref) == 0:
            continue
        if parts and np.linalg.norm(parts[-1][-1] - ref[0]) < 1e-6:
            ref = ref[1:]
        if len(ref):
            parts.append(ref)
    if not parts:
        return None
    return np.vstack(parts)


def _fallback_reference(network, start_ids, goal_ids, goal_points, ego_pos):
    candidate_ids = list(goal_ids) if goal_ids else list(start_ids)
    best = None
    best_dist = float("inf")
    for lanelet_id in candidate_ids:
        lanelet = network.find_lanelet_by_id(int(lanelet_id))
        if lanelet is None:
            continue
        ref = _vertices(lanelet.center_vertices)
        if len(ref) < 2:
            continue
        _, dist, _ = _project_to_polyline(ego_pos, ref)
        if dist < best_dist:
            best_dist = dist
            best = ref
    if best is None and goal_points:
        best = np.vstack([ego_pos, goal_points[0]])
    return best


def _prepare_reference(ref, ego_pos, goal_points):
    if ref is None or len(ref) < 2:
        return ref
    goal = goal_points[0] if goal_points else None
    if goal is not None:
        s_ego, _, _ = _project_to_polyline(ego_pos, ref)
        s_goal, _, _ = _project_to_polyline(goal, ref)
        if s_goal < s_ego:
            ref = ref[::-1]
    _, _, idx = _project_to_polyline(ego_pos, ref)
    if idx >= len(ref) - 1:
        out = np.vstack([ego_pos, ref[-1]])
    else:
        out = np.vstack([ego_pos, ref[idx + 1:]])
    if goal is not None and np.linalg.norm(out[-1] - goal) > 1.0:
        out = np.vstack([out, goal])
    return out


def _pure_pursuit(ref, ego_pos, theta, v0, horizon_steps, dt, wheelbase=2.85):
    total = _polyline_length(ref)
    v_target = min(max(float(v0) if v0 > 0.1 else 5.0, 5.0), 13.4)
    x, y = float(ego_pos[0]), float(ego_pos[1])
    heading = float(theta)
    s = 0.0
    plan = [np.array([x, y], dtype=float)]
    for _ in range(1, horizon_steps):
        v = v_target
        look = min(max(0.6 * v, 2.0), 6.0)
        target, _ = _point_at_arc(ref, s + look)
        dx, dy = target[0] - x, target[1] - y
        alpha = math.atan2(dy, dx) - heading
        alpha = (alpha + math.pi) % (2.0 * math.pi) - math.pi
        steer = math.atan2(2.0 * wheelbase * math.sin(alpha), look)
        steer = min(max(steer, -0.6), 0.6)
        heading += v * dt * math.tan(steer) / wheelbase
        x += v * dt * math.cos(heading)
        y += v * dt * math.sin(heading)
        s = min(s + v * dt, total)
        plan.append(np.array([x, y], dtype=float))
    return np.asarray(plan)


def _recorded_agent_traj(obstacle, scenario_dt, horizon_steps, dt):
    prediction = getattr(obstacle, "prediction", None)
    trajectory = getattr(prediction, "trajectory", None) if prediction else None
    states = getattr(trajectory, "state_list", None) if trajectory else None
    if not states:
        return None
    by_time = {}
    for state in states:
        try:
            by_time[int(getattr(state, "time_step", 0))] = state
        except (TypeError, ValueError):
            continue
    try:
        by_time.setdefault(0, obstacle.initial_state)
    except Exception:
        pass
    if not by_time:
        return None
    keys = sorted(by_time)
    points = []
    for t in range(horizon_steps):
        target = int(round(t * dt / max(scenario_dt, 1e-9)))
        before = [k for k in keys if k <= target]
        key = max(before) if before else keys[0]
        try:
            points.append(_xy(by_time[key].position))
        except Exception:
            return None
    return np.asarray(points)


def _official_route(scenario_path, python_exe, timeout_s=60.0) -> Dict:
    """Ask the compatible venv's official route planner for lanelet IDs."""
    unavailable = {
        "status": "unavailable",
        "route_lanelets": [],
        "n_routes": 0,
        "error": "",
    }
    if not scenario_path or not python_exe:
        unavailable["error"] = "no scenario path or provider python"
        return unavailable
    python = Path(python_exe)
    provider = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "commonroad_route_provider.py"
    )
    if not python.exists():
        unavailable["error"] = f"provider python not found: {python}"
        return unavailable
    if not provider.exists():
        unavailable["status"] = "error"
        unavailable["error"] = f"provider script not found: {provider}"
        return unavailable
    try:
        proc = subprocess.run(
            [str(python), str(provider), "--scenario", str(scenario_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except Exception as exc:
        unavailable["status"] = "error"
        unavailable["error"] = f"{type(exc).__name__}: {exc}"
        return unavailable
    for line in proc.stdout.splitlines():
        if line.startswith("ROUTE_JSON:"):
            try:
                return json.loads(line[len("ROUTE_JSON:"):])
            except json.JSONDecodeError as exc:
                unavailable["status"] = "error"
                unavailable["error"] = f"bad provider JSON: {exc}"
                return unavailable
    unavailable["status"] = "error"
    unavailable["error"] = (
        "no ROUTE_JSON marker; stderr=" + (proc.stderr or "")[-400:]
    )
    return unavailable


def _lane_half_width_at(network, point) -> float:
    ids = _nearest_lanelet_ids(network, point, 1)
    if not ids:
        return 1.75
    lanelet = network.find_lanelet_by_id(ids[0])
    if lanelet is None:
        return 1.75
    left = _vertices(lanelet.left_vertices)
    right = _vertices(lanelet.right_vertices)
    n = min(len(left), len(right))
    if n == 0:
        return 1.75
    width = float(np.mean(np.linalg.norm(left[:n] - right[:n], axis=1)))
    return max(width / 2.0, 0.5)


def _plan_ego(
    scenario,
    problem,
    horizon_steps,
    dt,
    planner,
    scenario_path=None,
    route_provider="inrepo",
    route_provider_python=None,
    agents=None,
):
    ego = problem.initial_state
    ego_pos = _xy(ego.position)
    theta = _scalar(ego.orientation)
    v0 = _scalar(ego.velocity)
    if planner == "cv":
        return (
            _cv_rollout(ego_pos, theta, v0, horizon_steps, dt),
            "cv",
            [],
            {"status": "skipped"},
        )
    network = scenario.lanelet_network
    found = network.find_lanelet_by_position([ego_pos])
    start_ids = [int(x) for x in found[0]] if found and found[0] else []
    if not start_ids:
        start_ids = _nearest_lanelet_ids(network, ego_pos, 1)
    goal_points, goal_ids = _goal_targets(problem, network)
    if not goal_ids and goal_points:
        goal_ids = _nearest_lanelet_ids(network, goal_points[0], 1)

    official = {"status": "skipped"}
    official_used = False
    route = []
    ref = None
    name = "cv_fallback"
    if route_provider == "official":
        official = _official_route(scenario_path, route_provider_python)
        if official.get("status") == "ok" and official.get("route_lanelets"):
            route = [int(x) for x in official["route_lanelets"]]
            ref = _concat_centerlines(network, route)
            name = "official_route_pure_pursuit"
            official_used = True
            if ref is None or len(ref) < 2:
                route = []
                official_used = False

    if not route:
        route = _lanelet_route(network, start_ids, goal_ids)
        if route:
            ref = _concat_centerlines(network, route)
            name = (
                "inrepo_fallback_route"
                if route_provider == "official"
                else "lanelet_route_pure_pursuit"
            )
        else:
            ref = _fallback_reference(
                network, start_ids, goal_ids, goal_points, ego_pos
            )
            name = (
                "inrepo_fallback_connector"
                if route_provider == "official"
                else "lanelet_goal_connector"
            )

    if planner == "frenet" and ref is not None and len(ref) >= 2:
        from frenet_planner import plan_frenet

        # The sampled candidates follow arc length along the reference.
        # A fallback reference that does not pass through the ego (e.g.
        # the goal-lane centerline) makes every moving candidate far
        # more expensive than standing still, which used to return an
        # all-stationary "start-state" plan. Anchor fallback references
        # at the ego pose first; official routes already pass through
        # the ego and keep their original direction.
        if official_used:
            frenet_ref = ref
        else:
            frenet_ref = _prepare_reference(ref, ego_pos, goal_points)
            if frenet_ref is None or len(frenet_ref) < 2:
                frenet_ref = ref
        half = _lane_half_width_at(network, ego_pos)
        frenet = plan_frenet(
            frenet_ref,
            ego_pos,
            theta,
            v0,
            agents or [],
            half,
            13.4,
            horizon_steps,
            dt,
        )
        if np.all(np.isfinite(frenet["points"])):
            if official_used:
                fname = "official_frenet"
            elif route_provider == "official":
                fname = "inrepo_fallback_frenet"
            else:
                fname = "inrepo_frenet"
            return frenet["points"], fname, (route or start_ids), official

    if ref is not None and len(ref) >= 2:
        ref = _prepare_reference(ref, ego_pos, goal_points)
        if ref is not None and len(ref) >= 2:
            plan = _pure_pursuit(ref, ego_pos, theta, v0, horizon_steps, dt)
            if np.all(np.isfinite(plan)):
                return plan, name, (route or start_ids), official
    return (
        _cv_rollout(ego_pos, theta, v0, horizon_steps, dt),
        "cv_fallback",
        [],
        official,
    )


def load_commonroad(
    path: str,
    horizon_steps: int = 4,
    dt: float = 1.0,
    max_agents: int = 20,
    max_range_m: float = 150.0,
    planner: str = "route",
    route_provider: str = "inrepo",
    route_provider_python: Optional[str] = None,
) -> List[Dict]:
    """Load one CommonRoad XML/PB file into the internal scenario schema.

    ``planner='route'`` uses a lanelet route plus a kinematic pure-pursuit
    tracker. ``route_provider='official'`` asks a compatible venv's
    ``commonroad-route-planner`` for the route lanelet IDs and falls back
    to the in-repo lanelet graph when it has no route or is unavailable.
    """
    from commonroad.common.file_reader import CommonRoadFileReader

    scenario, problem_set = CommonRoadFileReader(str(path)).open()
    problems = list(problem_set.planning_problem_dict.values())
    if not problems:
        raise ValueError(f"no planning problem in CommonRoad file: {path}")
    problem = problems[0]
    ego = problem.initial_state
    ego_pos = _xy(ego.position)
    theta = _scalar(ego.orientation)
    agent_global = []
    for obstacle in scenario.dynamic_obstacles:
        traj_global = _recorded_agent_traj(
            obstacle, scenario.dt, horizon_steps, dt
        )
        if traj_global is None:
            state = obstacle.initial_state
            pos = _xy(state.position)
            heading = _scalar(state.orientation)
            vel = _scalar(state.velocity)
            traj_global = _cv_rollout(pos, heading, vel, horizon_steps, dt)
        agent_global.append(traj_global)
        if len(agent_global) >= max_agents:
            break

    pred_global, planner_name, route_ids, official_info = _plan_ego(
        scenario,
        problem,
        horizon_steps,
        dt,
        planner,
        scenario_path=path,
        route_provider=route_provider,
        route_provider_python=route_provider_python,
        agents=agent_global,
    )
    pred = _to_ego(pred_global, ego_pos, theta)

    agents = []
    for traj_global in agent_global:
        traj = _to_ego(traj_global, ego_pos, theta)
        if float(np.min(np.linalg.norm(traj, axis=1))) <= max_range_m:
            agents.append(traj)

    lanes: Dict[str, List[Dict]] = {}
    widths: Dict[str, float] = {}
    directions: Dict[str, List[float]] = {}
    for lanelet in scenario.lanelet_network.lanelets:
        center = _vertices(lanelet.center_vertices)
        left = _vertices(lanelet.left_vertices)
        right = _vertices(lanelet.right_vertices)
        if len(center) < 2:
            continue
        center_e = _to_ego(center, ego_pos, theta)
        left_e = _to_ego(left, ego_pos, theta)
        right_e = _to_ego(right, ego_pos, theta)
        lane_id = f"cr_{lanelet.lanelet_id}"
        segments = []
        for i in range(len(center_e) - 1):
            segments.append(
                {
                    "x1": float(center_e[i, 0]),
                    "y1": float(center_e[i, 1]),
                    "x2": float(center_e[i + 1, 0]),
                    "y2": float(center_e[i + 1, 1]),
                }
            )
        n = min(len(left_e), len(right_e))
        if n:
            width = float(np.mean(np.linalg.norm(left_e[:n] - right_e[:n], axis=1)))
        else:
            width = 3.5
        delta = center_e[-1] - center_e[0]
        norm = float(np.linalg.norm(delta))
        direction = (
            [float(delta[0] / norm), float(delta[1] / norm)]
            if norm > 1e-9
            else [1.0, 0.0]
        )
        lanes[lane_id] = segments
        widths[lane_id] = max(width, 2.0)
        directions[lane_id] = direction

    map_data = {
        "lanes": lanes,
        "lane_width": widths,
        "lane_direction": directions,
        "intersections": {},
        "sidewalks": [],
    }
    return [
        {
            "id": f"cr_{Path(path).stem}",
            "pred": pred,
            "gt": pred.copy(),
            "agents": agents,
            "map_data": map_data,
            "source": "commonroad",
            "path": str(path),
            "planner": planner_name,
            "route_lanelets": [int(x) for x in route_ids],
            "route_provider": {
                "requested": route_provider,
                "used": planner_name,
                "python": route_provider_python,
            },
            "official_route": official_info,
            "notes": (
                f"ego planner: {planner_name}; recorded obstacle predictions "
                "where available; gt equals pred, so L2 is not meaningful"
            ),
        }
    ]


def load_commonroad_dir(
    directory: str,
    horizon_steps: int = 4,
    max_scenarios: Optional[int] = None,
    skip_errors: bool = True,
    planner: str = "route",
    route_provider: str = "inrepo",
    route_provider_python: Optional[str] = None,
) -> List[Dict]:
    """Load ``*.xml``/``*.pb`` files recursively from a benchmark directory."""
    scenarios = []
    for path in sorted(Path(directory).rglob("*")):
        if path.suffix.lower() not in (".xml", ".pb"):
            continue
        try:
            scenarios.extend(
                load_commonroad(
                    str(path),
                    horizon_steps=horizon_steps,
                    planner=planner,
                    route_provider=route_provider,
                    route_provider_python=route_provider_python,
                )
            )
        except Exception as exc:
            if not skip_errors:
                raise
            print(f"[commonroad] skip {path.name}: {exc}", file=sys.stderr)
        if max_scenarios and len(scenarios) >= max_scenarios:
            break
    return scenarios

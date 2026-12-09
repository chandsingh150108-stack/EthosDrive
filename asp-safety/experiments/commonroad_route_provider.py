"""Official CommonRoad route provider (runs in the compatible venv).

This script is executed by ``src/commonroad_adapter.py`` with the Python
interpreter of a CommonRoad-compatible environment, for example:

    C:\\envs\\cr-route\\Scripts\\python.exe \
        experiments/commonroad_route_provider.py --scenario PATH

It prints one line ``ROUTE_JSON:{...}``:

    {"status": "ok", "route_lanelets": [..], "n_routes": 1}
    {"status": "no_route", "route_lanelets": [], "n_routes": 0}
    {"status": "error", "error": "..."}

The 2022.3 route planner needs numpy 1.26.4 and shapely 1.8.5.post1; see
requirements-s38.txt and the S38 notes.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings


def _plan(scenario_path: str) -> dict:
    from commonroad.common.file_reader import CommonRoadFileReader
    from commonroad_route_planner.route_planner import RoutePlanner

    scenario, problems = CommonRoadFileReader(scenario_path).open()
    problem_set = (
        getattr(problems, "planning_problem_dict", None)
        or getattr(problems, "planning_problems", None)
    )
    if isinstance(problem_set, dict):
        problem_list = list(problem_set.values())
    else:
        problem_list = list(problem_set or [])
    if not problem_list:
        return {"status": "no_route", "route_lanelets": [], "n_routes": 0}
    problem = problem_list[0]
    planner = RoutePlanner(
        lanelet_network=scenario.lanelet_network,
        planning_problem=problem,
    )
    holder = planner.plan_routes()
    if hasattr(holder, "retrieve_all_routes"):
        routes, n_routes = holder.retrieve_all_routes()
    else:
        routes = list(getattr(holder, "list_route_candidates", []))
        n_routes = len(routes)
    if not routes:
        return {"status": "no_route", "route_lanelets": [], "n_routes": 0}
    route = routes[0]
    ids = getattr(route, "list_ids_lanelets", None)
    if ids is None:
        ids = getattr(route, "lanelet_ids", None)
    return {
        "status": "ok",
        "route_lanelets": [int(x) for x in (ids or [])],
        "n_routes": int(n_routes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    try:
        result = _plan(args.scenario)
    except Exception as exc:
        result = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "route_lanelets": [],
            "n_routes": 0,
        }
    print("ROUTE_JSON:" + json.dumps(result, sort_keys=True))
    return 0 if result["status"] in ("ok", "no_route") else 1


if __name__ == "__main__":
    sys.exit(main())

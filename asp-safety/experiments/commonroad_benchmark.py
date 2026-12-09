"""CommonRoad benchmark-directory harness (S38).

Runs the ASP/STL/SMT comparison over a directory of native CommonRoad
scenario files (``*.xml`` or ``*.pb``). Use it with a downloaded
CommonRoad benchmark folder, or generate a small native fixture with
``--make-fixture`` / ``--selftest``.

Examples (from asp-safety/, in the asp-safety env):

    # fetch a diverse official subset (TUM-AVS mirror, per-file download)
    python experiments/fetch_commonroad_subset.py --out C:\\data\\commonroad_s38

    # generate a 6-scenario native fixture and run it
    python experiments/commonroad_benchmark.py --make-fixture \
        experiments/commonroad_fixture_s38 --count 6

    # a downloaded CommonRoad benchmark directory
    python experiments/commonroad_benchmark.py --scenarios path/to/cr_scenarios

    # planner choice: lanelet-route pure-pursuit (default) or CV fallback
    python experiments/commonroad_benchmark.py --scenarios DIR --planner route

The ego plan is an in-repo lanelet-route pure-pursuit plan (not the official
commonroad-route-planner package, whose drivability-checker dependency does
not build on this Windows box). Recorded obstacle predictions are used when
present; ``gt`` equals the plan, so L2 is not meaningful for this source.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from commonroad_adapter import (  # noqa: E402
    build_selftest_scenario,
    commonroad_available,
    load_commonroad,
)
from midsize_openloop import _md as openloop_md  # noqa: E402
from midsize_openloop import run as run_openloop  # noqa: E402

OUT_JSON = ROOT / "experiments" / "commonroad_benchmark_s38.json"
OUT_MD = ROOT / "experiments" / "commonroad_benchmark_s38.md"
FRAME = ROOT / "experiments" / "warm_contexts_s34_frame_s37.json"


def _variants(count: int):
    combos = itertools.product((8.0, 10.0, 12.0), (7.0, 9.0, 12.0, 15.0), (0.0, 3.0, 5.0))
    for i, (ego, ox, ov) in enumerate(itertools.islice(itertools.cycle(combos), count)):
        yield i, ego, ox, ov


def make_fixture(directory: str, count: int = 6):
    """Write ``count`` native CommonRoad XML files into ``directory``."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, ego, ox, ov in _variants(count):
        path = target / f"fixture_{i:02d}.xml"
        build_selftest_scenario(
            str(path),
            ego_velocity=ego,
            obstacle_x=ox,
            obstacle_velocity=ov,
        )
        paths.append(path)
    return paths


def _benchmark_md(ledger) -> str:
    body = openloop_md(ledger).splitlines()
    bench = ledger.get("benchmark") or {}
    header = [
        "# S38 - CommonRoad benchmark directory",
        "",
        f"Directory: `{bench.get('directory')}`",
        f"Scenarios: {bench.get('n_scenarios')}",
        "All methods scored by the same ASP checker.",
        "",
    ]
    if body and body[0].startswith("#"):
        body = body[1:]
    return "\n".join(header + body).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default=None)
    parser.add_argument("--make-fixture", default=None)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument(
        "--planner", default="frenet", choices=["route", "frenet", "cv"]
    )
    parser.add_argument(
        "--route-provider",
        default="auto",
        choices=["auto", "inrepo", "official"],
    )
    parser.add_argument(
        "--route-provider-python",
        default=os.environ.get(
            "COMMONROAD_ROUTE_PYTHON",
            r"C:\envs\cr-route\Scripts\python.exe",
        ),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--horizon-steps", type=int, default=4)
    parser.add_argument(
        "--methods", default="none,asp_heuristic,asp_qp,stl,smt,micp"
    )
    parser.add_argument("--interstep", action="store_true", default=True)
    parser.add_argument("--no-interstep", dest="interstep", action="store_false")
    parser.add_argument("--smt-timeout", type=int, default=2000)
    parser.add_argument("--micp-timeout", type=float, default=3.0)
    parser.add_argument("--out", default=str(OUT_JSON))
    parser.add_argument("--md", default=str(OUT_MD))
    args = parser.parse_args()

    if not commonroad_available():
        print(
            "commonroad-io is not installed in this interpreter; run with the "
            "asp-safety env or pip install -r requirements-s38.txt",
            file=sys.stderr,
        )
        return 2

    provider_python = args.route_provider_python
    if args.route_provider == "auto":
        args.route_provider = (
            "official" if Path(provider_python).exists() else "inrepo"
        )
    if args.route_provider == "official" and not Path(provider_python).exists():
        print(
            f"official route provider python not found: {provider_python}\n"
            "create the compatible venv (see requirements-s38.txt notes), or "
            "use --route-provider inrepo",
            file=sys.stderr,
        )
        return 2
    print(f"route provider: {args.route_provider} ({provider_python})")

    if args.make_fixture and args.scenarios:
        print("use either --make-fixture or --scenarios, not both", file=sys.stderr)
        return 2
    if args.selftest:
        directory = Path(tempfile.mkdtemp(prefix="cr_s38_"))
    elif args.make_fixture:
        directory = Path(args.make_fixture)
    elif args.scenarios:
        directory = Path(args.scenarios)
    else:
        print(
            "provide --scenarios DIR, --make-fixture DIR, or --selftest",
            file=sys.stderr,
        )
        return 2

    if args.selftest or args.make_fixture:
        Path(directory).mkdir(parents=True, exist_ok=True)
        make_fixture(str(directory), count=args.count)
        print(f"fixture: {directory} ({args.count} scenarios)")

    scenarios = []
    skipped = []
    files = sorted(
        p
        for p in Path(directory).rglob("*")
        if p.suffix.lower() in (".xml", ".pb")
    )
    for path in files:
        try:
            scenarios.extend(
                load_commonroad(
                    str(path),
                    horizon_steps=args.horizon_steps,
                    planner=args.planner,
                    route_provider=args.route_provider,
                    route_provider_python=provider_python,
                )
            )
        except Exception as exc:
            skipped.append({"file": str(path), "error": str(exc)})
            print(f"[commonroad] skip {path.name}: {exc}", file=sys.stderr)
        if args.limit and len(scenarios) >= args.limit:
            break
    if not scenarios:
        print(
            f"no usable CommonRoad scenarios in {directory}; generate a "
            f"fixture with --make-fixture or point at a benchmark folder",
            file=sys.stderr,
        )
        return 2
    print(
        f"loaded {len(scenarios)} CommonRoad scenario(s) from {directory} "
        f"(skipped {len(skipped)})"
    )

    ns = SimpleNamespace(
        source="commonroad",
        frame=str(FRAME),
        external=str(directory),
        copies=1,
        seed=0,
        max_scenes=None,
        methods=args.methods,
        interstep=args.interstep,
        stl_iters=12,
        stl_step=1.5,
        smt_timeout=args.smt_timeout,
        micp_timeout=args.micp_timeout,
    )
    ledger = run_openloop(ns, scenarios=scenarios)
    ledger["protocol"]["note"] = (
        "CommonRoad directory: official route-planner lanelet IDs where "
        "available, in-repo lanelet-route fallback otherwise; Frenet ego "
        "planner; recorded obstacle predictions where available; gt equals "
        "pred, so L2 is not meaningful."
    )
    from collections import Counter

    planner_counts = dict(Counter(s.get("planner", "?") for s in scenarios))
    official_counts = dict(
        Counter(
            s.get("official_route", {}).get("status", "?")
            for s in scenarios
        )
    )
    ledger["benchmark"] = {
        "kind": "commonroad_directory",
        "directory": str(directory),
        "n_scenarios": len(scenarios),
        "n_skipped": len(skipped),
        "skipped": skipped,
        "planner_requested": args.planner,
        "planner_counts": planner_counts,
        "route_provider_requested": args.route_provider,
        "route_provider_python": provider_python,
        "official_route_status": official_counts,
        "official_route": {
            s["id"]: s.get("official_route", {}) for s in scenarios
        },
        "scenario_ids": [s["id"] for s in scenarios],
        "scenario_paths": [s.get("path") for s in scenarios],
        "route_lanelets": {
            s["id"]: s.get("route_lanelets", []) for s in scenarios
        },
        "horizon_steps": int(args.horizon_steps),
        "note": (
            "official CommonRoad route lanelet IDs where available; in-repo "
            "lanelet-route fallback otherwise; Frenet ego planner; recorded "
            "obstacle predictions where available; gt equals pred, so L2 is "
            "not meaningful"
        ),
    }
    Path(args.out).write_text(
        json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
    )
    Path(args.md).write_text(_benchmark_md(ledger), encoding="utf-8")
    print(json.dumps(ledger["summaries"], indent=2))
    print(f"wrote {args.out} and {args.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

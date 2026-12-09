"""Dump CommonRoad scenarios for the dashboard cache.

This runs inside a CommonRoad-compatible environment (the demo cache builder
calls it with ``--python`` pointing at that interpreter), because the main demo
venv does not install the ``commonroad`` package.

    python _dump_commonroad.py --out cache/_commonroad_raw.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from commonroad_adapter import load_commonroad  # noqa: E402


def _clean(value):
    import numpy as np

    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=r"C:\data\commonroad_s38")
    parser.add_argument("--out", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--horizon-steps", type=int, default=4)
    args = parser.parse_args()

    directory = Path(args.dir)
    paths = sorted(directory.glob("*.xml"))
    if not paths:
        raise SystemExit(f"no CommonRoad XML files in {directory}")
    scenarios = []
    for path in paths:
        try:
            loaded = load_commonroad(
                str(path),
                horizon_steps=args.horizon_steps,
                planner="frenet",
                route_provider="official",
                route_provider_python=args.python,
            )
        except Exception as exc:  # surface the file, then keep going
            print(f"[skip] {path.name}: {exc}", file=sys.stderr)
            continue
        for scenario in loaded:
            scenario["path"] = str(path)
        scenarios.extend(loaded)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"scenarios": _clean(scenarios)}, indent=1),
        encoding="utf-8",
    )
    print(f"[ok] dumped {len(scenarios)} CommonRoad scenario(s) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

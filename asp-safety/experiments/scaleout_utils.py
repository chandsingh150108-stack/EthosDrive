"""Scale-out helpers for the S34 Phase 2 harnesses.

Scene selection (start/max/shard), JSONL resume checkpoints, and
leave-one-scene-out sensitivity. Stdlib only; no GPU or dataset access.
"""

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def parse_shard(text: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse `i/n` into (index, count); None when unset."""
    if not text:
        return None
    parts = text.split("/")
    if len(parts) != 2:
        raise ValueError("--shard must be i/n (e.g. 0/3)")
    index, count = int(parts[0]), int(parts[1])
    if count < 1 or index < 0 or index >= count:
        raise ValueError("shard requires 0 <= i < n and n >= 1")
    return index, count


def select_scenes(
    total: int,
    scenes: Optional[Iterable[int]] = None,
    start_scene: int = 0,
    max_scenes: Optional[int] = None,
    shard: Optional[Tuple[int, int]] = None,
) -> List[int]:
    """Resolve the evaluated scene list (explicit > range > shard)."""
    if scenes is not None:
        selected = [int(s) for s in scenes]
    else:
        stop = total if max_scenes is None else min(
            total, int(start_scene) + int(max_scenes)
        )
        selected = list(range(int(start_scene), stop))
    if shard is not None:
        index, count = shard
        selected = [s for s in selected if s % count == index]
    return selected


def load_resume(path: Optional[str]) -> Dict[int, Dict]:
    """Load a per-scene JSONL checkpoint keyed by scene id."""
    if not path:
        return {}
    checkpoint = Path(path)
    if not checkpoint.exists():
        return {}
    rows: Dict[int, Dict] = {}
    for line in checkpoint.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[int(row["scene"])] = row
    return rows


def append_resume(path: Optional[str], row: Dict) -> None:
    """Append one scene row to the JSONL checkpoint."""
    if not path:
        return
    checkpoint = Path(path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def leave_one_out(values: Iterable[float]) -> Dict:
    """Leave-one-scene-out mean sensitivity for a mini suite."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "full_mean": 0.0}
    full = sum(vals) / n
    if n == 1:
        return {
            "n": 1,
            "full_mean": full,
            "min_mean": full,
            "max_mean": full,
            "spread": 0.0,
            "most_influential_scene": None,
        }
    means = []
    for i in range(n):
        rest = vals[:i] + vals[i + 1:]
        means.append(sum(rest) / len(rest))
    low = min(means)
    high = max(means)
    deltas = [abs(m - full) for m in means]
    return {
        "n": n,
        "full_mean": full,
        "min_mean": low,
        "max_mean": high,
        "spread": high - low,
        "most_influential_scene": int(deltas.index(max(deltas))),
    }

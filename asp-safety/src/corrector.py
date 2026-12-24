"""Trajectory Correction Engine.

This module provides the TrajectoryCorrector class that fixes
invalid trajectories to satisfy ASP traffic rules.
"""

import copy
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Import TrajectoryChecker
try:
    from checker import TrajectoryChecker, SOLVER_TIMEOUT_RULE
    from lane_index import LaneIndex
except ImportError:
    from src.checker import TrajectoryChecker, SOLVER_TIMEOUT_RULE
    from src.lane_index import LaneIndex


class SolverTimeoutError(RuntimeError):
    """Raised when a Clingo solve exceeds the checker timeout.

    Subclasses RuntimeError so existing callers/tests that document or
    catch RuntimeError on uncorrectable trajectories keep working; the
    distinct type lets timeout tests assert the fail-safe path.
    """


# Central rule -> strategy mapping (IF-1). This module must be the
# ONLY place that maps finding names to strategies.
try:
    from correction_strategies import (
        strategy_for,
        DEFAULT_PARAMS,
        STOP_RULES,
    )
except ImportError:
    from src.correction_strategies import (
        strategy_for,
        DEFAULT_PARAMS,
        STOP_RULES,
    )

# Continuous optimizer over ASP-emitted bounds (P3/P4). Pure-NumPy
# projected gradient; kept separate from the heuristic fixpoint above.
try:
    from constraint_optimizer import ConstraintOptimizer
except ImportError:
    from src.constraint_optimizer import ConstraintOptimizer

# S34 Phase 1 early-gate constants.
_GATE_GROUPS = frozenset({"collision", "lane", "follow"})
_OPEN_CM = 900000.0  # one-sided half-spaces use +/-1000000 cm
_GATE_TOL_CM = 1.0
_GATE_NARROW_CM = 100.0  # 1 m interval => 0.5 m lateral half-width


def _hold_from(trajectory: np.ndarray, t: int):
    """Stop-and-hold from timestep t (shared by both correctors)."""
    if t <= 0:
        return trajectory, "hold_from_start_noop"
    stop_x, stop_y = trajectory[t - 1, 0], trajectory[t - 1, 1]
    for t2 in range(t, len(trajectory)):
        trajectory[t2, 0] = stop_x
        trajectory[t2, 1] = stop_y
    return trajectory, "hold_position"


def _finding_group(rule: str) -> str:
    """Map a finding name to its correction group (empty when unknown)."""
    try:
        group, _ = strategy_for(rule)
    except (KeyError, TypeError):
        return ""
    return group or ""


def _lateral_clearance_hold_time(violations: List[Dict]) -> Optional[int]:
    """Earliest actionable lateral_clearance time (>=1), or None.

    Opt-in safety policy: a lateral-clearance finding the plan can
    repair must be answered with a longitudinal hold from the earliest
    relevant timestep rather than a lateral shift that preserves high
    speed. T=0 and non-actionable observations are excluded.
    """
    times = []
    for v in violations or []:
        if str(v.get("rule", "")) != "lateral_clearance":
            continue
        if not _is_actionable_finding(v):
            continue
        try:
            t = int(v.get("time", -1))
        except (TypeError, ValueError):
            continue
        if t >= 1:
            times.append(t)
    return min(times) if times else None


def _is_forward_difference(violation: Dict) -> bool:
    """True when changing T=1 can legally clear a T=0 finding."""
    if violation.get("source") in {"interstep", "swept"}:
        return True
    return str(violation.get("rule")) in {
        "wrong_way",
        "discontinuous_path",
        "interstep_collision",
    }


def _is_actionable_finding(violation: Dict) -> bool:
    """True when the ego plan itself can change this finding.

    T=0 positional findings and externally caused hazards are
    observations about the current state / other vehicles, not plan
    defects: the anchor is pinned and hazards are not ego geometry.
    They are still reported and still count in the checker's safe
    verdict; they must not drive the repair loop or force the
    emergency-hold fallback.
    """
    if violation.get("type", "violation") == "warning":
        return False
    if violation.get("rule") == "late_signal":
        return False
    if violation.get("type") == "hazard":
        return False
    if int(violation.get("time", -1)) == 0 and not _is_forward_difference(
        violation
    ):
        return False
    return True


def _project_tail_to_lane(checker, trajectory: np.ndarray, kwargs: Dict):
    """Project T>=1 onto the nearest lane center (off-road start probe).

    Returns the candidate array, or None when the checker has no lane
    index/reference for the ego start. T=0 is never moved.
    """
    indexer = getattr(checker, "lane_index_for", None)
    if not callable(indexer):
        return None
    try:
        index = indexer(kwargs.get("map_data"))
    except Exception:
        return None
    if index is None:
        return None
    try:
        reference = index.reference_polyline(trajectory[0])
    except (AttributeError, TypeError, ValueError):
        return None
    if reference is None:
        return None
    polyline = reference[1]
    candidate = np.array(trajectory, dtype=float, copy=True)
    try:
        s, d, _ = LaneIndex.cartesian_to_frenet(candidate[1:], polyline)
        candidate[1:] = LaneIndex.frenet_to_cartesian(
            s, np.zeros_like(d), polyline
        )
    except (AttributeError, TypeError, ValueError):
        return None
    return candidate


def _merge_interval(store: Dict[int, Tuple[float, float]], t: int, lo, hi) -> None:
    """Intersect (lo, hi) into the per-timestep interval store."""
    lo, hi = float(lo), float(hi)
    cur = store.get(t)
    if cur is None:
        store[t] = (lo, hi)
    else:
        store[t] = (max(cur[0], lo), min(cur[1], hi))


def early_gate_decision(
    checker,
    trajectory: np.ndarray,
    violations: List[Dict],
    constraints: Optional[Dict[str, list]],
    params: Dict,
    map_data: Optional[Dict] = None,
) -> Dict:
    """Prove local infeasibility for the S34 early uncorrectable gate.

    Two orthogonal proof patterns are evaluated; the gate fires on
    either (disjunction, not a conjunction):

    Pattern A - boxed-in: at some t in {1,2,3}
      1. a lower-open one-sided X bound holds ego back behind its
         planned position (`hi < ego_x(t) - tol`) or forces reverse
         (`hi < ego_x(0) - tol`),
      2. the merged lateral (Y) interval at t is empty or narrower
         than 1 m (0.5 m half-width),
      3. residual hard findings at t belong to collision/lane/follow,
         including a `lane_keeping` finding at t (calibrated guard:
         the held-out GT trajectories can emit empty Y intersections
         from spurious context bounds; requiring lane_keeping at t
         keeps those out while retaining the frozen-6 boxed-in fix).

    Pattern B - off-road start: `lane_keeping` fires at T=0 and T=1
    and `d_min / width_nearest > off_road_ratio` at T=0 (the
    calibrated 1.0x knee) or for the minimum over both sampled
    timesteps, measured against all mapped lanes in LaneIndex.

    A solver timeout never triggers the gate.
    """
    info: Dict = {"enabled": bool(params.get("early_gate_enabled", True))}
    if not info["enabled"]:
        info.update({"triggered": False, "reason": "disabled", "pattern": None})
        return info
    if any(v.get("rule") == SOLVER_TIMEOUT_RULE for v in violations):
        info.update(
            {"triggered": False, "reason": "solver_timeout", "pattern": None}
        )
        return info
    hard = [
        v
        for v in violations
        if v.get("type", "violation") != "warning"
        and v.get("rule") != "late_signal"
    ]
    if not hard:
        info.update(
            {"triggered": False, "reason": "no_hard_findings", "pattern": None}
        )
        return info
    try:
        traj = np.asarray(trajectory, dtype=float)
    except (TypeError, ValueError):
        info.update(
            {"triggered": False, "reason": "bad_trajectory", "pattern": None}
        )
        return info
    if traj.ndim != 2 or traj.shape[1] != 2 or len(traj) < 2:
        info.update(
            {"triggered": False, "reason": "bad_trajectory", "pattern": None}
        )
        return info

    tol = float(params.get("boxed_in_tol_cm", _GATE_TOL_CM))
    ratio_threshold = float(params.get("off_road_ratio", 1.0))
    t_max = min(3, len(traj) - 1)
    constraints = constraints or {}

    x_open_hi: Dict[int, float] = {}
    y_intervals: Dict[int, Tuple[float, float]] = {}
    for entry in constraints.get("x_bounds", []) or []:
        try:
            t, lo, hi = int(entry[0]), float(entry[1]), float(entry[2])
        except (IndexError, TypeError, ValueError):
            continue
        if 1 <= t <= t_max and lo <= -_OPEN_CM and hi < _OPEN_CM:
            x_open_hi[t] = min(x_open_hi.get(t, float("inf")), hi)
    for entry in constraints.get("y_bounds", []) or []:
        try:
            t, lo, hi = int(entry[0]), float(entry[1]), float(entry[2])
        except (IndexError, TypeError, ValueError):
            continue
        if 1 <= t <= t_max:
            _merge_interval(y_intervals, t, lo, hi)
    for entry in constraints.get("y_bounds_range", []) or []:
        try:
            t0, t1, lo, hi = (
                int(entry[0]),
                int(entry[1]),
                float(entry[2]),
                float(entry[3]),
            )
        except (IndexError, TypeError, ValueError):
            continue
        for t in range(max(1, t0), min(t_max, t1) + 1):
            _merge_interval(y_intervals, t, lo, hi)

    lane_keeping_times = {
        int(v.get("time", -1)) for v in hard if v["rule"] == "lane_keeping"
    }
    sustained = 0 in lane_keeping_times and 1 in lane_keeping_times
    index = None
    getter = getattr(checker, "lane_index_for", None)
    if callable(getter):
        index = getter(map_data)
    elif map_data:
        index = LaneIndex(map_data)
    off_road = None
    if index is not None and index.n_segments:
        d0, w0 = index.nearest_centerline_distance(traj[0])
        d1, w1 = index.nearest_centerline_distance(traj[1])
        if np.isfinite(d0) and w0 is not None and w0 > 0:
            off_road = {
                "d0_m": float(d0),
                "width0_m": float(w0),
                "ratio0": float(d0 / w0),
                "d1_m": float(d1),
                "width1_m": None if w1 is None else float(w1),
                "ratio1": (
                    None
                    if w1 is None or w1 <= 0 or not np.isfinite(d1)
                    else float(d1 / w1)
                ),
            }
    egox0_cm = float(traj[0, 0]) * 100.0
    ego_x_cm = {t: float(traj[t, 0]) * 100.0 for t in range(len(traj))}
    info.update(
        {
            "lane_keeping_t0_t1": bool(sustained),
            "off_road": off_road,
            "off_road_ratio_threshold": ratio_threshold,
            "reverse_required": bool(x_open_hi),
            "reverse_hi_cm": {
                str(t): float(hi) for t, hi in sorted(x_open_hi.items())
            },
            "ego_x0_cm": egox0_cm,
            "pattern": None,
        }
    )

    # Pattern B: off-road start (independent of constraint bounds).
    if sustained and off_road is not None:
        ratios = [
            r for r in (off_road["ratio0"], off_road["ratio1"])
            if r is not None
        ]
        min_ratio = min(ratios) if ratios else None
        info["off_road_min_ratio"] = min_ratio
        if off_road["ratio0"] > ratio_threshold or (
            min_ratio is not None and min_ratio > ratio_threshold
        ):
            info.update(
                {
                    "triggered": True,
                    "pattern": "off_road_start",
                    "reason": "off_road_start",
                    "t": 0,
                }
            )
            return info

    # Pattern A: boxed-in (behind-plan hold-back + closed lateral).
    hard_by_t: Dict[int, List[Dict]] = {}
    for v in hard:
        hard_by_t.setdefault(int(v.get("time", -1)), []).append(v)
    for t in sorted(x_open_hi):
        hi = x_open_hi[t]
        behind = (
            hi < ego_x_cm.get(t, 0.0) - tol
            or hi < egox0_cm - tol
        )
        if not behind:
            continue
        interval = y_intervals.get(t)
        if interval is None:
            continue
        lo_y, hi_y = interval
        empty = lo_y > hi_y + tol
        narrow = (hi_y - lo_y) < _GATE_NARROW_CM - tol
        if not (empty or narrow):
            continue
        residual = sorted(
            {
                v["rule"]
                for v in hard_by_t.get(t, [])
                if _finding_group(v["rule"]) in _GATE_GROUPS
            }
        )
        lane_keeping_at_t = any(
            v["rule"] == "lane_keeping" and int(v.get("time", -1)) == t
            for v in hard
        )
        if not residual or not lane_keeping_at_t:
            continue
        info.update(
            {
                "triggered": True,
                "pattern": "boxed_in",
                "reason": "boxed_in",
                "t": int(t),
                "bound_hi_cm": float(x_open_hi[t]),
                "ego_x_cm": float(ego_x_cm.get(t, 0.0)),
                "y_interval_cm": [float(lo_y), float(hi_y)],
                "y_empty": bool(empty),
                "y_narrow": bool(narrow),
                "residual_rules": residual,
            }
        )
        return info

    reason = "conditions_not_met"
    if not x_open_hi and not sustained:
        reason = "no_proof_inputs"
    elif sustained and off_road is None:
        reason = "no_map"
    elif sustained and off_road is not None:
        if (
            off_road["ratio0"] <= ratio_threshold
            and info.get("off_road_min_ratio") is not None
            and info["off_road_min_ratio"] <= ratio_threshold
        ):
            reason = "off_road_ratio_low"
    info.update({"triggered": False, "reason": reason, "pattern": None})
    return info


def _gate_terminal(
    trajectory: np.ndarray, hard: List[Dict], on_failure: str
) -> Tuple[np.ndarray, List[Dict]]:
    """Apply the on_failure contract when the early gate fires."""
    t0 = max(min(int(v.get("time", 1)) for v in hard), 1)
    t0 = min(t0, len(trajectory) - 1)
    if on_failure == "brake":
        corrected, _ = _hold_from(trajectory.copy(), t0)
        entry = {
            "rule": hard[0]["rule"],
            "timestep": t0,
            "correction_type": "emergency_hold_uncorrectable",
            "original_value": trajectory[t0].tolist(),
            "corrected_value": corrected[t0].tolist(),
        }
        return corrected, [entry]
    raise RuntimeError(
        "early gate: locally infeasible trajectory (reverse required, "
        "lateral closed, off-road start)"
    )


def _is_checker_like(checker) -> bool:
    """Accept TrajectoryChecker by identity or by interface (P-16).

    checker.py is importable as both `checker` and `src.checker`;
    the two module objects make isinstance() fail on a perfectly
    valid checker (dual-identity). Accept either the exact type or
    any object exposing the check()/get_safe_trajectory() interface.
    """
    if isinstance(checker, TrajectoryChecker):
        return True
    return callable(getattr(checker, "check", None)) and callable(
        getattr(checker, "get_safe_trajectory", None)
    )


def _memo_key(trajectory: np.ndarray, kwargs: Dict) -> bytes:
    """Quantize an ego trajectory exactly as the checker does (S32).

    `TrajectoryChecker._add_trajectory_to` rounds each coordinate to
    integer centimeters before emitting `pos/4`; two float arrays that
    round to the same centimeters therefore ground to identical facts
    and yield identical verdicts. The flag byte keeps the legacy
    2-tuple and the `include_constraints` 3-tuple contracts apart.
    """
    arr = np.asarray(trajectory, dtype=np.float64)
    cm = np.empty(arr.shape, dtype=np.int64)
    for t in range(arr.shape[0]):
        cm[t, 0] = int(round(float(arr[t, 0]) * 100.0))
        cm[t, 1] = int(round(float(arr[t, 1]) * 100.0))
    flags = bytes(
        (
            1 if kwargs.get("include_constraints") else 0,
            1 if kwargs.get("include_internal") else 0,
        )
    )
    return cm.tobytes() + flags


def _copy_check_result(result):
    """Deep-copy a check() return so cached entries cannot be mutated."""
    if isinstance(result, tuple):
        return tuple(copy.deepcopy(part) for part in result)
    return copy.deepcopy(result)


def _check_cached(
    owner, memo: Dict[bytes, tuple], trajectory: np.ndarray, **kwargs
) -> tuple:
    """Check a trajectory, reusing an identical quantized state (S32).

    The fixpoint/rounds loop can revisit the exact same centimeter
    trajectory (period-2/3 oscillations, a strategy clipping to a
    boundary it already tested, a no-op solve, or a cap-0 iteration).
    Those revisits cannot change the ASP verdict, so a per-call memo
    avoids a redundant Clingo ground+solve. Cached tuples are
    deep-copied on both store and hit so caller mutation can never
    poison the cache. `owner` supplies the checker and the per-call
    `_memo_hits` counter.
    """
    key = _memo_key(trajectory, kwargs)
    cached = memo.get(key)
    if cached is not None:
        owner._memo_hits += 1
        return _copy_check_result(cached)
    result = owner.checker.check(trajectory, **kwargs)
    memo[key] = _copy_check_result(result)
    return result


def _normalize_prechecked(prechecked):
    """Validate an opt-in prechecked check() result (2- or 3-tuple)."""
    if prechecked is None:
        return None
    if not isinstance(prechecked, (tuple, list)) or len(prechecked) not in (2, 3):
        raise ValueError(
            "prechecked must be (is_safe, violations) or "
            "(is_safe, violations, constraints)"
        )
    return tuple(prechecked)


def _seed_trajectory_prechecked_memo(
    memo: Dict[bytes, tuple],
    trajectory: np.ndarray,
    prechecked: tuple,
    kwargs: Dict,
    first_kwargs: Dict,
) -> None:
    """Seed the per-call memo from an opt-in prechecked result.

    Mirrors the memo keys the normal initial check writes: the first
    check contract (which may request constraints) and the legacy plain
    2-tuple key used by the early gate / loop. A 3-tuple injection
    satisfies a constraints-requesting first check and degrades to the
    2-tuple verdict when constraints were not requested, matching
    check()'s arity for that contract. A plain 2-tuple can satisfy only
    a first check that does not request constraints; otherwise it seeds
    only the plain loop key so the constraints-bearing check still
    runs.
    """
    first_constraints = bool(first_kwargs.get("include_constraints"))
    plain = dict(kwargs)
    plain.pop("include_constraints", None)
    first_key = _memo_key(trajectory, first_kwargs)
    plain_key = _memo_key(trajectory, plain)
    if len(prechecked) == 3:
        if first_constraints:
            memo[first_key] = _copy_check_result(prechecked)
        else:
            two = _copy_check_result((prechecked[0], prechecked[1]))
            memo[first_key] = two
            if plain_key != first_key:
                memo[plain_key] = _copy_check_result(two)
    elif first_constraints:
        memo[plain_key] = _copy_check_result(prechecked)
    else:
        memo[first_key] = _copy_check_result(prechecked)
        if plain_key != first_key:
            memo[plain_key] = _copy_check_result(prechecked)


def _seed_qp_prechecked_memo(
    memo: Dict[bytes, tuple],
    trajectory: np.ndarray,
    prechecked: tuple,
    check_kwargs: Dict,
) -> None:
    """Seed QP's constrained memo from a 3-tuple prechecked result.

    QP always requests constraints for its initial check, so only a
    3-tuple can replace it; a plain 2-tuple is accepted for API parity
    and left to the real constrained check.
    """
    if len(prechecked) == 3:
        memo[_memo_key(trajectory, check_kwargs)] = _copy_check_result(prechecked)


class TrajectoryCorrector:
    """Corrects invalid trajectories to satisfy traffic rules.

    This class takes an invalid trajectory and applies corrections
    to make it satisfy all ASP traffic rules.

    Attributes:
        checker: TrajectoryChecker instance
        max_iterations: Maximum optimization iterations
    """

    def __init__(
        self,
        checker: TrajectoryChecker,
        max_iterations: int = 100,
        params: Optional[Dict] = None,
        params_file: Optional[str] = None,
        on_failure: str = "raise",
        record_trace: bool = False,
    ):
        """Initialize the corrector.

        Args:
            checker: Initialized TrajectoryChecker instance
            max_iterations: Maximum number of correction iterations
            params: Numeric strategy parameters (overrides file/defaults)
            params_file: Path to YAML params file. Defaults to
                <repo>/configs/correction_strategies.yaml when it exists.
            on_failure: 'raise' (default) raises RuntimeError when the
                fixpoint exhausts max_iterations; 'brake' instead holds
                the trajectory from the earliest remaining violation
                (maximum-braking fallback) and returns it with an
                'emergency_hold_uncorrectable' entry -- the upstream
                uncorrectable-plan contract (flag + hold + takeover).
            record_trace: S34 Phase 0: record a per-iteration trace in
                `last_trace` (check timing, checker profile snapshot,
                hard rules, drift, dirty tail, applied groups). Off by
                default; timing calls are guarded so the default path
                is unchanged.

        Raises:
            TypeError: If checker is not a TrajectoryChecker
            ValueError: If on_failure is neither 'raise' nor 'brake'
        """
        if not _is_checker_like(checker):
            raise TypeError("checker must be a TrajectoryChecker instance")
        if on_failure not in ("raise", "brake"):
            raise ValueError("on_failure must be 'raise' or 'brake'")

        self.checker = checker
        self.max_iterations = max_iterations
        self.on_failure = on_failure
        self.params = dict(DEFAULT_PARAMS)
        self.params.update(self._load_params(params_file))
        if params:
            self.params.update(params)
        # Additive introspection for profiling/parity checks (P-8/PR-3).
        self.last_stats: Dict = {}
        self.record_trace = bool(record_trace)
        self.last_trace: List[Dict] = []

    @staticmethod
    def _load_params(params_file: Optional[str]) -> Dict:
        """Load numeric params from a YAML file (RQ-1).

        Resolves <repo>/configs/correction_strategies.yaml by default.
        Returns {} when the file is absent or pyyaml is unavailable so
        built-in DEFAULT_PARAMS always apply.
        """
        candidates = []
        if params_file:
            candidates.append(Path(params_file))
        else:
            candidates.append(
                Path(__file__).parent.parent / "configs" / "correction_strategies.yaml"
            )
        for path in candidates:
            try:
                if path.exists():
                    import yaml

                    with open(path, "r") as f:
                        data = yaml.safe_load(f) or {}
                    return {k: v for k, v in data.items() if k in DEFAULT_PARAMS}
            except Exception:
                continue
        return {}

    def _check_cached(
        self, memo: Dict[bytes, tuple], trajectory: np.ndarray, **kwargs
    ) -> tuple:
        """Delegate to the module-level per-call memo (S32)."""
        return _check_cached(self, memo, trajectory, **kwargs)

    def _do_check(
        self, memo: Dict[bytes, tuple], trajectory: np.ndarray, **kwargs
    ) -> tuple:
        """Check, recording per-check timing when tracing is enabled."""
        if not self.record_trace:
            return self._check_cached(memo, trajectory, **kwargs)
        hits_before = self._memo_hits
        t0 = time.perf_counter()
        result = self._check_cached(memo, trajectory, **kwargs)
        self._last_check_ms = (time.perf_counter() - t0) * 1000.0
        self._last_check_memo = self._memo_hits > hits_before
        return result

    def _trace_gate(self, gate_info: Dict) -> None:
        """Append the early-gate decision to the trace (S34)."""
        if self.record_trace:
            self.last_trace.append(
                {"phase": "early_gate", "gate": gate_info, "final": False}
            )

    def early_gate(
        self,
        trajectory: np.ndarray,
        violations: List[Dict],
        constraints: Optional[Dict[str, list]],
        **kwargs,
    ) -> Dict:
        """Public wrapper over the S34 early-gate decision."""
        return early_gate_decision(
            self.checker,
            trajectory,
            violations,
            constraints,
            self.params,
            map_data=kwargs.get("map_data"),
        )

    def _trace_entry(
        self,
        iteration: int,
        violations: List[Dict],
        drift: float,
        final: bool = False,
    ) -> Optional[Dict]:
        """Append one per-iteration trace entry when enabled (S34)."""
        if not self.record_trace:
            return None
        memo_hit = bool(getattr(self, "_last_check_memo", False))
        hard = [
            v
            for v in violations
            if v.get("type", "violation") != "warning"
            and v["rule"] != "late_signal"
        ]
        entry = {
            "phase": "heuristic",
            "iteration": int(iteration),
            "check_ms": float(getattr(self, "_last_check_ms", 0.0)),
            "memo": memo_hit,
            # A memo hit does not run the checker, so the previous
            # profile would be stale; record an empty snapshot instead.
            "profile": (
                {}
                if memo_hit
                else copy.deepcopy(getattr(self.checker, "last_profile", {}))
            ),
            "rules": sorted({v["rule"] for v in hard}),
            "times": sorted({int(v["time"]) for v in hard}),
            "drift_m": float(drift),
            "dirty_from": None,
            "groups": [],
            "final": bool(final),
        }
        self.last_trace.append(entry)
        return entry

    @staticmethod
    def _periodic_stagnation(
        sig_history: List[frozenset],
        drift_history: List[float],
        period: int,
        cycles: int,
        max_drift_m: float,
        eps: float = 1e-6,
    ) -> bool:
        """D5: detect a repeated period-p cycle at same-phase drift.

        Drift fluctuates within a cycle (collision phase vs lane phase),
        so compare cycle-maximum drift at stride p, never adjacent
        steps. A cycle is stagnant when its findings repeat for `cycles`
        cycles and the cycle-maximum drift is strictly increasing, or
        when current drift exceeds the absolute cap while the cycle is
        still repeating. Bounded cycles are left to the exact-state
        detector (they may still be making progress).
        """
        if period < 1 or cycles < 1:
            return False
        need = (cycles + 1) * period
        if len(sig_history) < need or len(drift_history) < need:
            return False
        for i in range(1, cycles * period + 1):
            if sig_history[-i] != sig_history[-i - period]:
                return False
        # Compare cycle maxima, not just the triggering phase: drift can
        # grow in one phase while the other stays flat.
        window = drift_history[-(cycles + 1) * period:]
        block_max = [
            max(window[k * period:(k + 1) * period]) for k in range(cycles + 1)
        ]
        if period <= 2:
            # Collision/lane ping-pong is a 2-cycle and may be bounded;
            # the exact-return form is still a stall.
            stalled = all(block_max[k] <= block_max[k + 1] + eps for k in range(cycles))
        else:
            # Period-3 bounded cycles occur on legitimate scenes that
            # still resolve later; only growing drift is safe to cut.
            stalled = all(block_max[k] < block_max[k + 1] - eps for k in range(cycles))
        return stalled or drift_history[-1] >= max_drift_m

    @staticmethod
    def _signed_axis(dx: float, dy: float) -> Tuple[str, float]:
        """Return the dominant displacement axis and its signed value."""
        if abs(dy) >= abs(dx):
            return "y", (1.0 if dy > 0 else -1.0 if dy < 0 else 0.0)
        return "x", (1.0 if dx > 0 else -1.0 if dx < 0 else 0.0)

    @classmethod
    def _step_record(
        cls,
        group: str,
        rule: str,
        t: int,
        before: np.ndarray,
        corrected: np.ndarray,
    ) -> Dict:
        """One applied-correction record for damping and traces (S35)."""
        dx = float(corrected[t, 0] - before[t, 0])
        dy = float(corrected[t, 1] - before[t, 1])
        axis, sign = cls._signed_axis(dx, dy)
        return {
            "group": group,
            "rule": rule,
            "time": int(t),
            "delta_m": float(np.hypot(dx, dy)),
            "dx": dx,
            "dy": dy,
            "axis": axis,
            "sign": sign,
            "drift_m": 0.0,
        }

    @staticmethod
    def _min_agent_gap(trajectory: np.ndarray, other_vehicles) -> float:
        """Smallest ego-agent separation over the horizon (meters)."""
        if not other_vehicles:
            return float("inf")
        best = float("inf")
        for veh in other_vehicles:
            try:
                arr = np.asarray(veh, dtype=float)
                if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
                    continue
                n = min(len(trajectory), len(arr))
                d = np.linalg.norm(trajectory[:n] - arr[:n], axis=1)
                if len(d):
                    best = min(best, float(np.min(d)))
            except (IndexError, TypeError, ValueError):
                continue
        return best

    def _damping_y_bounds(self, t: int) -> Optional[Tuple[float, float]]:
        """Intersect emitted y-bounds at `t` (meters), when available."""
        bounds = getattr(self, "_damping_constraints", {}) or {}
        intervals = []
        for entry in bounds.get("y_bounds", []):
            try:
                et, lo, hi = entry
            except (TypeError, ValueError):
                continue
            if int(et) == int(t):
                intervals.append((float(lo) / 100.0, float(hi) / 100.0))
        for entry in bounds.get("y_bounds_range", []):
            try:
                t0, t1, lo, hi = entry
            except (TypeError, ValueError):
                continue
            if int(t0) <= int(t) <= int(t1):
                intervals.append((float(lo) / 100.0, float(hi) / 100.0))
        if not intervals:
            return None
        return max(lo for lo, _ in intervals), min(hi for _, hi in intervals)

    def _triangle_match(
        self,
        history: List[Dict],
        drift: float,
        window: int,
        seen: Dict[tuple, float],
    ) -> Optional[Dict]:
        """Detect a second occurrence of a longitudinal/lane triangle."""
        if len(history) < window:
            return None
        recent = history[-window:]
        times = [r["time"] for r in recent]
        if max(times) - min(times) > 1:
            return None
        longs = [
            r
            for r in recent
            if r["rule"] == "longitudinal_clearance" or r["group"] == "follow"
        ]
        lanes = [r for r in recent if r["rule"] == "lane_keeping"]
        if len(longs) < 2 or len(lanes) != 1:
            return None
        if len(longs) + len(lanes) != len(recent):
            return None
        long_signs = {r["sign"] for r in longs}
        lane_signs = {r["sign"] for r in lanes}
        if len(long_signs) != 1 or len(lane_signs) != 1:
            return None
        if 0.0 in long_signs or 0.0 in lane_signs:
            return None
        if long_signs == lane_signs:
            return None
        t = int(round(sum(times) / float(len(times))))
        key = (t, long_signs.pop(), lane_signs.pop())
        previous_drift = seen.get(key)
        if previous_drift is None:
            seen[key] = float(drift)
            return None
        # A bounded, non-growing triangle is the recoverable period-3
        # class (scene 8): leave it to the existing stagnation detector.
        if float(drift) <= previous_drift + 1e-6:
            seen[key] = float(drift)
            return None
        return {"time": t, "key": key, "drift": float(drift)}

    def _two_cycle_scale(
        self,
        history: List[Dict],
        t: int,
        drift: float,
        seen: Dict[tuple, float],
    ) -> float:
        """Damp a repeated antagonistic two-group pair at the same t."""
        if len(history) < 4:
            return 1.0
        a, b = history[-2], history[-1]
        c, d = history[-4], history[-3]
        if not (a["time"] == b["time"] == c["time"] == d["time"]):
            return 1.0
        if abs(int(a["time"]) - int(t)) > 1:
            return 1.0
        if a["group"] == b["group"] or a["sign"] == b["sign"]:
            return 1.0
        pair = (
            (a["group"], a["rule"], a["sign"]),
            (b["group"], b["rule"], b["sign"]),
        )
        prior = (
            (c["group"], c["rule"], c["sign"]),
            (d["group"], d["rule"], d["sign"]),
        )
        if pair != prior:
            return 1.0
        key = (int(a["time"]), pair)
        previous_drift = seen.get(key)
        seen[key] = float(drift)
        if previous_drift is None:
            return 1.0
        if float(drift) + 1e-9 < previous_drift:
            return 1.0
        return float(self.params.get("conflict_damping", 0.5))

    def _accel_scale(
        self, history: List[Dict], t: int, sig: frozenset, prev_sig
    ) -> float:
        """Accelerate a repeated signed correction (S35 monotone step)."""
        if len(history) < 2 or sig != prev_sig:
            return 1.0
        last = history[-1]
        if int(last["time"]) != int(t):
            return 1.0
        streak = 1
        for record in reversed(history[:-1]):
            if (
                record["time"] == t
                and record["group"] == last["group"]
                and record["rule"] == last["rule"]
                and record["sign"] == last["sign"]
            ):
                streak += 1
            else:
                break
        if streak < 2:
            return 1.0
        gain = float(self.params.get("step_accel_gain", 0.5))
        cap = float(self.params.get("step_accel_max", 2.0))
        return min(1.0 + gain * (streak - 1), cap)

    @staticmethod
    def _bounded_p3(sig_history: List[frozenset], drift_history: List[float]) -> bool:
        """True for a bounded period-3 cycle (scene-8 recovery class)."""
        if len(sig_history) < 6 or len(drift_history) < 6:
            return False
        if any(sig_history[-i] != sig_history[-i - 3] for i in (1, 2, 3)):
            return False
        current = max(drift_history[-3:])
        previous = max(drift_history[-6:-3])
        return current <= previous + 1e-9

    def _joint_damping_step(
        self,
        trajectory: np.ndarray,
        t: int,
        history: List[Dict],
        kwargs: Dict,
    ) -> Tuple[np.ndarray, Dict]:
        """One tail-rigid joint step for the longitudinal/lane triangle."""
        n = len(trajectory)
        t = max(0, min(int(t), n - 1))
        lane_center = self._resolve_lane_center(trajectory, t, **kwargs)
        longs = [
            r
            for r in reversed(history)
            if r["rule"] == "longitudinal_clearance" or r["group"] == "follow"
        ]
        escape = longs[0]["sign"] if longs else 1.0
        if escape == 0.0:
            escape = 1.0
        half_width = None
        indexer = getattr(self.checker, "lane_index_for", None)
        if callable(indexer):
            try:
                index = indexer(kwargs.get("map_data"))
            except Exception:
                index = None
            if index is not None:
                try:
                    _, width = index.nearest_centerline_distance(trajectory[t])
                    if width:
                        half_width = float(width) / 2.0
                except (TypeError, ValueError):
                    half_width = None
        if half_width is None:
            widths = []
            map_data = kwargs.get("map_data") or {}
            for width in (map_data.get("lane_width") or {}).values():
                try:
                    widths.append(float(width))
                except (TypeError, ValueError):
                    continue
            if widths:
                half_width = max(widths) / 2.0
        offset = float(self.params.get("lateral_shift_m", 2.0))
        if half_width is not None:
            offset = min(offset, max(0.0, half_width * 0.9))
        target_y = float(lane_center) + escape * offset
        bounds = self._damping_y_bounds(t)
        if bounds is not None:
            lo, hi = bounds
            target_y = (lo + hi) / 2.0 if lo > hi else min(max(target_y, lo), hi)
        max_step = float(self.params.get("max_step_m", 6.0))
        window = int(self.params.get("conflict_window", 3))
        dx = sum(r.get("dx", 0.0) for r in history[-window:])
        dx = max(-max_step, min(max_step, dx))
        pivot = max(1, int(t))
        dy = target_y - float(trajectory[pivot, 1])
        norm = float(np.hypot(dx, dy))
        if norm > max_step and norm > 0.0:
            scale = max_step / norm
            dx *= scale
            dy *= scale
        corrected = trajectory.copy()
        corrected[pivot:, 0] += dx
        corrected[pivot:, 1] += dy
        record = self._step_record(
            "damping", "joint_triangle_projection", t, trajectory, corrected
        )
        return corrected, record

    def correct(
        self,
        trajectory: np.ndarray,
        prechecked=None,
        **kwargs,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """Correct an invalid trajectory.

        Args:
            trajectory: Invalid trajectory, shape (T, 2)
            prechecked: Opt-in precomputed check() result for this exact
                trajectory/context: (is_safe, violations) or
                (is_safe, violations, constraints). When supplied it
                seeds the per-call memo identically to the initial
                check (including the plain 2-tuple key used by the
                early gate); omitted preserves the default path.
            **kwargs: Arguments for TrajectoryChecker.check()

        Returns:
            Tuple of:
                - corrected_trajectory: Shape (T, 2)
                - applied_corrections: List[Dict] with structure:
                    {
                        'rule': str,
                        'timestep': int,
                        'correction_type': str,
                        'original_value': Any,
                        'corrected_value': Any
                    }

        Raises:
            RuntimeError: If correction fails after max_iterations
                (unless on_failure='brake', which holds instead)
        """
        if prechecked is None:
            prechecked = kwargs.pop("initial_result", None)
        else:
            kwargs.pop("initial_result", None)
        prechecked = _normalize_prechecked(prechecked)
        # Check if already valid
        t_start = time.perf_counter()
        checks = 1
        iteration = 0
        # S32: per-call cache keyed by the exact centimeter trajectory
        # the checker would flat-map. Context (map/agents/lights) is
        # invariant across one correct() call by contract.
        memo: Dict[bytes, tuple] = {}
        self._memo_hits = 0
        self._frenet_disabled = False
        self._damping_stats = {
            "joint_steps": 0,
            "conflict_damped": 0,
            "accelerated": 0,
            "noop_breaks": 0,
            "progress_breaks": 0,
        }
        anchor = trajectory[0].copy()
        self._anchor_stats = {
            "moved": False,
            "t0_forward_attempted": False,
            "t0_static_remaining": [],
            "t0_forward_remaining": [],
            "start_state_uncorrectable": False,
        }
        damping_enabled = bool(
            self.params.get("convergence_damping_enabled", False)
        )
        joint_enabled = damping_enabled and bool(
            self.params.get("damping_joint_enabled", True)
        )
        two_cycle_enabled = damping_enabled and bool(
            self.params.get("damping_two_cycle_enabled", True)
        )
        accel_enabled = damping_enabled and bool(
            self.params.get("damping_accel_enabled", True)
        )
        noop_guard_enabled = damping_enabled and bool(
            self.params.get("damping_noop_guard_enabled", True)
        )
        progress_cap_enabled = damping_enabled and bool(
            self.params.get("damping_progress_cap_enabled", True)
        )
        conflict_window = max(2, int(self.params.get("conflict_window", 3)))
        progress_window = max(1, int(self.params.get("progress_window", 8)))
        noop_break_after = max(1, int(self.params.get("noop_break_after", 2)))
        if self.record_trace:
            self.last_trace = []
        # S34 Phase 1: the gate needs the emitted constraints, so the
        # initial check requests them (same ground+solve). Seed the
        # plain 2-tuple memo entry with the identical verdict so the
        # first loop iteration stays a memo hit (S33 behavior).
        gate_enabled = bool(self.params.get("early_gate_enabled", True))
        constraints_enabled = gate_enabled or damping_enabled
        first_kwargs = dict(kwargs)
        if constraints_enabled:
            first_kwargs["include_constraints"] = True
        if prechecked is not None:
            _seed_trajectory_prechecked_memo(
                memo, trajectory, prechecked, kwargs, first_kwargs
            )
        result = self._do_check(memo, trajectory, **first_kwargs)
        if len(result) == 3:
            is_safe, violations, constraints = result
        else:
            is_safe, violations = result
            constraints = {}
        # S35: joint damping projects against the bounds emitted for the
        # initial state (per-call context is invariant by contract).
        self._damping_constraints = constraints if constraints_enabled else {}
        if gate_enabled and len(result) == 3:
            plain = dict(kwargs)
            plain.pop("include_constraints", None)
            memo[_memo_key(trajectory, plain)] = _copy_check_result(
                (is_safe, violations)
            )
        self._trace_entry(0, violations, 0.0)

        if is_safe:
            self._record_stats(t_start, checks, iteration, {})
            return trajectory.copy(), []

        # Fail-safe timeout: do not run the fixpoint against a solver
        # that already timed out (every re-check would time out again).
        if any(v["rule"] == SOLVER_TIMEOUT_RULE for v in violations):
            self._record_stats(t_start, checks, iteration, {})
            return self._timeout_terminal(trajectory, violations)

        # S34 Phase 1: early uncorrectable-scene gate. Fires only when
        # the emitted bounds prove local infeasibility, so the fixpoint
        # cannot help; apply on_failure after one check.
        gate_info = self.early_gate(trajectory, violations, constraints, **kwargs)
        self._trace_gate(gate_info)
        seed = trajectory.copy()
        seed_entries: List[Dict] = []
        if (
            gate_info.get("triggered")
            and gate_info.get("pattern") == "off_road_start"
        ):
            # An off-road *start* is a state observation, not proof the
            # plan is uncorrectable: try projecting T>=1 onto the lane
            # center once. Accept when only state/hazard observations
            # remain; otherwise honour the gate.
            probe = _project_tail_to_lane(self.checker, trajectory, kwargs)
            if probe is not None:
                checks += 1
                _, probe_violations = self._do_check(memo, probe, **kwargs)
                if not self._actionable_hard(probe_violations):
                    seed = probe
                    seed_entries = [
                        {
                            "rule": "lane_keeping",
                            "timestep": 1,
                            "correction_type": "project_tail_to_lane_probe",
                            "original_value": trajectory[1].tolist(),
                            "corrected_value": probe[1].tolist(),
                        }
                    ]
                    gate_info["probe_accepted"] = True
        if gate_info.get("triggered") and not gate_info.get("probe_accepted"):
            hard = [
                v
                for v in violations
                if v.get("type", "violation") != "warning"
                and v["rule"] != "late_signal"
            ]
            self._record_stats(t_start, checks, iteration, {})
            return _gate_terminal(trajectory, hard, self.on_failure)

        # Apply corrections iteratively, grouped by timestep. Warnings
        # (advisory) and non-geometric findings (late_signal) are
        # reported but excluded from the fixpoint so the loop terminates.
        corrected = seed
        applied_corrections = list(seed_entries)
        group_counts: Dict[str, int] = {}
        group_cap = int(self.params.get("group_cap", 40))
        # Stagnation detection (PR-1/D5): repeated period-1/2/3
        # finding cycles stop improving the plan; break to the fallback
        # early instead of burning max_iterations x full re-grounds.
        # Drift is compared at same-phase stride p (never adjacent
        # steps) because displacement fluctuates within a cycle.
        sig_history: List[frozenset] = []
        drift_history: List[float] = []
        stagnant = 0
        last_sig = None
        stagnation_cycles = max(1, int(self.params.get("stagnation_cycles", 3)))
        max_stagnation_drift_m = float(self.params.get("max_stagnation_drift_m", 10.0))
        # S35 damping state: applied step history, repeated-cycle
        # detectors, and the no-op/progress guards.
        step_history: List[Dict] = []
        triangle_seen: Dict[tuple, float] = {}
        two_cycle_seen: Dict[tuple, float] = {}
        prev_sig = None
        noop_streak = 0
        progress_best = None
        progress_stale = 0

        loop_kwargs = dict(kwargs)
        loop_kwargs.pop("include_constraints", None)
        for iteration in range(self.max_iterations):
            # Check current state. The per-call constraints stay those
            # of the initial plan (the damping/strategy contract);
            # recomputing them mid-fixpoint made the bounds chase the
            # corrections and regressed the dense scenes.
            checks += 1
            is_safe, violations = self._do_check(
                memo, corrected, **loop_kwargs
            )
            violations = self._filter_follower_observations(
                violations,
                corrected,
                trajectory,
                kwargs.get("other_vehicles"),
            )
            drift = float(np.max(np.abs(corrected - trajectory)))
            # Trace iteration numbering is 1-based after the initial
            # state entry (iteration 0).
            entry = self._trace_entry(iteration + 1, violations, drift)

            if is_safe:
                self._record_stats(t_start, checks, iteration, group_counts)
                return corrected, applied_corrections

            # Late timeout (first check was fine): stop instead of
            # burning the remaining iteration budget.
            if any(v["rule"] == SOLVER_TIMEOUT_RULE for v in violations):
                self._record_stats(t_start, checks, iteration, group_counts)
                return self._timeout_terminal(corrected, violations)

            hard = self._actionable_hard(violations)
            blocked_gap = self._blocked_gap_keys(applied_corrections)
            if blocked_gap:
                hard = [
                    v
                    for v in hard
                    if (v["rule"], int(v["time"])) not in blocked_gap
                ]
            if not hard:
                # Only state/hazard/warning observations remain: the
                # plan cannot change them, so report and return the
                # best-effort trajectory instead of an emergency hold.
                self._record_anchor_stats(violations)
                applied_corrections.extend(
                    self._advisory_entries(violations, corrected)
                )
                self._record_stats(t_start, checks, iteration, group_counts)
                return corrected, applied_corrections

            sig = frozenset(
                (v["rule"], v.get("vehicle", ""), v.get("vehicle2", ""), v["time"])
                for v in hard
            )
            stagnant, last_sig, sig_history, drift_history, stalled = (
                self._stagnation_break(
                    sig,
                    last_sig,
                    stagnant,
                    sig_history,
                    drift_history,
                    drift,
                    stagnation_cycles,
                    max_stagnation_drift_m,
                )
            )
            if stalled:
                break
            frenet_budget = int(
                self.params.get("frenet_max_iterations", 8)
            )
            if iteration >= frenet_budget:
                self._frenet_disabled = True

            hist_start = len(step_history)
            trace_groups: Optional[List[Dict]] = [] if entry is not None else None
            skip_times = set()
            step_scales: Dict[int, float] = {}
            if damping_enabled:
                triangle = None
                closed_lane = {
                    "sidewalk_encroachment",
                    "bike_lane_encroachment",
                    "restricted_lane",
                } & {v["rule"] for v in hard}
                if joint_enabled and not closed_lane:
                    triangle = self._triangle_match(
                        step_history, drift, conflict_window, triangle_seen
                    )
                if triangle is not None:
                    triangle_seen.pop(triangle["key"], None)
                    joint_t = int(triangle["time"])
                    before_joint = corrected.copy()
                    corrected, joint_record = self._joint_damping_step(
                        corrected, joint_t, step_history, kwargs
                    )
                    if not np.allclose(corrected[0], anchor, atol=1e-9):
                        self._anchor_stats["moved"] = True
                        corrected[0] = anchor
                    step_history.append(joint_record)
                    if trace_groups is not None:
                        trace_groups.append(dict(joint_record))
                    applied_corrections.append(
                        {
                            "rule": "convergence_damping",
                            "timestep": joint_t,
                            "correction_type": "joint_triangle_projection",
                            "original_value": before_joint[joint_t].tolist(),
                            "corrected_value": corrected[joint_t].tolist(),
                        }
                    )
                    skip_times.add(joint_t)
                    self._damping_stats["joint_steps"] += 1
                for t in sorted({int(v["time"]) for v in hard}):
                    if t in skip_times:
                        continue
                    if two_cycle_enabled:
                        damp = self._two_cycle_scale(
                            step_history, t, drift, two_cycle_seen
                        )
                        if damp != 1.0:
                            step_scales[t] = min(
                                step_scales.get(t, 1.0), damp
                            )
                            self._damping_stats["conflict_damped"] += 1
                    if accel_enabled:
                        scale = self._accel_scale(
                            step_history, t, sig, prev_sig
                        )
                        if scale != 1.0:
                            step_scales[t] = min(
                                step_scales.get(t, 1.0), scale
                            )
                            self._damping_stats["accelerated"] += 1
            max_step = (
                float(self.params.get("max_step_m", 6.0))
                if damping_enabled
                else None
            )
            corrected, dirty_from = self._apply_grouped(
                corrected,
                hard,
                group_counts,
                group_cap,
                applied_corrections,
                kwargs,
                trace_groups=trace_groups,
                step_history=step_history,
                skip_times=skip_times or None,
                step_scales=step_scales or None,
                max_step_m=max_step,
            )
            if not np.allclose(corrected[0], anchor, atol=1e-9):
                self._anchor_stats["moved"] = True
                corrected[0] = anchor
            if entry is not None:
                entry["dirty_from"] = dirty_from
                entry["groups"] = trace_groups or []
            if damping_enabled:
                new_records = step_history[hist_start:]
                for record in new_records:
                    record["drift_m"] = drift
                applied_now = [
                    r for r in new_records if r["delta_m"] > 1e-9
                ]
                if not applied_now and (prev_sig is None or sig == prev_sig):
                    noop_streak += 1
                    if (
                        noop_guard_enabled
                        and noop_streak >= noop_break_after
                    ):
                        self._damping_stats["noop_breaks"] += 1
                        break
                else:
                    noop_streak = 0
                if sig != prev_sig:
                    progress_best = None
                    progress_stale = 0
                gap = self._min_agent_gap(
                    corrected, kwargs.get("other_vehicles")
                )
                metric = (len(hard), gap, drift)
                if progress_best is None:
                    progress_best = metric
                    progress_stale = 0
                else:
                    better = (
                        len(hard) < progress_best[0]
                        or gap > progress_best[1] + 1e-9
                        or drift < progress_best[2] - 1e-9
                    )
                    if better:
                        progress_best = metric
                        progress_stale = 0
                    else:
                        progress_stale += 1
                        if (
                            progress_cap_enabled
                            and progress_stale >= progress_window
                            and not self._bounded_p3(
                                sig_history, drift_history
                            )
                        ):
                            self._damping_stats["progress_breaks"] += 1
                            break
                prev_sig = sig

        # Final check
        checks += 1
        is_safe, violations = self._do_check(memo, corrected, **kwargs)
        violations = self._filter_follower_observations(
            violations,
            corrected,
            trajectory,
            kwargs.get("other_vehicles"),
        )
        if not is_safe:
            corrected, violations, checks, repaired = self._try_t0_forward_repair(
                memo, corrected, violations, anchor, kwargs, checks
            )
            if repaired:
                is_safe = True
        if not is_safe:
            self._record_anchor_stats(violations)
        if self.record_trace:
            final_entry = self._trace_entry(
                int(iteration) + 2,
                violations,
                float(np.max(np.abs(corrected - trajectory))),
                final=True,
            )
            if final_entry is not None:
                final_entry["dirty_from"] = None
        if not is_safe:
            if any(v["rule"] == SOLVER_TIMEOUT_RULE for v in violations):
                self._record_stats(t_start, checks, iteration, group_counts)
                return self._timeout_terminal(corrected, violations)
            actionable = self._actionable_hard(violations)
            blocked_gap = self._blocked_gap_keys(applied_corrections)
            if blocked_gap:
                actionable = [
                    v
                    for v in actionable
                    if (v["rule"], int(v["time"])) not in blocked_gap
                ]
            if not actionable:
                # Only state/hazard/warning observations remain. The
                # fixpoint cannot change them; keep the best-effort
                # plan and report them instead of freezing the tail.
                applied_corrections.extend(
                    self._advisory_entries(violations, corrected)
                )
                self._record_stats(t_start, checks, iteration, group_counts)
                return corrected, applied_corrections
            if self._is_stationary_plan(corrected):
                wait_rules = {
                    "unsafe_lane_change_gap",
                    "illegal_lane_change",
                }
                if all(
                    v["rule"] in STOP_RULES or v["rule"] in wait_rules
                    for v in actionable
                ):
                    # A stationary yield/wait plan whose remaining
                    # findings are stop/gap rules is a valid hold, not
                    # an uncorrectable emergency.
                    applied_corrections.extend(
                        self._advisory_entries(violations, corrected)
                    )
                    self._record_stats(
                        t_start, checks, iteration, group_counts
                    )
                    return corrected, applied_corrections
            if self.on_failure == "brake":
                # Maximum-braking fallback: hold from the earliest
                # remaining actionable violation and flag the plan
                # uncorrectable for upstream takeover instead of raising.
                t0 = max(min(v["time"] for v in actionable), 1)
                corrected, _ = self._hold_position(corrected, t0, **kwargs)
                applied_corrections.append(
                    {
                        "rule": actionable[0]["rule"],
                        "timestep": t0,
                        "correction_type": "emergency_hold_uncorrectable",
                        "original_value": trajectory[
                            min(t0, len(trajectory) - 1)
                        ].tolist(),
                        "corrected_value": corrected[
                            min(t0, len(corrected) - 1)
                        ].tolist(),
                    }
                )
                self._record_stats(t_start, checks, iteration, group_counts)
                return corrected, applied_corrections
            self._record_stats(t_start, checks, iteration, group_counts)
            raise RuntimeError(
                f"Failed to correct trajectory after {self.max_iterations} iterations"
            )

        self._record_stats(t_start, checks, iteration, group_counts)
        return corrected, applied_corrections

    def _record_stats(
        self, t_start: float, checks: int, iteration: int, group_counts: Dict[str, int]
    ) -> None:
        """Store additive per-call introspection (P-8/PR-3, S35)."""
        memo_hits = int(getattr(self, "_memo_hits", 0))
        self.last_stats = {
            "iterations": int(iteration),
            "checks": int(checks),
            "real_checks": max(0, int(checks) - memo_hits),
            "memo_hits": memo_hits,
            "group_counts": dict(group_counts),
            "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
            "damping": dict(getattr(self, "_damping_stats", {})),
            "anchor": dict(getattr(self, "_anchor_stats", {})),
        }

    def _timeout_terminal(self, trajectory: np.ndarray, violations: List[Dict]):
        """Apply on_failure immediately after a solver timeout.

        A timeout is not a rule violation the fixpoint can repair; the
        only safe responses are the existing terminal contracts:
        'brake' holds from the earliest finding (or start), 'raise'
        raises SolverTimeoutError (a RuntimeError subclass).
        """
        t0 = max(min(int(v.get("time", 1)) for v in violations), 1)
        t0 = min(t0, len(trajectory) - 1)
        if self.on_failure == "brake":
            corrected, _ = self._hold_position(trajectory.copy(), t0)
            entry = {
                "rule": SOLVER_TIMEOUT_RULE,
                "timestep": t0,
                "correction_type": "emergency_hold_uncorrectable",
                "original_value": trajectory[t0].tolist(),
                "corrected_value": corrected[t0].tolist(),
            }
            return corrected, [entry]
        raise SolverTimeoutError(
            "solver exceeded timeout_s=" f"{getattr(self.checker, 'timeout_s', None)}"
        )

    @staticmethod
    def _advisory_entries(violations: List[Dict], corrected: np.ndarray) -> List[Dict]:
        """Report advisory findings without touching the trajectory."""
        return [
            {
                "rule": v["rule"],
                "timestep": v["time"],
                "correction_type": "advisory_no_change",
                "original_value": corrected[v["time"]].tolist(),
                "corrected_value": corrected[v["time"]].tolist(),
            }
            for v in violations
        ]

    def _stagnation_break(
        self,
        sig: frozenset,
        last_sig: Optional[frozenset],
        stagnant: int,
        sig_history: List[frozenset],
        drift_history: List[float],
        drift: float,
        stagnation_cycles: int,
        max_stagnation_drift_m: float,
    ) -> Tuple[int, Optional[frozenset], List[frozenset], List[float], bool]:
        """Update period-1/2/3 stagnation state; return whether to break."""
        # Period-1: preserve the original early break on identical
        # consecutive finding sets (group_cap=0 fixtures).
        if sig == last_sig:
            stagnant += 1
            if stagnant >= 3:
                return (stagnant, last_sig, sig_history, drift_history, True)
        else:
            stagnant = 0
            last_sig = sig
        sig_history.append(sig)
        drift_history.append(drift)
        # Keep enough history for period 3 Ã— stagnation_cycles.
        max_hist = (stagnation_cycles + 1) * 3
        if len(sig_history) > max_hist:
            sig_history = sig_history[-max_hist:]
            drift_history = drift_history[-max_hist:]
        stalled = any(
            self._periodic_stagnation(
                sig_history, drift_history, p, stagnation_cycles, max_stagnation_drift_m
            )
            for p in (2, 3)
        )
        return (stagnant, last_sig, sig_history, drift_history, stalled)

    def _apply_grouped(
        self,
        corrected: np.ndarray,
        hard: List[Dict],
        group_counts: Dict[str, int],
        group_cap: int,
        applied_corrections: List[Dict],
        kwargs: Dict,
        trace_groups: Optional[List[Dict]] = None,
        step_history: Optional[List[Dict]] = None,
        skip_times: Optional[set] = None,
        step_scales: Optional[Dict[int, float]] = None,
        max_step_m: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """Apply one correction per timestep under the dirty-tail guard.

        Stale-snapshot guard (P-16): tail-rewriting strategies
        (hold/speed/boost) invalidate later timesteps in the same pass;
        dirty timesteps are revisited next iteration with a fresh
        check. Per-group caps bound single-strategy churn (P-6).

        S35: `step_history` records every applied step for the damping
        detectors, `skip_times` excludes a timestep already handled by
        the joint step, `step_scales` damps/accelerates a step, and
        `max_step_m` caps the point displacement from `max_step_m`.

        Returns `(corrected, dirty_from)`; when `trace_groups` is a
        list, one `{group, rule, time, delta_m, axis, sign}` entry is
        appended per applied correction (S34 Phase 0 trace).
        """
        by_time: Dict[int, List[Dict]] = {}
        for v in hard:
            by_time.setdefault(v["time"], []).append(v)
        lateral_hold_t = None
        if self.params.get("lateral_clearance_hold_enabled", False):
            lateral_hold_t = _lateral_clearance_hold_time(hard)
        dirty_from = len(corrected)
        for t in sorted(by_time):
            if skip_times and t in skip_times:
                continue
            if t >= dirty_from:
                continue
            chosen = by_time[t][0]
            if lateral_hold_t is not None and int(t) == lateral_hold_t:
                for violation in by_time[t]:
                    if violation.get("rule") == "lateral_clearance":
                        chosen = violation
                        break
            rule = chosen["rule"]
            group, _ = strategy_for(rule)
            group_key = group or "advisory"
            if group_counts.get(group_key, 0) >= group_cap:
                continue
            before = corrected.copy()
            corrected, correction = self._apply_correction(
                corrected, chosen, **kwargs
            )
            scale = float((step_scales or {}).get(t, 1.0))
            if scale != 1.0:
                corrected = before + (corrected - before) * scale
            if max_step_m is not None and group_key == "lane":
                delta = corrected[t] - before[t]
                norm = float(np.linalg.norm(delta))
                if norm > max_step_m > 0.0:
                    corrected = before + (corrected - before) * (
                        max_step_m / norm
                    )
            correction["corrected_value"] = corrected[t].tolist()
            applied_corrections.append(correction)
            group_counts[group_key] = group_counts.get(group_key, 0) + 1
            record = self._step_record(
                group_key, rule, int(t), before, corrected
            )
            if step_history is not None:
                step_history.append(record)
            if trace_groups is not None:
                trace_groups.append(dict(record))
            if not np.array_equal(before[t:], corrected[t:]):
                dirty_from = min(dirty_from, t)
        return corrected, dirty_from

    def _apply_correction(
        self, trajectory: np.ndarray, violation: Dict, **kwargs
    ) -> Tuple[np.ndarray, Dict]:
        """Apply correction for a specific violation.

        Args:
            trajectory: Current trajectory
            violation: Violation dictionary

        Returns:
            Tuple of (corrected_trajectory, correction_info)
        """
        rule = violation["rule"]
        t = violation["time"]

        corrected = trajectory.copy()
        correction_info = {
            "rule": rule,
            "timestep": t,
            "original_value": trajectory[t].tolist(),
        }

        # Dispatch via the central rule -> strategy table (IF-1).
        # Every branch changes the trajectory (except advisory
        # late_signal, handled by the caller) so the fixpoint always
        # makes progress.
        group, method_name = strategy_for(rule)
        # Strategies can inspect the exact finding (e.g. interstep
        # collisions have no ASP bounds of their own).
        self._current_violation = violation
        if (
            self.params.get("lane_change_abort_enabled", False)
            and rule in ("unsafe_lane_change_gap", "illegal_lane_change")
        ):
            group, method_name = (
                "lane_change_abort",
                "_correct_lane_change_abort",
            )

        if group is None:
            # Advisory finding: report, do not touch the trajectory.
            correction_info["correction_type"] = "advisory_no_change"

        elif group == "unknown":
            # Unknown future rule: conservative hold guarantees progress.
            corrected, correction_type = self._hold_position(corrected, t, **kwargs)
            correction_info["correction_type"] = f"hold_unknown_{correction_type}"

        else:
            strategy = getattr(self, method_name)
            corrected, correction_type = strategy(corrected, t, **kwargs)
            correction_info["correction_type"] = correction_type

        correction_info["corrected_value"] = corrected[t].tolist()

        return corrected, correction_info

    def _resolve_speed_target(self, trajectory: np.ndarray, t: int, **kwargs) -> float:
        """Resolve the applicable speed target in m/s (P-16).

        Conservative minimum over: active zone speed limits covering
        the violation point, map speed limits, then the configured
        default. kwargs carries the same map_data/zones passed to
        check(), so no new plumbing is needed.
        """
        candidates = []
        x, y = float(trajectory[t, 0]), float(trajectory[t, 1])
        for zone in kwargs.get("zones") or []:
            try:
                if not zone.get("active", False):
                    continue
                if (
                    zone["x1"] <= x <= zone["x2"]
                    and zone["y1"] <= y <= zone["y2"]
                    and "speed_limit" in zone
                ):
                    candidates.append(float(zone["speed_limit"]))
            except (KeyError, TypeError):
                continue
        map_data = kwargs.get("map_data") or {}
        for lim in (map_data.get("speed_limit") or {}).values():
            try:
                candidates.append(float(lim))
            except (TypeError, ValueError):
                continue
        candidates.append(float(self.params["default_speed_target_ms"]))
        return max(0.1, min(candidates))

    def _resolve_lane_center(self, trajectory: np.ndarray, t: int, **kwargs) -> float:
        """Resolve the lane-center y in meters for the violation point.

        Uses the nearest map lane centerline covering the point's x
        (axis-aligned segments); falls back to the configured default
        when no map lane matches (P-16: no more hardcoded y=0).
        """
        x = float(trajectory[t, 0])
        best_y = None
        best_dist = None
        map_data = kwargs.get("map_data") or {}
        for segments in (map_data.get("lanes") or {}).values():
            for seg in segments:
                try:
                    x1, y1, x2, y2 = (
                        float(seg["x1"]),
                        float(seg["y1"]),
                        float(seg["x2"]),
                        float(seg["y2"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if y1 == y2 and min(x1, x2) <= x <= max(x1, x2):
                    d = abs(float(trajectory[t, 1]) - y1)
                    if best_dist is None or d < best_dist:
                        best_dist, best_y = d, y1
        if best_y is None:
            return float(self.params["fallback_lane_center_y"])
        return best_y

    def _correct_speed_limit(
        self, trajectory: np.ndarray, t: int, **kwargs
    ) -> Tuple[np.ndarray, str]:
        """Correct speed limit violation.

        Strategy: Scale trajectory from the violation point onward so
        velocity stays under the applicable limit (map/zone-aware,
        config default otherwise).

        Args:
            trajectory: Current trajectory
            t: Violation timestep

        Returns:
            Tuple of (corrected_trajectory, correction_type)
        """
        if t == 0:
            return trajectory, "no_change"

        # Compute current velocity magnitude at violation timestep
        dx = trajectory[t, 0] - trajectory[t - 1, 0]
        dy = trajectory[t, 1] - trajectory[t - 1, 1]
        current_speed_ms = np.sqrt(dx**2 + dy**2)  # m/s (positions are in meters)

        target_speed_ms = self._resolve_speed_target(trajectory, t, **kwargs)

        if current_speed_ms > target_speed_ms:
            scale = target_speed_ms / current_speed_ms
            # Scale entire trajectory from the violation point onward
            base_x = trajectory[t - 1, 0]
            base_y = trajectory[t - 1, 1]
            if self._frenet_active() and self.params.get(
                "frenet_longitudinal_enabled", True
            ):
                if self._frenet_transform_tail(
                    trajectory, t, kwargs, scale=scale
                ):
                    return trajectory, "frenet_velocity_scaled_to_limit"
            for t2 in range(t, len(trajectory)):
                rel_x = trajectory[t2, 0] - base_x
                rel_y = trajectory[t2, 1] - base_y
                trajectory[t2, 0] = base_x + rel_x * scale
                trajectory[t2, 1] = base_y + rel_y * scale

        return trajectory, "velocity_scaled_to_limit"

    @staticmethod
    def _is_forward_difference_finding(violation: Dict) -> bool:
        """True when changing T=1 can legally clear a T=0 finding."""
        return _is_forward_difference(violation)

    @staticmethod
    def _actionable_hard(violations: List[Dict]) -> List[Dict]:
        """Findings the fixpoint may edit the plan to clear.

        Excludes warnings/advisory findings, externally caused hazards,
        and T=0 positional findings (the anchor is pinned). Those are
        still returned by the checker and reported by the corrector.
        """
        return [v for v in violations if _is_actionable_finding(v)]

    def _record_anchor_stats(self, violations: List[Dict]) -> None:
        """Populate the T=0 anchor introspection (P1 contract)."""
        t0_remaining = [
            v
            for v in violations
            if int(v.get("time", -1)) == 0
            and v.get("type", "violation") != "warning"
            and v.get("rule") != "late_signal"
        ]
        self._anchor_stats["t0_static_remaining"] = sorted(
            {
                v["rule"]
                for v in t0_remaining
                if not self._is_forward_difference_finding(v)
            }
        )
        self._anchor_stats["t0_forward_remaining"] = sorted(
            {
                v["rule"]
                for v in t0_remaining
                if self._is_forward_difference_finding(v)
            }
        )
        self._anchor_stats["start_state_uncorrectable"] = bool(
            self._anchor_stats["t0_static_remaining"]
        )

    @staticmethod
    def _is_stationary_plan(trajectory: np.ndarray) -> bool:
        """True when the plan holds one position for the whole horizon."""
        if len(trajectory) < 2:
            return True
        return float(
            np.max(np.linalg.norm(trajectory[1:] - trajectory[0], axis=1))
        ) < 0.5

    def _blocked_gap_keys(self, applied: List[Dict]) -> set:
        """Lane-change-gap findings that exhausted their attempt cap."""
        cap = int(self.params.get("gap_attempt_cap", 3))
        if cap <= 0:
            return set()
        counts: Dict[tuple, int] = {}
        for entry in applied:
            rule = str(entry.get("rule", ""))
            if rule not in ("unsafe_lane_change_gap", "illegal_lane_change"):
                continue
            key = (rule, int(entry.get("timestep", -1)))
            counts[key] = counts.get(key, 0) + 1
        return {key for key, count in counts.items() if count >= cap}

    def _filter_follower_observations(
        self,
        violations: List[Dict],
        corrected: np.ndarray,
        original: np.ndarray,
        other_vehicles,
    ) -> List[Dict]:
        """Drop collision findings from non-closing followers at a stop.

        The bare R4.5 bubble is direction-blind: a stationary vehicle
        4.8 m behind a stopped (yielding) ego is not a plan defect the
        corrector can remove. Keep the finding when the ego is moving,
        the threat is ahead/lateral, or the follower is closing.
        """
        if not other_vehicles:
            return violations
        agents = getattr(
            self.checker, "_last_culled_agents", None
        ) or other_vehicles
        kept: List[Dict] = []
        for v in violations:
            if (
                v.get("rule") != "collision_avoidance"
                or v.get("type") == "hazard"
            ):
                kept.append(v)
                continue
            vid = str(v.get("vehicle2", ""))
            if not vid.startswith("vehicle_"):
                kept.append(v)
                continue
            try:
                idx = int(vid.split("_", 1)[1])
            except (IndexError, ValueError):
                kept.append(v)
                continue
            t = int(v.get("time", -1))
            if not (0 <= t < len(corrected) and 0 <= idx < len(agents)):
                kept.append(v)
                continue
            agent = np.asarray(agents[idx], dtype=float)
            if (
                agent.ndim != 2
                or agent.shape[1] != 2
                or t >= len(agent)
            ):
                kept.append(v)
                continue
            if t > 0:
                speed = float(
                    np.linalg.norm(corrected[t] - corrected[t - 1])
                )
                heading = original[t] - original[t - 1]
            else:
                speed = float(
                    np.linalg.norm(corrected[1] - corrected[0])
                )
                heading = original[1] - original[0]
            if speed >= 1.0:
                kept.append(v)
                continue
            hn = float(np.linalg.norm(heading))
            if hn < 1e-6:
                kept.append(v)
                continue
            hn_vec = heading / hn
            rel = agent[t] - corrected[t]
            lateral = abs(
                float(hn_vec[0] * rel[1] - hn_vec[1] * rel[0])
            )
            if speed < 1.0 and lateral >= 1.5:
                # Stopped ego, agent passing >= 1.5 m to the side (the
                # R4.1 minimum is 1 m): a clearance observation, not a
                # collision the plan can remove without entering the
                # intersection.
                continue
            if float(rel @ hn_vec) >= -1.0:
                kept.append(v)
                continue
            if t + 1 < min(len(agent), len(corrected)):
                agent_vel = agent[t + 1] - agent[t]
            elif t > 0:
                agent_vel = agent[t] - agent[t - 1]
            else:
                agent_vel = np.zeros(2)
            agent_speed = float(agent_vel @ hn_vec)
            if agent_speed <= speed + 0.5:
                continue
            kept.append(v)
        return kept

    def _try_t0_forward_repair(
        self,
        memo: Dict[bytes, tuple],
        corrected: np.ndarray,
        violations: List[Dict],
        anchor: np.ndarray,
        kwargs: Dict,
        checks: int,
    ) -> Tuple[np.ndarray, List[Dict], int, bool]:
        """Try T=1 repairs for forward-difference T=0 findings.

        The anchor itself never moves.  A heading or swept-clearance
        predicate at T=0 depends on the 0 -> 1 segment, so editing T=1
        is a legal repair attempt.
        """
        t0 = [
            v
            for v in violations
            if int(v.get("time", -1)) == 0
            and v.get("type", "violation") != "warning"
            and v.get("rule") != "late_signal"
            and self._is_forward_difference_finding(v)
        ]
        if not t0:
            return corrected, violations, checks, False
        self._anchor_stats["t0_forward_attempted"] = True
        candidate = corrected.copy()
        for finding in t0:
            shifted = dict(finding)
            shifted["time"] = 1
            candidate, _ = self._apply_correction(candidate, shifted, **kwargs)
            candidate[0] = anchor
        checks += 1
        is_safe, new_violations = self._do_check(memo, candidate, **kwargs)
        return candidate, new_violations, checks, is_safe

    def _constraint_hint_holdback(
        self, t: int, trajectory: Optional[np.ndarray] = None
    ) -> bool:
        """True when an upper X bound actually requires holding back.

        `constraint_x_bounds(t, -inf, hi)` means ego must stay at or
        behind `hi` (an ahead threat). If the plan is already behind
        `hi`, the bound is satisfied and is not a holdback.
        """
        constraints = getattr(self, "_damping_constraints", {}) or {}
        ego_x_cm = (
            float(trajectory[t, 0]) * 100.0
            if trajectory is not None
            else None
        )

        def _behind(hi: float) -> bool:
            return ego_x_cm is None or hi < ego_x_cm - 1.0

        for entry in constraints.get("x_bounds", []) or []:
            try:
                et, lo, hi = int(entry[0]), float(entry[1]), float(entry[2])
            except (IndexError, TypeError, ValueError):
                continue
            if (
                et == t
                and lo <= -_OPEN_CM
                and hi < _OPEN_CM
                and _behind(hi)
            ):
                return True
        for entry in constraints.get("x_bounds_range", []) or []:
            try:
                t0, t1 = int(entry[0]), int(entry[1])
                lo, hi = float(entry[2]), float(entry[3])
            except (IndexError, TypeError, ValueError):
                continue
            if (
                t0 <= t <= t1
                and lo <= -_OPEN_CM
                and hi < _OPEN_CM
                and _behind(hi)
            ):
                return True
        return False

    def _constraint_x_lower_targets(self, t: int):
        """Lower-only X bounds at t (ego must be at least this far ahead)."""
        constraints = getattr(self, "_damping_constraints", {}) or {}
        targets = []
        for entry in constraints.get("x_bounds", []) or []:
            try:
                et, lo, hi = int(entry[0]), float(entry[1]), float(entry[2])
            except (IndexError, TypeError, ValueError):
                continue
            if et == t and lo > -_OPEN_CM and hi >= _OPEN_CM:
                targets.append(lo / 100.0)
        for entry in constraints.get("x_bounds_range", []) or []:
            try:
                t0, t1 = int(entry[0]), int(entry[1])
                lo, hi = float(entry[2]), float(entry[3])
            except (IndexError, TypeError, ValueError):
                continue
            if t0 <= t <= t1 and lo > -_OPEN_CM and hi >= _OPEN_CM:
                targets.append(lo / 100.0)
        return targets

    def _constraint_y_targets(self, t: int):
        """One-sided Y targets (kind, y_m) emitted by ASP at t.

        kind is 'lower' (ego y must be >= y_m) or 'upper' (<= y_m).
        """
        constraints = getattr(self, "_damping_constraints", {}) or {}
        targets = []
        for entry in constraints.get("y_bounds", []) or []:
            try:
                et, lo, hi = int(entry[0]), float(entry[1]), float(entry[2])
            except (IndexError, TypeError, ValueError):
                continue
            if et != t:
                continue
            if lo <= -_OPEN_CM and hi < _OPEN_CM:
                targets.append(("upper", hi / 100.0))
            elif hi >= _OPEN_CM and lo > -_OPEN_CM:
                targets.append(("lower", lo / 100.0))
        for entry in constraints.get("y_bounds_range", []) or []:
            try:
                t0, t1 = int(entry[0]), int(entry[1])
                lo, hi = float(entry[2]), float(entry[3])
            except (IndexError, TypeError, ValueError):
                continue
            if not (t0 <= t <= t1):
                continue
            if lo <= -_OPEN_CM and hi < _OPEN_CM:
                targets.append(("upper", hi / 100.0))
            elif hi >= _OPEN_CM and lo > -_OPEN_CM:
                targets.append(("lower", lo / 100.0))
        return targets

    def _constraint_hint_side(self, t: int) -> int:
        """Return +1/-1 when ASP emitted a one-sided Y corridor at t.

        +1 means ego must stay above the threat (shift +y), -1 below.
        Conflicting one-sided bounds cancel to 0 (boxed-in corridor).
        """
        targets = self._constraint_y_targets(t)
        sides = {
            (1 if kind == "lower" else -1) for kind, _ in targets
        }
        return sides.pop() if len(sides) == 1 else 0

    @staticmethod
    def _min_clearance_from(trajectory, other_vehicles, start: int):
        """Minimum ego/agent distance for timesteps >= start (or None)."""
        if not other_vehicles:
            return None
        best = None
        for agent in other_vehicles:
            try:
                arr = np.asarray(agent, dtype=float)
            except (TypeError, ValueError):
                continue
            if arr.ndim != 2 or arr.shape[1] != 2:
                continue
            n = min(len(trajectory), len(arr))
            if n <= start:
                continue
            dist = float(
                np.min(
                    np.linalg.norm(
                        trajectory[start:n] - arr[start:n], axis=1
                    )
                )
            )
            best = dist if best is None else min(best, dist)
        return best

    def _correct_collision(
        self, trajectory: np.ndarray, t: int, **kwargs
    ) -> Tuple[np.ndarray, str]:
        """Correct collision avoidance violation.

        Preferred order (ASP-bound aware):

        1. One-sided upper X bound (ahead threat) -> hold short
           (`constraint_x_bounds`), matching the solver's hold-back.
        2. One-sided Y corridor -> lateral shift toward the open side
           (`constraint_y_bounds`), never blindly +y.
        3. No emitted hint -> pick +/- by measured clearance against
           the tracked agents; fall back to the legacy +shift.

        Tail translation keeps every downstream segment shape, so only
        the t-1 -> t entry segment changes (P-16).
        """
        shift = abs(float(self.params["lateral_shift_m"]))
        max_shift = abs(float(self.params.get("max_collision_shift_m", 6.0)))
        start = max(1, int(t))
        violation = getattr(self, "_current_violation", {}) or {}
        if (
            self.params.get("lateral_clearance_hold_enabled", False)
            and str(violation.get("rule", "")) == "lateral_clearance"
            and int(t) >= 1
        ):
            corrected, _ = _hold_from(trajectory, start)
            return corrected, "lateral_clearance_hold"
        source = str(violation.get("source", ""))
        # Interstep findings have no ASP bounds of their own (they are
        # added after the solve); use the distance-based repair.
        use_hints = source != "interstep"
        if use_hints and self._constraint_hint_holdback(t, trajectory):
            corrected, _ = _hold_from(trajectory, start)
            return corrected, "collision_hold_back"
        x_targets = []
        if use_hints:
            x_targets = [
                target
                for target in self._constraint_x_lower_targets(t)
                if float(trajectory[t, 0]) < target - 1e-9
            ]
        if x_targets:
            # A behind threat with ego ahead: ASP asks ego to open a
            # forward gap (`constraint_x_bounds(X2+Min, +inf)`). Move
            # the tail forward rigidly; scaling the tail would explode
            # on a curved lane.
            needed = max(x_targets) - float(trajectory[t, 0])
            signed = min(max_shift, needed)
            trajectory[start:, 0] += signed
            return trajectory, f"longitudinal_shift_{signed:g}m"
        targets = self._constraint_y_targets(t) if use_hints else []
        current_y = float(trajectory[t, 1])
        needed = None
        for kind, target in targets:
            if kind == "lower" and current_y < target - 1e-9:
                delta = target - current_y
            elif kind == "upper" and current_y > target + 1e-9:
                delta = target - current_y
            else:
                continue
            if needed is None or abs(delta) < abs(needed):
                needed = delta
        if needed is not None:
            # Move exactly to the emitted one-sided bound (capped) so
            # the lane corridor and the clearance bound can both hold.
            signed = max(-max_shift, min(max_shift, needed))
            trajectory[start:, 1] += signed
            return trajectory, f"lateral_shift_{signed:g}m"
        side = (
            self._constraint_hint_side(t)
            if use_hints and not targets
            else 0
        )
        if side == 0:
            agents = kwargs.get("other_vehicles") or []
            base_clear = self._min_clearance_from(trajectory, agents, start)
            if base_clear is not None:
                best_clear = base_clear
                best_side = 0
                for candidate_side in (1, -1):
                    candidate = trajectory.copy()
                    candidate[start:, 1] += candidate_side * shift
                    clear = self._min_clearance_from(
                        candidate, agents, start
                    )
                    if clear is not None and clear > best_clear + 1e-9:
                        best_clear = clear
                        best_side = candidate_side
                side = best_side
        if side != 0:
            signed = side * shift
            trajectory[start:, 1] += signed
            return trajectory, f"lateral_shift_{signed:g}m"
        if self._frenet_active() and self.params.get(
            "frenet_collision_enabled", True
        ):
            if self._frenet_transform_tail(
                trajectory, start, kwargs, d_shift=shift
            ):
                return trajectory, f"frenet_lateral_shift_{shift:g}m"
        trajectory[start:, 1] += shift
        return trajectory, f"lateral_shift_{shift:g}m"

    def _frenet_reference(self, trajectory: np.ndarray, kwargs: Dict):
        """Return the origin-lane polyline for Frenet repair (S36)."""
        indexer = getattr(self.checker, "lane_index_for", None)
        if not callable(indexer):
            return None
        try:
            index = indexer(kwargs.get("map_data"))
        except Exception:
            return None
        if index is None:
            return None
        try:
            reference = index.reference_polyline(trajectory[0])
        except (AttributeError, TypeError, ValueError):
            return None
        if reference is None:
            return None
        return reference[1]

    def _frenet_active(self) -> bool:
        """True while the opt-in Frenet budget is active (S36)."""
        return bool(self.params.get("frenet_repair_enabled", False)) and not getattr(
            self, "_frenet_disabled", False
        )

    def _frenet_transform_tail(
        self,
        trajectory: np.ndarray,
        t: int,
        kwargs: Dict,
        scale: Optional[float] = None,
        d_shift: Optional[float] = None,
        project_d: bool = False,
    ) -> bool:
        """Apply a curvilinear tail transform; False when unavailable."""
        polyline = self._frenet_reference(trajectory, kwargs)
        if polyline is None:
            return False
        if t <= 0:
            if project_d:
                s, d0, _ = LaneIndex.cartesian_to_frenet(
                    trajectory[0:1], polyline
                )
                damp = float(
                    self.params.get("frenet_lane_damping", 1.0)
                )
                trajectory[0] = LaneIndex.frenet_to_cartesian(
                    s, d0 * (1.0 - damp), polyline
                )[0]
                return True
            return False
        pts = trajectory[t:].copy()
        s, d, _ = LaneIndex.cartesian_to_frenet(pts, polyline)
        if scale is not None:
            base_s, _, _ = LaneIndex.cartesian_to_frenet(
                trajectory[t - 1:t], polyline
            )
            s = base_s[0] + (s - base_s[0]) * float(scale)
        if d_shift is not None:
            d = d + float(d_shift)
        if project_d:
            damp = float(self.params.get("frenet_lane_damping", 1.0))
            d = d * (1.0 - damp)
        trajectory[t:] = LaneIndex.frenet_to_cartesian(s, d, polyline)
        return True

    def _correct_lane_change_abort(
        self, trajectory: np.ndarray, t: int, **kwargs
    ) -> Tuple[np.ndarray, str]:
        """Abort a lane change back toward the origin lane (S36).

        The origin lane is the lane nearest ego at T=0. The whole tail
        is shifted along the dominant lateral axis so the violation
        timestep lands back on that centerline. Curved-lane handling is
        Phase 3 (`frenet_repair_enabled`); this is the Cartesian
        fallback used by the Phase 2 strategy.
        """
        pivot = max(1, int(t))
        map_data = kwargs.get("map_data") or {}
        target = None
        tangent = (1.0, 0.0)
        indexer = getattr(self.checker, "lane_index_for", None)
        if callable(indexer):
            try:
                index = indexer(map_data)
            except Exception:
                index = None
            if index is not None:
                nearest = index.nearest_centerline_point(trajectory[0])
                if nearest is not None:
                    target = (nearest[0], nearest[1])
                    tangent = (nearest[5], nearest[6])
        if target is None:
            target = (
                float(trajectory[0, 0]),
                self._resolve_lane_center(trajectory, 0, **kwargs),
            )
        dx = float(target[0]) - float(trajectory[pivot, 0])
        dy = float(target[1]) - float(trajectory[pivot, 1])
        tx, ty = tangent
        lateral = dx * (-ty) + dy * tx
        trajectory[pivot:, 0] += lateral * (-ty)
        trajectory[pivot:, 1] += lateral * tx
        return trajectory, "abort_lane_change_to_origin_lane"

    def _correct_lane_keeping(
        self, trajectory: np.ndarray, t: int, **kwargs
    ) -> Tuple[np.ndarray, str]:
        """Correct lane keeping violation.

        Strategy: Project to the nearest map lane center (config
        fallback when no map lane matches).

        Args:
            trajectory: Current trajectory
            t: Violation timestep

        Returns:
            Tuple of (corrected_trajectory, correction_type)
        """
        pivot = max(1, int(t))
        if self._frenet_active() and self.params.get(
            "frenet_lane_enabled", True
        ):
            if self._frenet_transform_tail(
                trajectory, pivot, kwargs, project_d=True
            ):
                return trajectory, "frenet_project_to_lane_center"
        lane_center = self._resolve_lane_center(trajectory, pivot, **kwargs)
        # T=0 is the anchored ego pose.  A start-state lane violation can
        # only be changed through the first future segment, so bias the
        # tail from T=1 instead of teleporting the anchor.
        trajectory[pivot:, 1] += lane_center - trajectory[pivot, 1]
        return trajectory, "project_to_lane_center"

    def _correct_safe_following(
        self, trajectory: np.ndarray, t: int, **kwargs
    ) -> Tuple[np.ndarray, str]:
        """Correct safe following distance violation.

        Strategy: Reduce speed by 30% to increase following distance.

        Args:
            trajectory: Current trajectory
            t: Violation timestep

        Returns:
            Tuple of (corrected_trajectory, correction_type)
        """
        if t == 0:
            return trajectory, "no_change"

        scale = float(self.params["follow_scale"])
        if self._frenet_active() and self.params.get(
            "frenet_longitudinal_enabled", True
        ):
            if self._frenet_transform_tail(
                trajectory, t, kwargs, scale=scale
            ):
                return trajectory, "frenet_velocity_reduction_30pct"
        base_x = trajectory[t - 1, 0]
        base_y = trajectory[t - 1, 1]
        for t2 in range(t, len(trajectory)):
            trajectory[t2, 0] = base_x + (trajectory[t2, 0] - base_x) * scale
            trajectory[t2, 1] = base_y + (trajectory[t2, 1] - base_y) * scale

        return trajectory, "velocity_reduction_30pct"

    def _hold_position(
        self, trajectory: np.ndarray, t: int, **kwargs
    ) -> Tuple[np.ndarray, str]:
        """Stop-and-hold: zero velocity at t and freeze the tail.

        Used for all signal, yield, right-of-way, emergency and
        maneuver-suppression findings. Freezing the tail (instead of
        only pinning t) avoids manufacturing a new acceleration spike
        at t+1 that would ping-pong with comfort rules.

        At t<=0 the anchor itself cannot move.  Hold from T=1 instead:
        that changes the 0 -> 1 segment and can legally clear a
        forward-difference finding (e.g. heading or swept clearance)
        without teleporting the current pose.
        """
        return _hold_from(trajectory, max(1, int(t)))

    def _smooth_point(
        self, trajectory: np.ndarray, t: int, **kwargs
    ) -> Tuple[np.ndarray, str]:
        """Gently pull a point 25% toward its neighbors' midpoint.

        Used for comfort/quality findings (R12.x, R7.5).
        """
        n = len(trajectory)
        dampen = float(self.params["smooth_edge_dampen"])
        blend = float(self.params["smooth_blend"])
        if n < 3 or t <= 0 or t >= n - 1:
            if t > 0:
                dx = trajectory[t, 0] - trajectory[t - 1, 0]
                dy = trajectory[t, 1] - trajectory[t - 1, 1]
                trajectory[t, 0] = trajectory[t - 1, 0] + dx * dampen
                trajectory[t, 1] = trajectory[t - 1, 1] + dy * dampen
            return trajectory, "smooth_edge_dampen"
        mid_x = (trajectory[t - 1, 0] + trajectory[t + 1, 0]) / 2.0
        mid_y = (trajectory[t - 1, 1] + trajectory[t + 1, 1]) / 2.0
        trajectory[t, 0] += (mid_x - trajectory[t, 0]) * blend
        trajectory[t, 1] += (mid_y - trajectory[t, 1]) * blend
        return trajectory, "smooth_midpoint_blend"

    def _accelerate_point(
        self, trajectory: np.ndarray, t: int, **kwargs
    ) -> Tuple[np.ndarray, str]:
        """Raise speed toward the posted minimum (R1.4).

        Targeted tail stretch: scale the tail from t onward so the
        slowest downstream segment reaches the strictest applicable
        min_speed_limit (mirrors _resolve_speed_target). A blind fixed
        boost overshoots the speed cap on healthy segments and
        ping-pongs against the scale-down strategy (T-8). From a
        near-stop (min segment < 0.5 m/s) the ratio is unbounded, so
        fall back to one gentle fixed boost per visit.
        """
        if t == 0:
            return trajectory, "no_change"
        segs = [
            float(np.linalg.norm(trajectory[k] - trajectory[k - 1]))
            for k in range(t, len(trajectory))
        ]
        if not segs:
            return trajectory, "no_change"
        cur_min = min(segs)
        if cur_min < 0.5:
            boost = float(self.params["min_speed_boost"])
        else:
            target = self._resolve_min_target(**kwargs)
            if target <= cur_min:
                return trajectory, "min_target_met"
            boost = min(target / cur_min, float(self.params["min_speed_boost"]) * 4)
        base_x, base_y = trajectory[t - 1, 0], trajectory[t - 1, 1]
        for t2 in range(t, len(trajectory)):
            trajectory[t2, 0] = base_x + (trajectory[t2, 0] - base_x) * boost
            trajectory[t2, 1] = base_y + (trajectory[t2, 1] - base_y) * boost
        return trajectory, "velocity_boost_10pct"

    def _resolve_min_target(self, **kwargs) -> float:
        """Resolve the applicable minimum speed in m/s.

        Strictest (max) map min_speed_limit; 0.0 when none is mapped
        (callers then fall back to a gentle fixed boost).
        """
        best = 0.0
        map_data = kwargs.get("map_data") or {}
        for lim in (map_data.get("min_speed_limit") or {}).values():
            try:
                best = max(best, float(lim))
            except (TypeError, ValueError):
                continue
        return best


class CorrectorQP:
    """ASP-constrained corrector (P4): solver bounds + continuous repair.

    Check with constraints -> projected-gradient solve -> symbolic
    re-validation, instead of the heuristic per-rule fixpoint. Falls
    back to TrajectoryCorrector (same on_failure contract) when the
    constrained solve cannot clear the violations.

    Attributes:
        checker: TrajectoryChecker instance (must support
            check(include_constraints=True) from P1).
        optimizer: ConstraintOptimizer instance.
        max_rounds: solve + re-validate rounds before fallback.
        on_failure: 'raise' or 'brake' (mirrors TrajectoryCorrector).
    """

    def __init__(
        self,
        checker,
        optimizer=None,
        optimizer_params: Optional[Dict] = None,
        max_rounds: int = 3,
        on_failure: str = "raise",
        heuristic_fallback: bool = True,
        bounds: str = "full",
        revalidate: bool = True,
        record_trace: bool = False,
        early_gate_enabled: bool = True,
        off_road_ratio: float = 1.0,
        boxed_in_tol_cm: float = 1.0,
        heuristic_params: Optional[Dict] = None,
        frenet_repair_enabled: bool = True,
        frenet_lane_damping: float = 1.0,
        frenet_max_rounds: int = 2,
        lateral_clearance_hold_enabled: bool = False,
    ):
        """Initialize the QP corrector.

        Args:
            checker: Initialized TrajectoryChecker instance.
            optimizer: ConstraintOptimizer (built from optimizer_params
                when omitted).
            optimizer_params: Per-solve knobs (lr, steps, tol_cm,
                lane_pull); also forwarded per correct() call.
            max_rounds: Maximum solve + re-validate rounds.
            on_failure: 'raise' (RuntimeError) or 'brake' (heuristic
                corrector's flagged emergency hold).
            heuristic_fallback: If True (default), delegate to
                TrajectoryCorrector when the constrained solve fails;
                if False, apply on_failure directly (raise, or hold
                from the earliest remaining violation).
            bounds: Bound-family ablation switch (P6): 'full' (all
                emitted bounds), 'caps' (v_max/v_min/a_max only),
                'boxes' (x_bounds/y_bounds/x_bounds_range/
                y_bounds_range/lane_center only). Pure Python
                filtering of the constraints dict -- no .lp changes --
                so subset runs stay comparable.
            revalidate: If True (default), re-check after every solve
                and re-derive bounds for the next round. If False,
                return the first solved trajectory without a symbolic
                re-check; this is the A4 no-revalidation ablation only,
                never a production mode.
            record_trace: S34 Phase 0: record per-round trace entries
                in `last_trace`; heuristic-fallback entries are merged
                into the same timeline tagged `phase='fallback'`. Off
                by default; timing calls are guarded.
            early_gate_enabled: S34 Phase 1: when the initial emitted
                bounds prove local infeasibility (reverse required,
                lateral closed, off-road start), skip solve rounds and
                the heuristic fallback and apply `on_failure` directly.
                False reproduces S33 behavior.
            off_road_ratio: `d_min / width_nearest` threshold for the
                off-road-start condition (calibrated 1.0x knee: fixed
                scenes sit <= 0.09, the off-road give-up at 1.14).
            boxed_in_tol_cm: tolerance for empty/narrow lateral
                intervals in the gate (default 1 cm).
            heuristic_params: S35: params forwarded to the heuristic
                fallback (e.g. convergence damping). Defaults to the
                built-in TrajectoryCorrector defaults.
            frenet_repair_enabled: S36: post-project solved candidates
                onto the origin-lane Frenet corridor for the first
                `frenet_max_rounds` rounds. Defaults off.
            frenet_lane_damping: fraction of d removed (1.0 = center).
            frenet_max_rounds: rounds that apply the Frenet projection.
            lateral_clearance_hold_enabled: Opt-in safety policy
                (default False): an actionable lateral_clearance
                finding at time >= 1 prefers a longitudinal hold from
                the earliest relevant timestep instead of a lateral
                shift that keeps speed high. Also propagated to the
                heuristic fallback parameters.

        Raises:
            TypeError: If checker is not checker-like.
            ValueError: If on_failure is neither 'raise' nor 'brake',
                or bounds is not a known family.
        """
        if not _is_checker_like(checker):
            raise TypeError("checker must be a TrajectoryChecker instance")
        if on_failure not in ("raise", "brake"):
            raise ValueError("on_failure must be 'raise' or 'brake'")
        if bounds not in ("full", "caps", "boxes"):
            raise ValueError("bounds must be 'full', 'caps' or 'boxes'")
        self.checker = checker
        self.optimizer = optimizer or ConstraintOptimizer(params=optimizer_params)
        self.optimizer_params = optimizer_params or {}
        self.max_rounds = max(1, int(max_rounds))
        self.on_failure = on_failure
        self.heuristic_fallback = heuristic_fallback
        self.bounds = bounds
        self.revalidate = bool(revalidate)
        self.last_stats: Dict = {}
        self.record_trace = bool(record_trace)
        self.last_trace: List[Dict] = []
        self.gate_params = {
            "early_gate_enabled": bool(early_gate_enabled),
            "off_road_ratio": float(off_road_ratio),
            "boxed_in_tol_cm": float(boxed_in_tol_cm),
        }
        self.heuristic_params = dict(heuristic_params or {})
        self.lateral_clearance_hold_enabled = bool(
            lateral_clearance_hold_enabled
        ) or bool(
            self.heuristic_params.get("lateral_clearance_hold_enabled", False)
        )
        if self.lateral_clearance_hold_enabled:
            self.heuristic_params["lateral_clearance_hold_enabled"] = True
        self.frenet_repair_enabled = bool(frenet_repair_enabled) and bool(
            revalidate
        )
        self.frenet_lane_damping = float(frenet_lane_damping)
        self.frenet_max_rounds = max(1, int(frenet_max_rounds))

    @staticmethod
    def _filter_bounds(constraints: Dict[str, list], bounds: str) -> Dict[str, list]:
        """Keep one bound family for ablation (P6).

        'caps' (limit-type: v_max/v_min/a_max) vs 'boxes'
        (region-type: x_bounds/y_bounds/x_bounds_range/
        y_bounds_range/lane_center). 'full' returns the dict unchanged.
        """
        if bounds == "full":
            return constraints
        keep = {
            "caps": {"v_max", "v_min", "a_max"},
            "boxes": {
                "x_bounds",
                "y_bounds",
                "x_bounds_range",
                "y_bounds_range",
                "lane_center",
            },
        }[bounds]
        return {k: (v if k in keep else []) for k, v in constraints.items()}

    def _frenet_project_candidate(self, trajectory, origin, kwargs):
        """Project solved points to the origin-lane corridor (S36)."""
        if not self.frenet_repair_enabled:
            return trajectory
        indexer = getattr(self.checker, "lane_index_for", None)
        if not callable(indexer):
            return trajectory
        try:
            index = indexer(kwargs.get("map_data"))
        except Exception:
            return trajectory
        if index is None:
            return trajectory
        try:
            reference = index.reference_polyline(origin[0])
        except (AttributeError, TypeError, ValueError):
            return trajectory
        if reference is None:
            return trajectory
        polyline = reference[1]
        corrected = np.array(trajectory, dtype=float, copy=True)
        s, d, _ = LaneIndex.cartesian_to_frenet(corrected[1:], polyline)
        d = d * (1.0 - self.frenet_lane_damping)
        corrected[1:] = LaneIndex.frenet_to_cartesian(s, d, polyline)
        return corrected

    def _lateral_clearance_hold_result(
        self,
        orig: np.ndarray,
        hold_t: int,
        initial_check: tuple,
        t_start: float,
        rounds: int,
        info: Dict,
        memo: Dict[bytes, tuple],
        check_kwargs: Dict,
        kwargs: Dict,
    ):
        """Hold from the earliest lateral_clearance time (opt-in policy).

        The held candidate is re-validated before acceptance; if other
        actionable non-lateral findings remain, the policy-enabled
        heuristic completes the repair and a moving tail is re-held so
        QP never returns a lateral-only high-speed candidate.
        """
        n = len(orig)
        ht = max(1, min(int(hold_t), max(1, n - 1)))
        held, _ = _hold_from(np.array(orig, dtype=float, copy=True), ht)
        entry = {
            "rule": "lateral_clearance",
            "timestep": int(ht),
            "correction_type": "lateral_clearance_hold",
            "original_value": orig[min(ht, n - 1)].tolist(),
            "corrected_value": held[min(ht, n - 1)].tolist(),
        }
        result = _check_cached(self, memo, held, **check_kwargs)
        if len(result) == 3:
            _, held_violations, _ = result
        else:
            _, held_violations = result
        remaining = [
            v
            for v in held_violations
            if _is_actionable_finding(v)
            and str(v.get("rule", "")) != "lateral_clearance"
        ]
        if not remaining:
            self._qp_record(
                t_start, rounds, info or {"status": "lateral_clearance_hold"}
            )
            return held, [entry]
        if self.heuristic_fallback or self.on_failure == "brake":
            heur = TrajectoryCorrector(
                self.checker,
                on_failure=self.on_failure,
                record_trace=self.record_trace,
                params=self.heuristic_params,
            )
            try:
                fixed, entries = heur.correct(
                    orig, prechecked=initial_check, **kwargs
                )
            finally:
                self._merge_fallback_trace(heur)
                self.last_stats = {
                    "fallback": dict(getattr(heur, "last_stats", {}))
                }
            fixed_arr = np.asarray(fixed, dtype=float)
            if len(fixed_arr) > ht:
                tail = np.diff(fixed_arr[ht - 1:], axis=0)
                if len(tail) and float(
                    np.max(np.linalg.norm(tail, axis=1))
                ) > 1e-6:
                    before = fixed_arr[ht].copy()
                    fixed_arr, _ = _hold_from(fixed_arr.copy(), ht)
                    fixed = fixed_arr
                    entries = list(entries) + [
                        {
                            "rule": "lateral_clearance",
                            "timestep": int(ht),
                            "correction_type": "lateral_clearance_hold",
                            "original_value": before.tolist(),
                            "corrected_value": fixed_arr[ht].tolist(),
                        }
                    ]
            fallback_stats = dict(getattr(heur, "last_stats", {}))
            self._qp_record(
                t_start,
                rounds,
                info or {"status": "lateral_clearance_hold"},
                fallback_stats=fallback_stats,
            )
            return fixed, entries
        raise RuntimeError(
            "CorrectorQP lateral_clearance hold policy left non-lateral "
            "actionable findings"
        )

    def correct(
        self,
        trajectory: np.ndarray,
        prechecked=None,
        **kwargs,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """Correct via constrained optimization with re-validation.

        Args:
            trajectory: Invalid trajectory, shape (T, 2).
            prechecked: Opt-in precomputed constrained check() result
                (is_safe, violations, constraints) for this exact
                trajectory/context; omitted runs the initial check.
            **kwargs: Arguments for TrajectoryChecker.check()
                (include_constraints is managed internally and never
                forwarded, so the heuristic fallback always sees the
                legacy 2-tuple contract).

        Returns:
            Tuple of (corrected_trajectory, applied_corrections) in
            the same 5-key schema as TrajectoryCorrector.correct.

        Raises:
            RuntimeError: If the solve fails and on_failure='raise'.
        """
        if prechecked is None:
            prechecked = kwargs.pop("initial_result", None)
        else:
            kwargs.pop("initial_result", None)
        prechecked = _normalize_prechecked(prechecked)
        kwargs.pop("include_constraints", None)
        kwargs.pop("include_internal", None)
        orig = np.asarray(trajectory, dtype=float)
        # S32: identical quantized solves/inputs are re-checked from the
        # per-call memo instead of re-grounding the whole catalog.
        check_kwargs = dict(kwargs)
        check_kwargs["include_constraints"] = True
        memo: Dict[bytes, tuple] = {}
        self._memo_hits = 0
        if prechecked is not None:
            _seed_qp_prechecked_memo(memo, orig, prechecked, check_kwargs)
        if self.record_trace:
            self.last_trace = []

        t_start = time.perf_counter()
        is_safe, violations, constraints = _check_cached(
            self, memo, orig, **check_kwargs
        )
        initial_check = _copy_check_result((is_safe, violations, constraints))
        if is_safe:
            self._qp_record(t_start, 0, None)
            return orig.copy(), []
        if not [v for v in violations if _is_actionable_finding(v)]:
            # Only state/hazard/warning observations: the plan cannot
            # change them, so do not run solve rounds or fall back to
            # the emergency hold.
            self._qp_record(t_start, 0, None)
            return orig.copy(), TrajectoryCorrector._advisory_entries(
                violations, orig
            )
        # Fail-safe timeout: skip solve rounds and apply on_failure
        # directly (never multiply the timeout by max_rounds).
        if any(v["rule"] == SOLVER_TIMEOUT_RULE for v in violations):
            self._qp_record(t_start, 0, None, SOLVER_TIMEOUT_RULE)
            return self._timeout_via_heuristic(orig, violations)
        if self.lateral_clearance_hold_enabled:
            hold_t = _lateral_clearance_hold_time(violations)
            if hold_t is not None:
                return self._lateral_clearance_hold_result(
                    orig,
                    hold_t,
                    initial_check,
                    t_start,
                    0,
                    {},
                    memo,
                    check_kwargs,
                    kwargs,
                )
        constraints = self._filter_bounds(constraints, self.bounds)
        # S34 Phase 1: skip solve rounds + fallback when the emitted
        # bounds prove local infeasibility. The family filter is applied
        # first so the caps/boxes ablations keep their behavior.
        gate_info = early_gate_decision(
            self.checker,
            orig,
            violations,
            constraints,
            self.gate_params,
            map_data=kwargs.get("map_data"),
        )
        self._trace_gate(gate_info)
        if gate_info.get("triggered") and gate_info.get("pattern") == "off_road_start":
            probe = _project_tail_to_lane(self.checker, orig, kwargs)
            if probe is not None:
                _, probe_violations, _ = _check_cached(
                    self, memo, probe, **check_kwargs
                )
                if not any(
                    _is_actionable_finding(v) for v in probe_violations
                ):
                    entry = {
                        "rule": "lane_keeping",
                        "timestep": 1,
                        "correction_type": "project_tail_to_lane_probe",
                        "original_value": orig[1].tolist(),
                        "corrected_value": probe[1].tolist(),
                    }
                    gate_info["probe_accepted"] = True
                    self._qp_record(
                        t_start, 0, {"status": "off_road_probe"}
                    )
                    return probe, [entry]
        if gate_info.get("triggered") and not gate_info.get("probe_accepted"):
            hard = [
                v
                for v in violations
                if v.get("type", "violation") != "warning"
                and v["rule"] != "late_signal"
            ]
            self._qp_record(t_start, 0, None, "early_gate")
            return _gate_terminal(orig, hard, self.on_failure)

        current = orig.copy()
        rounds = 0
        last_info: Dict = {}
        # P-23 increment 2: accumulate bounds across rounds. Replacing
        # the constraint set each round let a later round undo an
        # earlier fix (the solved plan moved back toward the original
        # and re-violated round 1's rule) -- the measured whack-a-mole.
        # Merging is sound: the optimizer's indexing keeps the tightest
        # box / minimum cap per timestep, so accumulation only tightens.
        accum = dict(constraints)
        for rounds in range(1, self.max_rounds + 1):
            t_solve = time.perf_counter() if self.record_trace else 0.0
            solved, info = self.optimizer.solve(
                current, accum, params=self.optimizer_params
            )
            solve_ms = (
                (time.perf_counter() - t_solve) * 1000.0
                if self.record_trace
                else 0.0
            )
            if rounds <= self.frenet_max_rounds:
                solved = self._frenet_project_candidate(
                    solved, orig, kwargs
                )
            last_info = info
            if not self.revalidate:
                self._trace_qp_round(rounds, solve_ms, info, accum, 0.0, None)
                self._qp_record(t_start, rounds, info)
                return solved, self._qp_entries(orig, solved, violations, rounds, info)
            hits_before = self._memo_hits
            t_rev = time.perf_counter() if self.record_trace else 0.0
            ok, v2, c2 = _check_cached(self, memo, solved, **check_kwargs)
            revalidate_ms = (
                (time.perf_counter() - t_rev) * 1000.0
                if self.record_trace
                else 0.0
            )
            memo_hit = self._memo_hits > hits_before
            self._trace_qp_round(
                rounds, solve_ms, info, accum, revalidate_ms, v2, memo_hit
            )
            if ok or not [
                v for v in v2 if _is_actionable_finding(v)
            ]:
                self._qp_record(t_start, rounds, info)
                return solved, self._qp_entries(
                    orig, solved, violations, rounds, info
                )
            if any(v["rule"] == SOLVER_TIMEOUT_RULE for v in v2):
                self._qp_record(t_start, rounds, info, SOLVER_TIMEOUT_RULE)
                return self._timeout_via_heuristic(orig, v2)
            if self.lateral_clearance_hold_enabled:
                hold_t = _lateral_clearance_hold_time(v2)
                if hold_t is not None:
                    return self._lateral_clearance_hold_result(
                        orig,
                        hold_t,
                        initial_check,
                        t_start,
                        rounds,
                        info,
                        memo,
                        check_kwargs,
                        kwargs,
                    )
            current = solved
            accum = self._merge_constraints(accum, self._filter_bounds(c2, self.bounds))

        # Constrained solve could not clear the violations.
        if self.heuristic_fallback:
            heur = TrajectoryCorrector(
                self.checker,
                on_failure=self.on_failure,
                record_trace=self.record_trace,
                params=self.heuristic_params,
            )
            try:
                fixed, entries = heur.correct(
                    orig, prechecked=initial_check, **kwargs
                )
            finally:
                self._merge_fallback_trace(heur)
                self.last_stats = {
                    "fallback": dict(getattr(heur, "last_stats", {}))
                }
            fallback_stats = dict(getattr(heur, "last_stats", {}))
            attempt = {
                "rule": "qp_optimization",
                "timestep": int(min(v["time"] for v in violations)),
                "correction_type": (
                    f"qp_infeasible_{rounds}r_fallback_"
                    f"{last_info.get('status', 'unknown')}"
                ),
                "original_value": orig[
                    min(int(min(v["time"] for v in violations)), len(orig) - 1)
                ].tolist(),
                "corrected_value": fixed[
                    min(int(min(v["time"] for v in violations)), len(fixed) - 1)
                ].tolist(),
            }
            self._qp_record(t_start, rounds, last_info, fallback_stats=fallback_stats)
            return fixed, [attempt] + entries
        if self.on_failure == "brake":
            heur = TrajectoryCorrector(
                self.checker,
                on_failure="brake",
                record_trace=self.record_trace,
                params=self.heuristic_params,
            )
            try:
                fixed, entries = heur.correct(
                    orig, prechecked=initial_check, **kwargs
                )
            finally:
                self._merge_fallback_trace(heur)
                self.last_stats = {
                    "fallback": dict(getattr(heur, "last_stats", {}))
                }
            fallback_stats = dict(getattr(heur, "last_stats", {}))
            self._qp_record(
                t_start, rounds, last_info, fallback_stats=fallback_stats
            )
            return fixed, entries
        self._qp_record(t_start, rounds, last_info)
        raise RuntimeError(
            f"CorrectorQP failed after {rounds} constrained rounds "
            f"({last_info.get('status', 'unknown')})"
        )

    def _trace_gate(self, gate_info: Dict) -> None:
        """Append the early-gate decision to the trace (S34)."""
        if self.record_trace:
            self.last_trace.append(
                {"phase": "early_gate", "gate": gate_info, "final": False}
            )

    def _trace_qp_round(
        self,
        rounds: int,
        solve_ms: float,
        info: Dict,
        constraints: Dict[str, list],
        revalidate_ms: float,
        violations: Optional[List[Dict]],
        memo_hit: bool = False,
    ) -> None:
        """Append one QP round entry when tracing is enabled (S34)."""
        if not self.record_trace:
            return
        self.last_trace.append(
            {
                "phase": "qp_round",
                "round": int(rounds),
                "solve_ms": float(solve_ms),
                "status": info.get("status"),
                "constraint_counts": {
                    key: len(value) for key, value in constraints.items()
                },
                "revalidate_ms": float(revalidate_ms),
                "memo": bool(memo_hit),
                "profile": (
                    {}
                    if memo_hit
                    else copy.deepcopy(getattr(self.checker, "last_profile", {}))
                ),
                "residual_rules": (
                    [] if violations is None
                    else sorted(
                        {
                            v["rule"]
                            for v in violations
                            if v.get("type", "violation") != "warning"
                        }
                    )
                ),
                "final": False,
            }
        )

    def _merge_fallback_trace(self, heur: "TrajectoryCorrector") -> None:
        """Merge the heuristic fallback trace into one QP timeline (S34)."""
        if not self.record_trace:
            return
        for entry in getattr(heur, "last_trace", []):
            tagged = dict(entry)
            tagged["original_phase"] = entry.get("phase")
            tagged["phase"] = "fallback"
            self.last_trace.append(tagged)

    def _qp_record(
        self,
        t_start: float,
        rounds: int,
        info: Optional[Dict],
        status: Optional[str] = None,
        fallback_stats: Optional[Dict] = None,
    ) -> None:
        """Store additive per-call introspection (P-8/PR-3, S35)."""
        self.last_stats = {
            "rounds": int(rounds),
            "status": status or (info or {}).get("status"),
            "memo_hits": int(getattr(self, "_memo_hits", 0)),
            "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
            "fallback": dict(fallback_stats or {}),
        }

    def _timeout_via_heuristic(self, orig: np.ndarray, violations: List[Dict]):
        """Apply on_failure directly after a solver timeout."""
        terminal = TrajectoryCorrector(self.checker, on_failure=self.on_failure)
        return terminal._timeout_terminal(orig, violations)

    @staticmethod
    def _merge_constraints(
        old: Dict[str, list], new: Dict[str, list]
    ) -> Dict[str, list]:
        """Union two grouped constraint dicts (P-23 increment 2).

        Concatenates per-family entry lists; the optimizer's indexing
        keeps the tightest box / minimum cap per timestep, so the union
        only ever tightens. Entries are plain tuples, so no aliasing:
        the merged dict shares no mutable state with either input.
        """
        merged: Dict[str, list] = {}
        for key in set(old) | set(new):
            merged[key] = list(old.get(key, [])) + list(new.get(key, []))
        return merged

    @staticmethod
    def _qp_entries(
        orig: np.ndarray,
        solved: np.ndarray,
        violations: List[Dict],
        rounds: int,
        info: Dict,
    ) -> List[Dict]:
        """One applied entry per moved timestep (1 cm threshold)."""
        entries = []
        moved = [
            t
            for t in range(1, len(orig))
            if float(np.linalg.norm(solved[t] - orig[t])) > 0.01
        ]
        if not moved:
            moved = [int(min(v["time"] for v in violations))]
        for t in moved:
            t = max(1, min(int(t), len(orig) - 1))
            entries.append(
                {
                    "rule": "qp_optimization",
                    "timestep": t,
                    "correction_type": (
                        f"projected_gradient_{info.get('status', 'unknown')}"
                        f"_{rounds}r_{info.get('iterations', 0)}it"
                    ),
                    "original_value": orig[t].tolist(),
                    "corrected_value": solved[t].tolist(),
                }
            )
        return entries

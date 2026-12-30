"""ASP-based trajectory safety checker.

This module provides the TrajectoryChecker class that uses Clingo
to check trajectories against traffic rules.

Supports the full 67-rule ASP traffic rule catalog (R1.1-R15.4).
All coordinates are scaled by SCALE_FACTOR (100 = centimeters) internally.
Clingo only supports integer arithmetic; no floats or sqrt.
"""

import clingo
import copy
import hashlib
import json
import pickle
import re
import time
from collections import OrderedDict
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path

try:
    import clingo.ast as clingo_ast
except Exception:  # pragma: no cover - optional AST API fallback
    clingo_ast = None

try:
    from lane_index import LaneIndex
except ImportError:
    from src.lane_index import LaneIndex

try:
    from rule_slicer import RuleSlicer
except ImportError:
    from src.rule_slicer import RuleSlicer

# Scale factor for converting meters to integers for Clingo
# 100 means centimeter precision
SCALE_FACTOR = 100

# Finding name emitted when solve() exceeds the configured timeout.
# It is a sentinel, not a catalog rule: type "violation" makes the
# verdict unsafe so a timeout can never be reported as safe.
SOLVER_TIMEOUT_RULE = "solver_timeout"


class _FactBatcher:
    """Buffer fact strings into one Control.add() call (P-8/PR-3).

    Clingo parses every add() fragment separately: ~1500 one-line
    add() calls cost ~30 ms of re-parsing on a 20-agent scene, while
    one joined add() parses once. Builders keep calling .add() with
    the Control signature; check() flushes once before grounding.
    Fact-level semantics are unchanged (independent ground facts).
    """

    def __init__(self, ctrl, count_facts: bool = False) -> None:
        self._ctrl = ctrl
        self._buf = []
        # S34 profiling: count non-empty fact lines (diagnostic only).
        self._count_facts = bool(count_facts)
        self.count = 0

    def add(self, part, params, program: str) -> None:
        self._buf.append(program)
        if self._count_facts:
            self.count += sum(1 for line in program.splitlines() if line.strip())

    def flush(self) -> None:
        if self._buf:
            self._ctrl.add("base", [], "\n".join(self._buf))
            self._buf = []


class _FactCollector:
    """Collect fact strings without a Control (D7 static-fact cache)."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def add(self, part, params, program: str) -> None:
        self.lines.append(program)


def _stable_value(value: Any):
    """Recursively normalize cache inputs to a hashable value."""
    if isinstance(value, np.ndarray):
        return ("nd", value.shape, hashlib.sha1(value.tobytes()).hexdigest())
    if isinstance(value, dict):
        return tuple(sorted((str(k), _stable_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_stable_value(v) for v in value)
    return repr(value)


def _stable_hash(value: Any) -> str:
    """Content hash for cache keys (never use object identity)."""
    return hashlib.sha1(repr(_stable_value(value)).encode()).hexdigest()


class _Unfingerprintable(Exception):
    """Raised when an input cannot be safely content-fingerprinted."""


def _is_fingerprintable(value: Any) -> bool:
    """Iterative allowlist check for JSON/numpy-like cache inputs.

    Rejects custom objects and object-dtype arrays so pickling cannot
    run arbitrary reducers or fingerprint unstable object state.
    """
    scalar = (str, bytes, int, float, bool, type(None))
    stack = [value]
    while stack:
        x = stack.pop()
        if isinstance(x, scalar):
            continue
        if isinstance(x, dict):
            for k, v in x.items():
                if not isinstance(k, scalar):
                    return False
                stack.append(v)
            continue
        if isinstance(x, (list, tuple)):
            stack.extend(x)
            continue
        if isinstance(x, np.ndarray):
            if x.dtype.kind == "O":
                return False
            continue
        if isinstance(x, np.generic):
            if x.dtype.kind == "O":
                return False
            continue
        return False
    return True


def _fast_content_key(value: Any) -> str:
    """Fast safe content key for JSON/numpy inputs (raises on others).

    Pickle protocol 5 serializes builtins and numpy arrays in C; hashing
    the bytes detects in-place mutation of dicts, lists, and arrays.
    """
    if not _is_fingerprintable(value):
        raise _Unfingerprintable(type(value).__name__)
    try:
        payload = pickle.dumps(value, protocol=5)
    except Exception as exc:  # pragma: no cover - defensive fallback
        raise _Unfingerprintable(str(exc))
    return hashlib.sha1(payload).hexdigest()


def _content_key(value: Any) -> str:
    """Content key with fallback for non-JSON values (map/agent caches)."""
    try:
        return _fast_content_key(value)
    except _Unfingerprintable:
        return _stable_hash(value)


# S39: fast effective-fact signature extraction.  Generated facts are
# single-line ground facts whose arguments are integers or simple
# lowercase symbolic constants; only unusual tokens (e.g. a CARLA lane
# id containing '-') need Clingo's grounder to decide whether the fact
# survives.  Such lines are grounded in a tiny fallback Control.
_FACT_LINE_RE = re.compile(
    r"^\s*([a-z_][A-Za-z0-9_']*)\s*(?:\((.*)\))?\s*\.\s*$"
)
_SAFE_INT_RE = re.compile(r"^-?(0|[1-9][0-9]*)$")
_SAFE_IDENT_RE = re.compile(r"^[a-z][A-Za-z0-9_']*$")
_CLINGO_KEYWORDS = frozenset({"not"})


def _safe_fact_line_sig(line: str) -> Optional[str]:
    m = _FACT_LINE_RE.match(line)
    if not m:
        return None
    name = m.group(1)
    argstr = m.group(2)
    if argstr is None or not argstr.strip():
        args = []
    else:
        args = [a.strip() for a in argstr.split(",")]
    for arg in args:
        if not arg:
            return None
        if _SAFE_INT_RE.match(arg):
            continue
        if _SAFE_IDENT_RE.match(arg) and arg not in _CLINGO_KEYWORDS:
            continue
        return None
    return f"{name}/{len(args)}"


def _clingo_fact_sigs(text: str) -> set:
    ctrl = clingo.Control(["--warn=none"])
    ctrl.add("base", [], text)
    ctrl.ground([("base", [])])
    atoms = []
    ctrl.solve(on_model=lambda m: atoms.extend(m.symbols(atoms=True)))
    out = set()
    for atom in atoms:
        if atom.type == clingo.SymbolType.Function:
            out.add(f"{atom.name}/{len(atom.arguments)}")
    return out


_INTERNAL_RESULT_TYPES = frozenset({"ttc", "threat", "comfort", "future", "any"})


# Canonical timestep between consecutive trajectory waypoints, seconds
# (P-1). Every ASP speed/gap threshold below is derived for STEP_DT=1.0:
#   50 km/h cap     = 13.8889 m/s -> 1389 cm/step, squared = 1929321
#   2 s headway     = D/S < 2  <=>  D^2 < 4*S2 (R3.1)
#   TTC deciseconds = gap*10/closing_rate (1.0 s = 10 units)
# The real SparseDrive model emits 0.5 s waypoints over 3 s; its output
# MUST be resampled to STEP_DT before check() (see neural_planner and
# the T-5 golden test). Changing this constant requires re-deriving
# every threshold and is pinned by test_step_dt_contract.
STEP_DT = 1.0

# R11.3 ego_footprint(180) is 180 cm wide -> 90 cm half-extent.  Swept
# fixed-obstacle checks inflate the obstacle AABB by the same margin so
# they agree with the point-sampled ASP rule.
FIXED_OBSTACLE_FOOTPRINT_HALF_M = 0.9


class TrajectoryChecker:
    """ASP-based trajectory safety checker.

    Loads the 67-rule ASP traffic rule catalog and checks vehicle
    trajectories for violations across 15 rule categories.

    Attributes:
        rules_dir: Path to directory containing .lp rule files
        max_agent_range_m: Cull radius for tracked agents
    """

    def __init__(
        self,
        rules_dir: str = "rules",
        max_agent_range_m: float = 150.0,
        timeout_s: Optional[float] = None,
        profile: bool = False,
        fact_cache_enabled: bool = False,
        fact_cache_entries: int = 4,
        lane_change_abort_enabled: bool = False,
        interstep_check: bool = False,
        interstep_threshold_m: float = 2.0,
        interstep_samples: int = 12,
        result_cache_enabled: bool = True,
        result_cache_entries: int = 128,
    ):
        """Initialize the checker.

        Args:
            rules_dir: Path to directory containing .lp rule files
            max_agent_range_m: Cull radius for tracked agents (GAP-10).
                Agents farther than this from ego at T=0 are skipped
                so High-impact rules never ground distant VxT pairs.
            timeout_s: Optional wall-clock budget for solve() (not
                ground()). On timeout the check returns unsafe with a
                SOLVER_TIMEOUT_RULE sentinel so callers never treat a
                timed-out solve as safe. None (default) preserves the
                unbounded behavior and frozen artifacts.
            profile: S34 Phase 0: record per-check timing spans in
                `last_profile` (parse_load/build_facts/ground/solve/
                shown_scan, n_facts, n_shown). Off by default; all
                timing calls are guarded so the default path is
                unchanged.
            fact_cache_enabled: S36 Phase 1: split context facts into
                an invariant, content-keyed layer and an ego-delta
                layer. Off by default; the legacy monolithic builder
                remains the parity oracle.
            fact_cache_entries: LRU capacity for invariant contexts.
            lane_change_abort_enabled: S36 Phase 2: emit the ASP flag
                that enables the origin-lane abort corridor.
            result_cache_enabled: S39: cross-call exact-result LRU
                cache (disabled automatically when profile=True or
                when inputs cannot be safely fingerprinted).
            result_cache_entries: LRU capacity for exact results.

        Raises:
            FileNotFoundError: If rules_dir doesn't exist
            RuntimeError: If no .lp files found in rules_dir
        """
        self.rules_dir = Path(rules_dir)
        self.max_agent_range_m = max_agent_range_m
        self.timeout_s = timeout_s
        self.profile = bool(profile)
        self.last_profile: Dict = {}
        self.fact_cache_enabled = bool(fact_cache_enabled)
        self.fact_cache_entries = max(1, int(fact_cache_entries))
        self.lane_change_abort_enabled = bool(lane_change_abort_enabled)
        self.interstep_check = bool(interstep_check)
        self.interstep_threshold_m = max(0.0, float(interstep_threshold_m))
        self.interstep_samples = max(2, int(interstep_samples))
        self.result_cache_enabled = bool(result_cache_enabled)
        self.result_cache_entries = max(1, int(result_cache_entries))
        self._invariant_cache: Dict[str, str] = {}
        self._invariant_order: List[str] = []
        self._last_culled_agents: List[np.ndarray] = []
        self.last_fact_cache_hit = False
        self._result_cache: "OrderedDict[Any, Any]" = OrderedDict()

        if not self.rules_dir.exists():
            raise FileNotFoundError(f"Rules directory not found: {rules_dir}")

        # Pre-concatenate the catalog once: re-resolving 16 #includes
        # per check costs ~70ms of parsing; a single cached blob parses
        # in ~5ms.
        self._program_blob = self._build_blob()
        # S32: context-gated catalog variants. Families whose every
        # body depends on context facts that are absent from the call
        # are provably vacuous; omitting them saves grounding time.
        # The full blob remains the fallback (and is used whenever
        # `extras` injects raw ASP, since that can define any fact).
        self._blob_cache = {}

        # D7: one-entry content-keyed caches for loop-invariant facts.
        # The corrector re-checks with the same map and background
        # agents on every iteration; only the ego trajectory changes.
        self._map_facts_key: Optional[str] = None
        self._map_facts_cache_text = ""
        self._agent_lane_key: Optional[str] = None
        self._agent_lane_cache_text = ""

        # S34 Phase 1: one content-keyed LaneIndex per map content.
        self._lane_index_key: Optional[str] = None
        self._lane_index: Optional[LaneIndex] = None

        # S39: runtime predicate slicing + cached Clingo ASTs.
        self._rule_slicer = None
        self._rule_slicer_source = None
        self._slice_cache: "OrderedDict[frozenset, Any]" = OrderedDict()
        self._slice_cache_entries = 64
        self._ast_cache: "OrderedDict[str, Any]" = OrderedDict()
        self._ast_cache_entries = 32
        self._chunk_sig_cache: "OrderedDict[str, frozenset]" = OrderedDict()
        self._chunk_sig_cache_entries = 512
        self._rules_sig_obj = None
        self._rules_sig: Optional[str] = None
        # Build/attach cached catalog dependency metadata eagerly: the
        # parse is static per rules blob and is shared process-wide by
        # RuleSlicer, so check() does not pay a first-call parse penalty.
        self._get_rule_slicer()

    def _build_blob(self, exclude=frozenset()) -> Optional[str]:
        """Concatenate the catalog into one program string.

        Include order follows basic.lp's #include directives, then
        basic.lp's own trailing body (total_violations/safe) is
        appended so the blob matches full basic.lp grounding exactly.
        `exclude` drops named rule files for context-gated variants.
        Returns None when basic.lp is absent (per-file fallback used).
        """
        import re

        basic_file = self.rules_dir / "basic.lp"
        if not basic_file.exists():
            return None
        parts = []
        body = []
        for line in basic_file.read_text().splitlines():
            m = re.match(r'\s*#include\s+"([^"]+)"', line)
            if m:
                if m.group(1) in exclude:
                    continue
                inc = self.rules_dir / m.group(1)
                if inc.exists():
                    parts.append(inc.read_text())
            else:
                body.append(line)
        parts.append("\n".join(body))
        blob = "\n".join(parts)
        return blob if blob.strip() else None

    @staticmethod
    def _context_exclusions(
        map_data: Optional[Dict],
        traffic_lights: Optional[Dict],
        zones: Optional[List[Dict]],
        pedestrians: Optional[List[Dict]],
        weather: Optional[Dict],
        ego_intent: Optional[Dict],
        extras: Optional[Dict],
    ) -> frozenset:
        """Rule files that are provably vacuous for this context (S32).

        Only families whose *every* violation/constraint body requires
        one of the absent context fact groups are dropped. Anything
        that can be named by `extras` disables subsetting entirely
        (raw ASP may define any predicate), and emergency/
        intersection_behavior keep their map/light/intent gates.
        """
        if extras:
            return frozenset()
        drop = set()
        if not weather:
            drop.add("environmental.lp")
        if not traffic_lights:
            drop.add("traffic_control.lp")
        if not ego_intent:
            drop.add("turning_rules.lp")
            drop.add("overtaking.lp")
        has_fixed_obstacles = bool(map_data and map_data.get("fixed_obstacles"))
        if not zones and not has_fixed_obstacles:
            drop.add("emergency.lp")
        if not (traffic_lights or ego_intent or pedestrians):
            drop.add("intersection_behavior.lp")
        return frozenset(drop)

    def _blob_for(self, exclusions: frozenset) -> Optional[str]:
        """Return the cached catalog blob for this context (S32)."""
        if not exclusions:
            return self._program_blob
        if exclusions not in self._blob_cache:
            self._blob_cache[exclusions] = self._build_blob(exclude=exclusions)
        return self._blob_cache[exclusions]

    def lane_index_for(
        self, map_data: Optional[Dict], key: Optional[str] = None
    ) -> Optional[LaneIndex]:
        """Return the content-keyed LaneIndex for this map (S34)."""
        if not map_data:
            return None
        if key is None:
            key = LaneIndex.content_key(map_data)
        if key != self._lane_index_key:
            self._lane_index = LaneIndex(map_data)
            self._lane_index_key = key
        return self._lane_index

    # ------------------------------------------------------------------
    # S39: cached AST rule loading, runtime slicing, fast content keys
    # ------------------------------------------------------------------
    def _rules_signature(self) -> str:
        blob = self._program_blob
        if blob is self._rules_sig_obj and self._rules_sig is not None:
            return self._rules_sig
        if blob is None:
            sig = "none"
        else:
            sig = hashlib.sha1(blob.encode()).hexdigest()
        self._rules_sig_obj = blob
        self._rules_sig = sig
        return sig

    def _get_rule_slicer(self):
        blob = self._program_blob
        if blob is None:
            return None
        if self._rule_slicer is not None and self._rule_slicer_source is blob:
            return self._rule_slicer
        try:
            slicer = RuleSlicer(blob)
        except Exception:
            slicer = None
        self._rule_slicer = (
            slicer if (slicer is not None and slicer.supported) else None
        )
        self._rule_slicer_source = blob
        self._slice_cache.clear()
        return self._rule_slicer

    def _sliced_blob_for(self, emitted_sigs, exclusions: frozenset):
        slicer = self._get_rule_slicer()
        if slicer is None:
            return self._blob_for(exclusions), None
        key = frozenset(emitted_sigs)
        cached = self._slice_cache.get(key)
        if cached is not None:
            self._slice_cache.move_to_end(key)
            return cached
        result = slicer.slice_with_used(key)
        if result is None:
            entry = (self._blob_for(exclusions), None)
        else:
            entry = result
        self._slice_cache[key] = entry
        while len(self._slice_cache) > self._slice_cache_entries:
            self._slice_cache.popitem(last=False)
        return entry

    def _ast_nodes_for(self, blob: str):
        if clingo_ast is None or not blob:
            return None
        digest = hashlib.sha1(blob.encode()).hexdigest()
        cached = self._ast_cache.get(digest)
        if cached is not None:
            self._ast_cache.move_to_end(digest)
            return cached
        try:
            nodes = []
            clingo_ast.parse_string(blob, lambda n: nodes.append(n))
        except Exception:
            return None
        self._ast_cache[digest] = nodes
        while len(self._ast_cache) > self._ast_cache_entries:
            self._ast_cache.popitem(last=False)
        return nodes

    def _new_control_with_rules(self, blob: Optional[str]):
        ctrl = clingo.Control(["--warn=none"])
        if blob is None:
            self._load_rules_to(ctrl, None)
            return ctrl
        nodes = self._ast_nodes_for(blob)
        if nodes is not None:
            try:
                with clingo_ast.ProgramBuilder(ctrl) as builder:
                    for node in nodes:
                        builder.add(node)
                return ctrl
            except Exception:
                ctrl = clingo.Control(["--warn=none"])
        ctrl.add("base", [], blob)
        return ctrl

    def _load_rules_to(self, ctrl, blob: Optional[str] = None):
        """Load ASP rules into a given Control instance.

        `blob` is the context-selected catalog (S32); None falls back
        to the full pre-concatenated blob or per-file loading.
        Uses the cached parsed AST when the Clingo AST API is available.

        Raises:
            RuntimeError: If no .lp files found
        """
        if blob is None:
            blob = self._program_blob
        if blob is not None:
            nodes = self._ast_nodes_for(blob)
            if nodes is not None:
                try:
                    with clingo_ast.ProgramBuilder(ctrl) as builder:
                        for node in nodes:
                            builder.add(node)
                    return
                except Exception:
                    pass
            ctrl.add("base", [], blob)
            return

        lp_files = list(self.rules_dir.glob("*.lp"))

        if not lp_files:
            raise RuntimeError(f"No .lp files found in {self.rules_dir}")

        for rule_file in lp_files:
            with open(rule_file, "r") as f:
                ctrl.add("base", [], f.read())

    def _effective_sigs_for_text(self, text: str) -> set:
        safe_sigs = set()
        suspicious = []
        for line in text.splitlines():
            if not line.strip():
                continue
            sig = _safe_fact_line_sig(line)
            if sig is not None:
                safe_sigs.add(sig)
            else:
                suspicious.append(line)
        if suspicious:
            safe_sigs.update(_clingo_fact_sigs("\n".join(suspicious)))
        return safe_sigs

    def _effective_sigs_for_chunks(self, chunks: List[str]) -> set:
        sigs = set()
        for chunk in chunks:
            if not chunk or not chunk.strip():
                continue
            cached = self._chunk_sig_cache.get(chunk)
            if cached is not None:
                self._chunk_sig_cache.move_to_end(chunk)
                sigs.update(cached)
                continue
            chunk_sigs = frozenset(self._effective_sigs_for_text(chunk))
            self._chunk_sig_cache[chunk] = chunk_sigs
            while len(self._chunk_sig_cache) > self._chunk_sig_cache_entries:
                self._chunk_sig_cache.popitem(last=False)
            sigs.update(chunk_sigs)
        return sigs

    def _make_result_cache_key(
        self,
        trajectory,
        other_vehicles,
        map_key: Optional[str],
        traffic_lights,
        zones,
        pedestrians,
        weather,
        ego_intent,
        extras,
        exclusions: frozenset,
    ) -> Optional[Any]:
        try:
            traj_key = _fast_content_key(trajectory)
            agents_key = _fast_content_key(other_vehicles)
            ctx_key = _fast_content_key(
                (traffic_lights, zones, pedestrians, weather, ego_intent, extras)
            )
        except _Unfingerprintable:
            return None
        config = (
            self.max_agent_range_m,
            self.lane_change_abort_enabled,
            self.interstep_check,
            self.interstep_threshold_m,
            self.interstep_samples,
            self.timeout_s,
            self.fact_cache_enabled,
            self._rules_signature(),
            tuple(sorted(str(x) for x in exclusions)),
        )
        payload = json.dumps(
            [traj_key, agents_key, map_key, ctx_key, config],
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha1(payload.encode()).hexdigest()

    def _result_cache_put(self, key, canonical) -> None:
        self._result_cache[key] = canonical
        self._result_cache.move_to_end(key)
        while len(self._result_cache) > self.result_cache_entries:
            self._result_cache.popitem(last=False)

    def _result_from_canonical(
        self,
        canonical,
        include_internal: bool,
        include_constraints: bool,
    ):
        is_safe, violations, constraints = canonical
        if include_internal:
            out_violations = copy.deepcopy(violations)
        else:
            out_violations = [
                copy.deepcopy(v)
                for v in violations
                if v.get("type", "violation") not in _INTERNAL_RESULT_TYPES
            ]
        if include_constraints:
            return (
                bool(is_safe),
                out_violations,
                self._group_constraints(copy.deepcopy(constraints)),
            )
        return bool(is_safe), out_violations

    def check(
        self,
        trajectory: np.ndarray,
        other_vehicles: Optional[List[np.ndarray]] = None,
        map_data: Optional[Dict] = None,
        traffic_lights: Optional[Dict] = None,
        zones: Optional[List[Dict]] = None,
        pedestrians: Optional[List[Dict]] = None,
        weather: Optional[Dict] = None,
        ego_intent: Optional[Dict] = None,
        extras: Optional[Dict] = None,
        include_internal: bool = False,
        include_constraints: bool = False,
    ) -> tuple:
        """Check trajectory against all 67 traffic rules.

        Args:
            trajectory: Vehicle trajectory, shape (T, 2), T <= 6, meters
            other_vehicles: List of other vehicle trajectories, each (T, 2)
            map_data: Map data with lanes, intersections, etc.
            traffic_lights: Traffic light states per intersection
            zones: List of zone dicts (school, construction, variable speed)
            pedestrians: List of pedestrian position dicts per timestep
            weather: Weather/environmental context dict
            ego_intent: Ego vehicle intent (turns, maneuvers, lane changes)
            extras: Additional ASP facts (custom per-scenario data)

        Returns:
            Tuple of (is_safe, violations) where violations is a list of dicts:
                {'rule': str, 'vehicle': str, 'time': int}
                    for violation/3
                {'rule': str, 'vehicle': str, 'vehicle2': str,
                 'time': int} for violation/4
            With include_internal=True, solver-internal arbitration atoms
            are appended too (never count toward unsafe; for threshold
            tuning and the P-6 priority pipeline):
                ttc_band -> {'rule': 'ttc_band', 'band': str, type 'ttc'}
                threat_level -> {'rule': 'threat_level', 'level': str,
                                 type 'threat'}
                comfort_score -> {'rule': 'comfort_score', 'score': int,
                                  type 'comfort'}
                future_violation -> {'rule': ..., 'time': int, type 'future'}
                any_violation -> {'rule': 'any_violation', type 'any'}

            With include_constraints=True, ASP-emitted correction bounds
            (P1/P-23: constraint_v_max/v_min/x_bounds/y_bounds/
            x_bounds_range/y_bounds_range/a_max/lane_center, see
            rules/helpers.lp #show block) are collected into a
            constraints dict and returned as a third tuple element
            (default False keeps the legacy 2-tuple):
                constraints_dict = {
                    'v_max': [(t, limit_cm_per_step), ...],
                    'v_min': [(t, limit_cm_per_step), ...],
                    'x_bounds': [(t, min_cm, max_cm), ...],
                    'y_bounds': [(t, min_cm, max_cm), ...],
                    'x_bounds_range': [(t0, t1, min_cm, max_cm), ...],
                    'y_bounds_range': [(t0, t1, min_cm, max_cm), ...],
                    'a_max': [(t, limit_cm_per_step2), ...],
                    'lane_center': [(t, y_cm), ...],
                }
            Constraints never count toward unsafe (only
            violation/hazard/insufficient do) and never appear in the
            violations list.
        """
        self._validate_trajectory(trajectory)

        # GAP-10 + conflict-aware culling (P-8/PR-3): pre-filter
        # tracked agents outside the cull radius (default 150 m at T=0)
        # so High-impact rules never ground the full VxT product for
        # distant agents. Malformed/empty entries are skipped.
        original_other_vehicles = other_vehicles
        if other_vehicles:
            other_vehicles = self._cull_agents(trajectory, other_vehicles)
        self._last_culled_agents = list(other_vehicles or [])

        # S39: fast content keys (fallback to _stable_hash for
        # non-JSON values). The map key is computed once per check and
        # reused for map facts, agent lane facts, LaneIndex and the
        # cross-call result cache.
        map_key: Optional[str] = None
        map_key_strict = True
        if map_data:
            try:
                map_key = _fast_content_key(map_data)
            except _Unfingerprintable:
                map_key = _stable_hash(map_data)
                map_key_strict = False

        # S32: drop provably-vacuous rule families for this context and
        # load the matching cached catalog blob (full blob when extras
        # is present or a family has any context that can make it fire).
        exclusions = self._context_exclusions(
            map_data,
            traffic_lights,
            zones,
            pedestrians,
            weather,
            ego_intent,
            extras,
        )

        # S39: cross-call exact result cache. Disabled under profile=True
        # and when any input cannot be safely fingerprinted. A cached
        # canonical superset (internal+constraints) serves every flag
        # combination by exact filtering.
        cache_active = self.result_cache_enabled and not self.profile
        cache_key = None
        if cache_active and map_key_strict:
            cache_key = self._make_result_cache_key(
                trajectory,
                original_other_vehicles,
                map_key,
                traffic_lights,
                zones,
                pedestrians,
                weather,
                ego_intent,
                extras,
                exclusions,
            )
            if cache_key is not None:
                cached = self._result_cache.get(cache_key)
                if cached is not None:
                    self._result_cache.move_to_end(cache_key)
                    self.last_fact_cache_hit = bool(self.fact_cache_enabled)
                    return self._result_from_canonical(
                        cached, include_internal, include_constraints
                    )
        cache_active = cache_active and cache_key is not None

        profile: Dict[str, float] = {}
        t_mark = time.perf_counter() if self.profile else 0.0
        facts = _FactCollector()
        self._build_context_facts(
            facts,
            trajectory,
            other_vehicles,
            map_data,
            traffic_lights,
            zones,
            pedestrians,
            weather,
            ego_intent,
            extras,
            map_key=map_key,
        )
        fact_text = "\n".join(facts.lines)
        if self.profile:
            build_seconds = time.perf_counter() - t_mark
            profile["n_facts"] = sum(
                1 for line in fact_text.splitlines() if line.strip()
            )
            t_rule = time.perf_counter()
        else:
            build_seconds = 0.0
            t_rule = 0.0

        # S39: predicate-level runtime slicing (bypassed whenever extras
        # injects raw ASP). Effective emitted signatures come from the
        # facts Clingo will actually keep (e.g. hyphenated CARLA lane ids
        # are discarded by the grounder and must not make their
        # predicates appear nonempty).
        if extras:
            blob = self._blob_for(exclusions)
        else:
            emitted_sigs = self._effective_sigs_for_chunks(facts.lines)
            blob, _used_sigs = self._sliced_blob_for(emitted_sigs, exclusions)
        ctrl = self._new_control_with_rules(blob)
        if self.profile:
            profile["parse_load"] = (time.perf_counter() - t_rule) * 1000.0
            t_add = time.perf_counter()
        if fact_text:
            ctrl.add("base", [], fact_text)
        if self.profile:
            profile["build_facts"] = (
                (build_seconds + (time.perf_counter() - t_add)) * 1000.0
            )
            t_mark = time.perf_counter()
        ctrl.ground([("base", [])])
        if self.profile:
            profile["ground"] = (time.perf_counter() - t_mark) * 1000.0
            t_mark = time.perf_counter()

        # When the result cache is active, solve the canonical superset
        # (internal atoms + constraints) once and filter exactly; this
        # lets a plain call serve the corrector's include_constraints
        # re-check on the same inputs.
        solve_internal = True if cache_active else include_internal
        solve_constraints = True if cache_active else include_constraints
        violations, constraints, solve_stats = self._solve(
            ctrl, solve_internal, solve_constraints, profile=bool(profile)
        )
        self._add_interstep_findings(
            violations,
            trajectory,
            other_vehicles,
            map_data=map_data,
        )
        if self.profile:
            shown_ms = float(solve_stats.get("shown_scan", 0.0))
            # `solve` excludes the shown-atom scan so the spans are
            # additive (solve + shown_scan = total solve wall time).
            profile["solve"] = max(
                0.0, (time.perf_counter() - t_mark) * 1000.0 - shown_ms
            )
            profile["shown_scan"] = shown_ms
            profile["n_shown"] = int(solve_stats.get("n_shown", 0))
            self.last_profile = profile
        # Warnings (R2.5 advisory) and internal arbitration atoms are
        # reported but never count toward unsafe; only
        # violation/hazard/insufficient atoms do.
        hard = [
            v
            for v in violations
            if v.get("type", "violation") in ("violation", "hazard", "insufficient")
        ]
        is_safe = len(hard) == 0
        if cache_active:
            canonical = (
                bool(is_safe),
                copy.deepcopy(violations),
                copy.deepcopy(constraints),
            )
            if not any(
                v.get("rule") == SOLVER_TIMEOUT_RULE for v in violations
            ):
                self._result_cache_put(cache_key, canonical)
            return self._result_from_canonical(
                canonical, include_internal, include_constraints
            )
        if include_constraints:
            return (
                is_safe,
                violations,
                TrajectoryChecker._group_constraints(constraints),
            )
        return is_safe, violations

    def _validate_trajectory(self, trajectory: np.ndarray) -> None:
        """Validate the (T, 2) trajectory contract (2 <= T <= 6)."""
        if trajectory.ndim != 2 or trajectory.shape[1] != 2:
            raise ValueError(
                f"Expected trajectory shape (T, 2), got {trajectory.shape}"
            )
        if trajectory.shape[0] < 2:
            raise ValueError(
                f"At least 2 timesteps required, got {trajectory.shape[0]}"
            )
        if trajectory.shape[0] > 6:
            raise ValueError(f"Maximum 6 timesteps allowed, got {trajectory.shape[0]}")
        if not np.all(np.isfinite(trajectory)):
            raise ValueError("Trajectory contains non-finite coordinates")

    @staticmethod
    def _segment_intersects_aabb(
        p0, p1, xmin: float, ymin: float, xmax: float, ymax: float
    ) -> bool:
        """Liang-Barsky segment-vs-axis-aligned-box overlap test."""
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        dx, dy = x1 - x0, y1 - y0
        t0, t1 = 0.0, 1.0
        for p, q in (
            (-dx, x0 - xmin),
            (dx, xmax - x0),
            (-dy, y0 - ymin),
            (dy, ymax - y0),
        ):
            if abs(p) <= 1e-12:
                if q < 0.0:
                    return False
            else:
                r = q / p
                if p < 0.0:
                    if r > t1:
                        return False
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return False
                    if r < t1:
                        t1 = r
        return t0 <= t1

    def _add_swept_fixed_obstacle_findings(
        self,
        violations: List[Dict],
        trajectory: np.ndarray,
        map_data: Dict,
    ) -> None:
        """Catch fixed-obstacle contacts between 1 s grid samples.

        R11.3 is point-sampled at T=0..5, so a pole-sized obstacle can
        sit between grid states at speed.  Test each ego grid segment
        against the obstacle AABB inflated by the R11.3 ego footprint
        half-width and emit ``fixed_obstacle_contact`` at the earlier
        grid time with ``source='swept'``.  No new catalog rule head is
        introduced.
        """
        obstacles = map_data.get("fixed_obstacles") if map_data else None
        if not obstacles:
            return
        ego = np.asarray(trajectory, dtype=np.float64)
        if (
            ego.ndim != 2
            or ego.shape[1] != 2
            or len(ego) < 2
            or not np.all(np.isfinite(ego))
        ):
            return
        margin = FIXED_OBSTACLE_FOOTPRINT_HALF_M
        for obs in obstacles:
            if not isinstance(obs, dict):
                continue
            try:
                x1 = float(obs["x1"])
                y1 = float(obs["y1"])
                x2 = float(obs["x2"])
                y2 = float(obs["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.all(np.isfinite([x1, y1, x2, y2])):
                continue
            xmin, xmax = sorted((x1, x2))
            ymin, ymax = sorted((y1, y2))
            xmin -= margin
            xmax += margin
            ymin -= margin
            ymax += margin
            for t in range(len(ego) - 1):
                if not self._segment_intersects_aabb(
                    ego[t], ego[t + 1], xmin, ymin, xmax, ymax
                ):
                    continue
                duplicate = any(
                    v.get("rule") == "fixed_obstacle_contact"
                    and int(v.get("time", -1)) == t
                    for v in violations
                )
                if duplicate:
                    continue
                violations.append(
                    {
                        "rule": "fixed_obstacle_contact",
                        "vehicle": "ego",
                        "time": int(t),
                        "type": "violation",
                        "source": "swept",
                    }
                )

    def _add_interstep_findings(
        self,
        violations: List[Dict],
        trajectory: np.ndarray,
        other_vehicles: Optional[List[np.ndarray]],
        map_data: Optional[Dict] = None,
    ) -> None:
        """Check the continuous 0.5 s sub-samples between 1 s grid points.

        The catalog runs on a 1 s grid.  At 10-15 m/s an agent can move
        5-7.5 m between two checked states, so a collision can start and
        clear between samples.  This appends a regular
        ``collision_avoidance`` finding tagged ``source='interstep'``;
        it does not add a new catalog rule head.  Fixed obstacles are
        swept on the same opt-in path and emit ``fixed_obstacle_contact``
        tagged ``source='swept'``.
        """
        if not self.interstep_check:
            return
        if other_vehicles:
            ego = np.asarray(trajectory, dtype=np.float64)
            if ego.ndim != 2 or ego.shape[1] != 2 or len(ego) < 2:
                return
            threshold2 = self.interstep_threshold_m * self.interstep_threshold_m
            fractions = np.linspace(0.0, 1.0, self.interstep_samples)
            for index, vehicle in enumerate(other_vehicles):
                agent = np.asarray(vehicle, dtype=np.float64)
                if (
                    agent.ndim != 2
                    or agent.shape[1] != 2
                    or len(agent) < 2
                    or not np.all(np.isfinite(agent[:2]))
                ):
                    continue
                vid = f"vehicle_{index}"
                limit = min(len(ego), len(agent)) - 1
                for t in range(max(0, limit)):
                    ego_seg = ego[t] + fractions[:, None] * (ego[t + 1] - ego[t])
                    agent_seg = agent[t] + fractions[:, None] * (
                        agent[t + 1] - agent[t]
                    )
                    d2 = np.sum((ego_seg - agent_seg) ** 2, axis=1)
                    if float(np.min(d2)) >= threshold2:
                        continue
                    duplicate = any(
                        v.get("rule") == "collision_avoidance"
                        and int(v.get("time", -1)) == t
                        and str(v.get("vehicle2", "")) == vid
                        for v in violations
                    )
                    if duplicate:
                        continue
                    violations.append(
                        {
                            "rule": "collision_avoidance",
                            "vehicle": "ego",
                            "vehicle2": vid,
                            "time": int(t),
                            "type": "violation",
                            "source": "interstep",
                        }
                    )
        if map_data:
            self._add_swept_fixed_obstacle_findings(
                violations, trajectory, map_data
            )

    def _invariant_facts_text(
        self,
        other_vehicles: Optional[List[np.ndarray]],
        map_data: Optional[Dict],
        traffic_lights: Optional[Dict],
        zones: Optional[List[Dict]],
        pedestrians: Optional[List[Dict]],
        weather: Optional[Dict],
        ego_intent: Optional[Dict],
        map_key: Optional[str] = None,
    ) -> str:
        """Build/reuse the context facts that do not depend on ego (S36).

        The cull set is ego-dependent, so the caller passes the already
        culled agents; the key therefore changes whenever the cull
        decision changes. `extras` are deliberately excluded: raw ASP
        may name ego facts and is re-emitted in the delta layer.
        """
        map_text = ""
        effective_map_key = map_key
        if map_data:
            if effective_map_key is None:
                effective_map_key = _content_key(map_data)
            map_text = self._map_facts_text(map_data, key=effective_map_key)
        # Reuse the D7 content keys for the expensive map/agent hashes;
        # only the small context payload is hashed here.
        key = _content_key(
            (
                effective_map_key,
                traffic_lights,
                zones,
                pedestrians,
                weather,
                ego_intent,
                bool(map_data and map_data.get("lanes")),
            )
        )
        cached = self._invariant_cache.get(key)
        if cached is not None:
            self.last_fact_cache_hit = True
            if key in self._invariant_order:
                self._invariant_order.remove(key)
            self._invariant_order.append(key)
            return cached

        self.last_fact_cache_hit = False
        collector = _FactCollector()
        if map_text:
            collector.add("base", [], map_text)
        if traffic_lights:
            self._add_traffic_lights_to(collector, traffic_lights)
        if zones:
            self._add_zones_to(collector, zones)
        if pedestrians:
            self._add_pedestrians_to(collector, pedestrians)
        if weather:
            self._add_weather_to(collector, weather)
        if ego_intent:
            self._add_ego_intent_to(collector, ego_intent)
        self._add_invariant_derived_facts_to(
            collector, map_data, ego_intent
        )
        text = "\n".join(collector.lines)
        self._invariant_cache[key] = text
        self._invariant_order.append(key)
        while len(self._invariant_order) > self.fact_cache_entries:
            old = self._invariant_order.pop(0)
            self._invariant_cache.pop(old, None)
        return text

    def _add_ego_delta_facts(
        self,
        facts: _FactBatcher,
        trajectory: np.ndarray,
        other_vehicles: Optional[List[np.ndarray]],
        map_data: Optional[Dict],
        ego_intent: Optional[Dict],
        extras: Optional[Dict],
        map_key: Optional[str] = None,
    ) -> None:
        """Emit the facts that change with the ego plan (S36)."""
        if other_vehicles:
            for i, veh in enumerate(other_vehicles):
                self._add_trajectory_to(facts, f"vehicle_{i}", veh)
        if map_data and map_data.get("lanes") and other_vehicles:
            agent_text = self._agent_lane_facts_text(
                other_vehicles, map_data, map_key=map_key
            )
            if agent_text:
                facts.add("base", [], agent_text)
        self._add_trajectory_to(facts, "ego", trajectory)
        _extra_text = ""
        if extras:
            try:
                _extra_text = " ".join(extras.get("facts", []))
            except (AttributeError, TypeError):
                pass
        self._add_proximity_to(
            facts,
            trajectory,
            other_vehicles,
            want_longitudinal=bool(map_data and map_data.get("lanes")),
            want_approaching="emergency_vehicle" in _extra_text,
            want_rolling=bool((ego_intent or {}).get("lead_vehicle")),
        )
        self._add_ego_derived_facts_to(
            facts, trajectory, other_vehicles, map_data, ego_intent, extras
        )
        if map_data and map_data.get("lanes"):
            self._add_lane_membership_to(
                facts, {"ego": trajectory}, map_data, map_key=map_key
            )
        if extras:
            self._add_extras_to(facts, extras)
            if "pos(" in _extra_text:
                facts.add("base", [], "use_asp_in_lane.")
        if self.lane_change_abort_enabled:
            facts.add("base", [], "lane_change_abort_enabled.")

    def _build_context_facts(
        self,
        facts: _FactBatcher,
        trajectory: np.ndarray,
        other_vehicles: Optional[List[np.ndarray]],
        map_data: Optional[Dict],
        traffic_lights: Optional[Dict],
        zones: Optional[List[Dict]],
        pedestrians: Optional[List[Dict]],
        weather: Optional[Dict],
        ego_intent: Optional[Dict],
        extras: Optional[Dict],
        map_key: Optional[str] = None,
    ) -> None:
        """Emit ego, agent, map and context facts into the batcher.

        Order matches the historical check() body exactly; demand gates
        keep the V*T grounding product minimal. S36 split mode emits the
        cached invariant layer followed by the ego-delta layer.
        """
        if self.fact_cache_enabled:
            invariant = self._invariant_facts_text(
                other_vehicles,
                map_data,
                traffic_lights,
                zones,
                pedestrians,
                weather,
                ego_intent,
                map_key=map_key,
            )
            if invariant:
                facts.add("base", [], invariant)
            self._add_ego_delta_facts(
                facts,
                trajectory,
                other_vehicles,
                map_data,
                ego_intent,
                extras,
                map_key=map_key,
            )
            return
        self._add_trajectory_to(facts, "ego", trajectory)
        if other_vehicles:
            for i, veh in enumerate(other_vehicles):
                self._add_trajectory_to(facts, f"vehicle_{i}", veh)

        # Derived proximity facts for R3/R4/R13/R15 (GAP-5).
        _extra_text = ""
        if extras:
            try:
                _extra_text = " ".join(extras.get("facts", []))
            except (AttributeError, TypeError):
                pass
        self._add_proximity_to(
            facts,
            trajectory,
            other_vehicles,
            want_longitudinal=bool(map_data and map_data.get("lanes")),
            want_approaching="emergency_vehicle" in _extra_text,
            want_rolling=bool((ego_intent or {}).get("lead_vehicle")),
        )

        # Derived conflict facts for R6.3/R7.2/R8.1/R8.2/R10.3 (IF-2).
        self._add_derived_facts_to(
            facts, trajectory, other_vehicles, map_data, ego_intent, extras
        )

        # Map facts (D7 content-keyed cache) and lane membership.
        if map_data:
            map_text = self._map_facts_text(map_data, key=map_key)
            if map_text:
                facts.add("base", [], map_text)
        if map_data and map_data.get("lanes"):
            if other_vehicles:
                agent_text = self._agent_lane_facts_text(
                    other_vehicles, map_data, map_key=map_key
                )
                if agent_text:
                    facts.add("base", [], agent_text)
            self._add_lane_membership_to(
                facts, {"ego": trajectory}, map_data, map_key=map_key
            )

        # Context inputs, in the historical order.
        if traffic_lights:
            self._add_traffic_lights_to(facts, traffic_lights)
        if zones:
            self._add_zones_to(facts, zones)
        if pedestrians:
            self._add_pedestrians_to(facts, pedestrians)
        if weather:
            self._add_weather_to(facts, weather)
        if ego_intent:
            self._add_ego_intent_to(facts, ego_intent)
        if extras:
            self._add_extras_to(facts, extras)
            # Only hand-written pos/4 facts need the axis-aligned
            # in_lane/3 fallback; array trajectories use in_lane_fact/3.
            if "pos(" in _extra_text:
                facts.add("base", [], "use_asp_in_lane.")
        if self.lane_change_abort_enabled:
            facts.add("base", [], "lane_change_abort_enabled.")

    def _solve(
        self,
        ctrl,
        include_internal: bool,
        include_constraints: bool,
        profile: bool = False,
    ) -> Tuple[List[Dict], List[Dict], Dict]:
        """Ground-complete solve; collect shown findings and constraints.

        A timeout appends the SOLVER_TIMEOUT_RULE sentinel so the caller
        can never treat a timed-out solve as safe. Only solve() is
        bounded; ground() is not.

        With `profile=True`, returns a third element holding the shown-
        atom scan time (`shown_scan`, ms) and `n_shown`; the default
        path returns an empty dict.
        """
        violations: List[Dict] = []
        constraints: List[Dict] = []
        stats: Dict = {}
        shown_seconds = 0.0
        n_shown = 0

        def on_model(model) -> None:
            nonlocal shown_seconds, n_shown
            for atom in model.symbols(shown=True):
                n_shown += 1
                t_atom = time.perf_counter() if profile else 0.0
                entry = TrajectoryChecker._shown_atom_to_dict(
                    atom, include_internal, include_constraints
                )
                if profile:
                    shown_seconds += time.perf_counter() - t_atom
                if entry is not None:
                    if entry.get("type") == "constraint":
                        constraints.append(entry)
                    else:
                        violations.append(entry)

        if self.timeout_s is not None and self.timeout_s > 0:
            with ctrl.solve(on_model=on_model, async_=True) as handle:
                finished = handle.wait(float(self.timeout_s))
                if not finished:
                    handle.cancel()
                    violations.append(
                        {
                            "rule": SOLVER_TIMEOUT_RULE,
                            "vehicle": "ego",
                            "time": 1,
                            "type": "violation",
                        }
                    )
        else:
            ctrl.solve(on_model=on_model)
        if profile:
            stats["shown_scan"] = shown_seconds * 1000.0
            stats["n_shown"] = n_shown
        return violations, constraints, stats

    # === Fact addition methods ===

    @staticmethod
    def _shown_atom_to_dict(
        atom, include_internal: bool, include_constraints: bool = False
    ) -> Optional[Dict]:
        """Convert one shown answer-set atom to a finding dict (RQ-4).

        Returns None for atoms check() does not collect (internal
        arbitration atoms unless include_internal=True; constraint
        atoms unless include_constraints=True). Dict shapes
        match the legacy inline collector exactly, including the
        arity-safe fallbacks.
        """
        args = atom.arguments
        name = atom.name

        def _num(arg, default=-1):
            return arg.number if hasattr(arg, "number") else default

        if name in ("constraint_v_max", "constraint_v_min", "constraint_a_max"):
            if not include_constraints:
                return None
            if len(args) == 3:
                return {
                    "rule": name,
                    "vehicle": str(args[0]),
                    "time": args[1].number,
                    "limit": args[2].number,
                    "type": "constraint",
                }
            return None
        if name in ("constraint_x_bounds", "constraint_y_bounds"):
            if not include_constraints:
                return None
            if len(args) == 4:
                return {
                    "rule": name,
                    "vehicle": str(args[0]),
                    "time": args[1].number,
                    "min": args[2].number,
                    "max": args[3].number,
                    "type": "constraint",
                }
            return None
        if name in ("constraint_x_bounds_range", "constraint_y_bounds_range"):
            if not include_constraints:
                return None
            if len(args) == 5:
                return {
                    "rule": name,
                    "vehicle": str(args[0]),
                    "t0": args[1].number,
                    "t1": args[2].number,
                    "min": args[3].number,
                    "max": args[4].number,
                    "type": "constraint",
                }
            return None
        if name == "constraint_lane_center":
            if not include_constraints:
                return None
            if len(args) == 3:
                return {
                    "rule": name,
                    "vehicle": str(args[0]),
                    "time": args[1].number,
                    "y": args[2].number,
                    "type": "constraint",
                }
            return None

        if name == "violation":
            if len(args) == 3:
                return {
                    "rule": str(args[0]),
                    "vehicle": str(args[1]),
                    "time": args[2].number,
                }
            if len(args) == 4:
                return {
                    "rule": str(args[0]),
                    "vehicle": str(args[1]),
                    "vehicle2": str(args[2]),
                    "time": args[3].number,
                }
            return {
                "rule": str(args[0]) if args else "violation",
                "vehicle": str(args[1]) if len(args) > 1 else "ego",
                "time": _num(args[-1]) if args else -1,
                "type": "violation",
                "arity": len(args),
            }
        if name == "hazard":
            if len(args) == 3:
                return {
                    "rule": str(args[0]),
                    "vehicle": str(args[1]),
                    "time": args[2].number,
                    "type": "hazard",
                }
            if len(args) == 4:
                return {
                    "rule": str(args[0]),
                    "vehicle": str(args[1]),
                    "vehicle2": str(args[2]),
                    "time": args[3].number,
                    "type": "hazard",
                }
            return {
                "rule": str(args[0]) if args else "hazard",
                "vehicle": str(args[1]) if len(args) > 1 else "ego",
                "time": _num(args[-1]) if args else -1,
                "type": "hazard",
                "arity": len(args),
            }
        if name == "warning":
            if len(args) == 3:
                return {
                    "rule": str(args[0]),
                    "vehicle": str(args[1]),
                    "time": args[2].number,
                    "type": "warning",
                }
            return {
                "rule": str(args[0]) if args else "warning",
                "vehicle": str(args[1]) if len(args) > 1 else "ego",
                "time": _num(args[-1]) if args else -1,
                "type": "warning",
                "arity": len(args),
            }
        if name == "insufficient":
            if len(args) == 4:
                return {
                    "rule": str(args[0]),
                    "vehicle": str(args[1]),
                    "hazard": str(args[2]),
                    "time": args[3].number,
                    "type": "insufficient",
                }
            return {
                "rule": str(args[0]) if args else "insufficient",
                "vehicle": str(args[1]) if len(args) > 1 else "ego",
                "hazard": str(args[2]) if len(args) > 2 else "",
                "time": _num(args[-1]) if args else -1,
                "type": "insufficient",
                "arity": len(args),
            }
        if not include_internal:
            return None
        if name == "ttc_band" and len(args) == 4:
            return {
                "rule": "ttc_band",
                "vehicle": str(args[0]),
                "vehicle2": str(args[1]),
                "time": args[2].number,
                "band": str(args[3]),
                "type": "ttc",
            }
        if name == "threat_level" and len(args) == 3:
            return {
                "rule": "threat_level",
                "vehicle": str(args[0]),
                "time": args[1].number,
                "level": str(args[2]),
                "type": "threat",
            }
        if name == "comfort_score" and len(args) == 2:
            return {
                "rule": "comfort_score",
                "vehicle": str(args[0]),
                "score": args[1].number,
                "type": "comfort",
            }
        if name == "future_violation" and len(args) == 2:
            return {
                "rule": "future_violation",
                "vehicle": str(args[0]),
                "time": args[1].number,
                "type": "future",
            }
        if name == "any_violation":
            return {"rule": "any_violation", "vehicle": "ego", "type": "any"}
        return None

    @staticmethod
    def _group_constraints(entries: List[Dict]) -> Dict[str, list]:
        """Group flat constraint dicts by bound family (P1).

        Returns {'v_max': [(t, limit), ...], 'v_min': [...],
        'x_bounds': [(t, min, max), ...], 'y_bounds': [...],
        'x_bounds_range': [(t0, t1, min, max), ...],
        'y_bounds_range': [(t0, t1, min, max), ...],
        'a_max': [...], 'lane_center': [(t, y), ...]} with keys
        always present (possibly empty). Ego-only: non-ego vehicle
        entries are dropped (no rule emits them today).
        """
        grouped: Dict[str, list] = {
            "v_max": [],
            "v_min": [],
            "x_bounds": [],
            "y_bounds": [],
            "x_bounds_range": [],
            "y_bounds_range": [],
            "a_max": [],
            "lane_center": [],
        }
        for e in entries:
            if e.get("vehicle") != "ego":
                continue
            rule = e.get("rule", "")
            t = e.get("time", -1)
            if rule in ("constraint_v_max", "constraint_v_min", "constraint_a_max"):
                key = rule[len("constraint_"):]
                grouped[key].append((t, e.get("limit", 0)))
            elif rule in ("constraint_x_bounds", "constraint_y_bounds"):
                key = rule[len("constraint_"):]
                grouped[key].append((t, e.get("min", 0), e.get("max", 0)))
            elif rule in ("constraint_x_bounds_range", "constraint_y_bounds_range"):
                key = rule[len("constraint_"):]
                grouped[key].append(
                    (e.get("t0", 0), e.get("t1", 0), e.get("min", 0), e.get("max", 0))
                )
            elif rule == "constraint_lane_center":
                grouped["lane_center"].append((t, e.get("y", 0)))
        return grouped

    def _cull_agents(
        self,
        trajectory: np.ndarray,
        other_vehicles: List[np.ndarray],
    ) -> List[np.ndarray]:
        """Keep agents within range or closing into range (RQ-4 split)."""
        import math

        kept = []
        for veh in other_vehicles:
            try:
                veh_arr = np.asarray(veh, dtype=float)
                if veh_arr.ndim != 2 or veh_arr.shape[1] != 2 or veh_arr.shape[0] == 0:
                    continue
                n = min(len(trajectory), len(veh_arr))
                dx = float(trajectory[0, 0] - veh_arr[0, 0])
                dy = float(trajectory[0, 1] - veh_arr[0, 1])
                d0 = math.hypot(dx, dy)
                if d0 <= self.max_agent_range_m:
                    kept.append(veh)
                    continue
                ex = float(trajectory[n - 1, 0] - veh_arr[n - 1, 0])
                ey = float(trajectory[n - 1, 1] - veh_arr[n - 1, 1])
                d_end = math.hypot(ex, ey)
                closing = max(0.0, (d0 - d_end) / max(1, n - 1))
                if closing > 0 and d0 - closing * 6.0 <= self.max_agent_range_m:
                    kept.append(veh)
            except (IndexError, ValueError, TypeError):
                continue
        return kept

    def _add_trajectory_to(self, ctrl, vehicle_id: str, trajectory: np.ndarray):
        """Add trajectory as pos/4 and vehicle/1 facts."""
        for t, (x, y) in enumerate(trajectory):
            x_scaled = int(round(x * SCALE_FACTOR))
            y_scaled = int(round(y * SCALE_FACTOR))
            ctrl.add("base", [], f"pos({vehicle_id}, {t}, {x_scaled}, {y_scaled}).")
        ctrl.add("base", [], f"vehicle({vehicle_id}).")

    def _map_facts_text(
        self, map_data: Dict, key: Optional[str] = None
    ) -> str:
        """Return cached map fact strings (D7; content-keyed)."""
        if key is None:
            key = _content_key(map_data)
        if key != self._map_facts_key:
            collector = _FactCollector()
            self._add_map_data_to(collector, map_data)
            self._map_facts_key = key
            self._map_facts_cache_text = "\n".join(collector.lines)
        return self._map_facts_cache_text

    def _agent_lane_facts_text(
        self,
        other_vehicles: List[np.ndarray],
        map_data: Dict,
        map_key: Optional[str] = None,
    ) -> str:
        """Return cached background-agent lane facts (D7).

        Ego membership stays variant and is computed separately. The
        key covers both map content and agent trajectories, so culling
        or input changes invalidate it without relying on object ids.
        """
        key = _content_key(
            (map_key if map_key is not None else map_data, other_vehicles)
        )
        if key != self._agent_lane_key:
            collector = _FactCollector()
            vehtraj = {f"vehicle_{i}": veh for i, veh in enumerate(other_vehicles)}
            self._add_lane_membership_to(
                collector, vehtraj, map_data, map_key=map_key
            )
            self._agent_lane_key = key
            self._agent_lane_cache_text = "\n".join(collector.lines)
        return self._agent_lane_cache_text

    def _add_map_data_to(self, ctrl, map_data: Dict):
        """Add lane geometry and metadata as ASP facts.

        Expected map_data structure:
        {
            'lanes': {
                'lane_id': [
                    {'x1': float, 'y1': float, 'x2': float, 'y2': float}
                ]
            },
            'intersections': {
                'intersection_id': {
                    'x': float, 'y': float, 'radius': float
                }
            },
            'lane_width': {'lane_id': float},           # optional
            'lane_direction': {'lane_id': [dx, dy]},    # optional
            'road_type': {'lane_id': str},               # optional
            'speed_limit': {'lane_id': float},           # optional (m/s)
            'min_speed_limit': {'lane_id': float},       # optional
            'lane_boundary': [[l1, l2, type]],           # optional
            'lane_restriction': {'lane_id': [type, min_occ, hours]}, # optional
            'lane_type': {'lane_id': str},               # optional
            'no_u_turn': ['lane_id'],                    # optional
            'no_turn_on_red': {'intersection_id': [dir]},# optional
            'controls_approach': {'intersection_id': 'lane_id'}, # optional
            'crosswalks': [{'id': str, 'x1': float, ...}], # optional
            'sidewalks': [{'id': str, 'x1': float, ...}],  # optional
            'fixed_obstacles': [{'id': str, 'x1': float, ...}], # optional
            'no_passing_zones': [{'id': str, 'x1': float, ...}], # optional
            'merge_lanes': {'lane_id': {'end_point': float}}, # optional
        }
        """
        # Lane geometry
        for lane_id, segments in map_data.get("lanes", {}).items():
            for seg in segments:
                x1 = int(round(seg["x1"] * SCALE_FACTOR))
                y1 = int(round(seg["y1"] * SCALE_FACTOR))
                x2 = int(round(seg["x2"] * SCALE_FACTOR))
                y2 = int(round(seg["y2"] * SCALE_FACTOR))
                ctrl.add("base", [], f"lane({lane_id}, {x1}, {y1}, {x2}, {y2}).")

        # Intersections
        for iid, state in map_data.get("intersections", {}).items():
            x = int(round(state["x"] * SCALE_FACTOR))
            y = int(round(state["y"] * SCALE_FACTOR))
            r = int(round(state["radius"] * SCALE_FACTOR))
            ctrl.add("base", [], f"intersection({iid}, {x}, {y}, {r}).")

        # Lane widths
        for lid, w in map_data.get("lane_width", {}).items():
            w_scaled = int(round(w * SCALE_FACTOR))
            ctrl.add("base", [], f"lane_width({lid}, {w_scaled}).")

        # Lane directions
        for lid, d in map_data.get("lane_direction", {}).items():
            dx = int(round(d[0] * SCALE_FACTOR))
            dy = int(round(d[1] * SCALE_FACTOR))
            ctrl.add("base", [], f"lane_direction({lid}, {dx}, {dy}).")

        # Road types
        for lid, rt in map_data.get("road_type", {}).items():
            ctrl.add("base", [], f"road_type({lid}, {rt}).")

        # Speed limits: m/s -> cm/timestep (linear; rules square at
        # comparison time since speed/3 is squared speed).
        for lid, lim in map_data.get("speed_limit", {}).items():
            lim_scaled = int(round(lim * SCALE_FACTOR))
            ctrl.add("base", [], f"speed_limit({lid}, {lim_scaled}).")

        # Minimum speed limits (m/s -> cm/timestep, linear)
        for lid, lim in map_data.get("min_speed_limit", {}).items():
            lim_scaled = int(round(lim * SCALE_FACTOR))
            ctrl.add("base", [], f"min_speed_limit({lid}, {lim_scaled}).")

        # Lane boundaries (solid/dashed)
        for boundary in map_data.get("lane_boundary", []):
            ctrl.add(
                "base",
                [],
                f"lane_boundary({boundary[0]}, {boundary[1]}, {boundary[2]}).",
            )

        # Lane restrictions (HOV, bus-only)
        for lid, info in map_data.get("lane_restriction", {}).items():
            ctrl.add(
                "base", [], f"lane_restriction({lid}, {info[0]}, {info[1]}, {info[2]})."
            )

        # Lane types
        for lid, lt in map_data.get("lane_type", {}).items():
            ctrl.add("base", [], f"lane_type({lid}, {lt}).")

        # No U-turn lanes
        for lid in map_data.get("no_u_turn", []):
            ctrl.add("base", [], f"no_u_turn({lid}).")

        # No turn on red
        for iid, dirs in map_data.get("no_turn_on_red", {}).items():
            for d in dirs:
                ctrl.add("base", [], f"no_turn_on_red({iid}, {d}).")

        # Controls approach
        for iid, lid in map_data.get("controls_approach", {}).items():
            ctrl.add("base", [], f"controls_approach({iid}, {lid}).")

        # Crosswalks
        for cw in map_data.get("crosswalks", []):
            x1 = int(round(cw["x1"] * SCALE_FACTOR))
            y1 = int(round(cw["y1"] * SCALE_FACTOR))
            x2 = int(round(cw["x2"] * SCALE_FACTOR))
            y2 = int(round(cw["y2"] * SCALE_FACTOR))
            ctrl.add("base", [], f"crosswalk({cw['id']}, {x1}, {y1}, {x2}, {y2}).")

        # Sidewalks
        for sw in map_data.get("sidewalks", []):
            x1 = int(round(sw["x1"] * SCALE_FACTOR))
            y1 = int(round(sw["y1"] * SCALE_FACTOR))
            x2 = int(round(sw["x2"] * SCALE_FACTOR))
            y2 = int(round(sw["y2"] * SCALE_FACTOR))
            ctrl.add("base", [], f"sidewalk({sw['id']}, {x1}, {y1}, {x2}, {y2}).")

        # Fixed obstacles
        for obs in map_data.get("fixed_obstacles", []):
            x1 = int(round(obs["x1"] * SCALE_FACTOR))
            y1 = int(round(obs["y1"] * SCALE_FACTOR))
            x2 = int(round(obs["x2"] * SCALE_FACTOR))
            y2 = int(round(obs["y2"] * SCALE_FACTOR))
            ctrl.add(
                "base", [], f"fixed_obstacle({obs['id']}, {x1}, {y1}, {x2}, {y2})."
            )

        # No-passing zones
        for z in map_data.get("no_passing_zones", []):
            x1 = int(round(z["x1"] * SCALE_FACTOR))
            y1 = int(round(z["y1"] * SCALE_FACTOR))
            x2 = int(round(z["x2"] * SCALE_FACTOR))
            y2 = int(round(z["y2"] * SCALE_FACTOR))
            ctrl.add("base", [], f"no_passing_zone({z['id']}, {x1}, {y1}, {x2}, {y2}).")

        # Merge lanes
        for lid, info in map_data.get("merge_lanes", {}).items():
            ep = int(round(info["end_point"] * SCALE_FACTOR))
            ctrl.add("base", [], f"merge_lane({lid}, {ep}).")

        # Conflict points for multi-way priority (R15.1). Radius comes
        # from helpers (conflict_zone/4 defaults to 1000 cm).
        for cp in map_data.get("conflict_points", []):
            x = int(round(cp["x"] * SCALE_FACTOR))
            y = int(round(cp["y"] * SCALE_FACTOR))
            ctrl.add("base", [], f"conflict_point({cp['id']}, {x}, {y}).")

        # Oncoming lanes per intersection for left-turn checks (R7.2).
        for lid, iid in map_data.get("oncoming_lanes", {}).items():
            ctrl.add("base", [], f"oncoming_lane({lid}, {iid}).")

    def _add_traffic_lights_to(self, ctrl, lights: Dict):
        """Add traffic light states as ASP facts.

        Each entry supports 'time' (single timestep) and/or 'times'
        (list of timesteps) so a phase can span the whole horizon.
        If neither is given, no light_state fact is emitted (no
        knowledge) — only intersection geometry, if provided. We
        deliberately do NOT default to [0]: inventing a red at T=0
        causes both false positives and false negatives.
        """
        for intersection_id, state in lights.items():
            times = list(state.get("times", []))
            if "time" in state:
                times.append(state["time"])
            for t in times:
                ctrl.add(
                    "base",
                    [],
                    f"light_state({intersection_id}, {state['color']}, {t}).",
                )
            if "x" in state and "y" in state and "radius" in state:
                x = int(round(state["x"] * SCALE_FACTOR))
                y = int(round(state["y"] * SCALE_FACTOR))
                r = int(round(state["radius"] * SCALE_FACTOR))
                ctrl.add("base", [], f"intersection({intersection_id}, {x}, {y}, {r}).")
            # Directional arrow states (one per listed timestep)
            if "arrows" in state:
                for direction, arrow_color in state["arrows"].items():
                    for t in times:
                        ctrl.add(
                            "base",
                            [],
                            f"light_state({intersection_id}, arrow_{arrow_color}, "
                            f"{direction}, {t}).",
                        )

    def _add_zones_to(self, ctrl, zones: List[Dict]):
        """Add zone facts for school/construction/variable speed zones.

        Each zone dict:
        {
            'id': str,
            'x1': float, 'y1': float, 'x2': float, 'y2': float,
            'type': 'school'|'construction'|'variable',
            'active': bool,
            'speed_limit': float (m/s),  # optional
            'active_times': list,         # optional explicit timesteps;
                                          # honored when present, else all 0..5
            'crossing_guard': str,        # optional signal value
            'crossing_guard_times': list, # optional explicit timesteps
            'workers': [{'id': str, 'x': float, 'y': float,
                         't': int, 'times': list}],  # time keys optional
        }
        Temporal rule: explicit times are honored; a worker/guard with no
        time keys is assumed present at all T=0..5 (conservative) rather
        than T=0 only.
        """
        for zone in zones:
            zid = zone["id"]
            x1 = int(round(zone["x1"] * SCALE_FACTOR))
            y1 = int(round(zone["y1"] * SCALE_FACTOR))
            x2 = int(round(zone["x2"] * SCALE_FACTOR))
            y2 = int(round(zone["y2"] * SCALE_FACTOR))
            ztype = zone["type"]
            ctrl.add("base", [], f"zone({zid}, {x1}, {y1}, {x2}, {y2}, {ztype}).")
            if zone.get("active", False):
                active_times = zone.get("active_times", list(range(6)))
                for t in active_times:
                    ctrl.add("base", [], f"zone_active({zid}, {t}).")
            if "speed_limit" in zone:
                sl = int(round(zone["speed_limit"] * SCALE_FACTOR))
                ctrl.add("base", [], f"zone_speed_limit({zid}, {sl}).")
            # Crossing guard signal
            if "crossing_guard" in zone:
                guard_times = zone.get("crossing_guard_times", list(range(6)))
                for gt in guard_times:
                    ctrl.add(
                        "base",
                        [],
                        f"crossing_guard_signal({zid}, {gt}, {zone['crossing_guard']}).",
                    )
            # Construction workers
            for worker in zone.get("workers", []):
                wx = int(round(worker["x"] * SCALE_FACTOR))
                wy = int(round(worker["y"] * SCALE_FACTOR))
                if "times" in worker:
                    wtimes = list(worker["times"])
                elif "t" in worker:
                    wtimes = [worker["t"]]
                else:
                    wtimes = list(range(6))
                for wt in wtimes:
                    ctrl.add("base", [], f"worker({worker['id']}, {wt}, {wx}, {wy}).")
            # Lane shifts for construction
            for shift in zone.get("lane_shifts", []):
                ctrl.add(
                    "base", [], f"lane_shift({zid}, {shift['lane']}, {shift['path']})."
                )

    def _add_pedestrians_to(self, ctrl, pedestrians: List[Dict]):
        """Add pedestrian/VRU facts.

        Each pedestrian dict:
        {
            'id': str,
            'positions': {timestep: (x, y)},  # positions per timestep in meters
            'type': 'pedestrian'|'cyclist',    # optional, default pedestrian
        }
        """
        for ped in pedestrians:
            pid = ped["id"]
            ptype = ped.get("type", "pedestrian")
            for t, (x, y) in ped.get("positions", {}).items():
                x_scaled = int(round(x * SCALE_FACTOR))
                y_scaled = int(round(y * SCALE_FACTOR))
                ctrl.add("base", [], f"pedestrian({pid}, {t}, {x_scaled}, {y_scaled}).")
                ctrl.add(
                    "base", [], f"vru({pid}, {t}, {x_scaled}, {y_scaled}, {ptype})."
                )

    def _add_weather_to(self, ctrl, weather: Dict):
        """Add weather/environmental context facts.

        Weather dict:
        {
            'road_condition': {'timestep': 'wet'|'dry'},
            'time_of_day': {'timestep': 'night'|'day'},
            'perception_confidence': {'timestep': 'high'|'medium'|'low'|'severe'},
            'weather_severity': {'timestep': 'mild'|'moderate'|'severe'},
            'wet_speed_factor': int (percentage, e.g. 80 = 80%),
            'headlight_range': float (meters),
        }
        """
        for t, cond in weather.get("road_condition", {}).items():
            ctrl.add("base", [], f"road_condition({t}, {cond}).")

        for t, tod in weather.get("time_of_day", {}).items():
            ctrl.add("base", [], f"time_of_day({t}, {tod}).")

        for t, level in weather.get("perception_confidence", {}).items():
            ctrl.add("base", [], f"perception_confidence({t}, {level}).")

        for t, severity in weather.get("weather_severity", {}).items():
            ctrl.add("base", [], f"weather_severity({t}, {severity}).")

        if "wet_speed_factor" in weather:
            ctrl.add("base", [], f"wet_speed_factor({weather['wet_speed_factor']}).")

        if "headlight_range" in weather:
            hr = int(round(weather["headlight_range"] * SCALE_FACTOR))
            ctrl.add("base", [], f"headlight_range(ego, {hr}).")

        # Confidence-to-speed-cap lookup (m/s -> cm/timestep, linear)
        caps = weather.get("confidence_speed_caps", {})
        for level, cap in caps.items():
            cap_scaled = int(round(cap * SCALE_FACTOR))
            ctrl.add("base", [], f"confidence_speed_cap({level}, {cap_scaled}).")

        # Threshold adjustments
        for level, rules in weather.get("threshold_adjustments", {}).items():
            for rule_family, factor in rules.items():
                ctrl.add(
                    "base",
                    [],
                    f"threshold_adjustment({level}, {rule_family}, {factor}).",
                )

    def _add_ego_intent_to(self, ctrl, intent: Dict):
        """Add ego vehicle intent facts (turns, maneuvers).

        Intent dict:
        {
            'turn': 'left'|'right'|None,
            'maneuver': 'overtake'|'lane_change'|'u_turn'|'stopped'|None,
            'maneuver_direction': 'left'|'right',
            'maneuver_time': int,
            'lead_vehicle': {'timestep': vehicle_id},
            'queue_members': [vehicle_id, ...],
            'predicted_positions': {'vehicle_id': {t: (x,y)}},
            'signal_active': {'direction': bool},
            'platoon': {'id': str, 'members': [vehicle_id, ...], 'comm_active': bool},
            'blind_spots': {'side': {'x1': float, ...}},
            'occupancy': int,            # ego passenger count (R2.4 HOV)
            'current_time': str,         # time-of-day label (R2.4 hours)
        }
        """
        if intent.get("turn"):
            ctrl.add("base", [], f"planned_turn(ego, {intent['turn']}).")

        if intent.get("maneuver"):
            mt = intent.get("maneuver_time", 0)
            ctrl.add("base", [], f"planned_maneuver(ego, {intent['maneuver']}, {mt}).")

        if intent.get("maneuver_direction"):
            mt = intent.get("maneuver_time", 0)
            ctrl.add(
                "base",
                [],
                f"maneuver_direction(ego, {mt}, {intent['maneuver_direction']}).",
            )

        for t, vid in intent.get("lead_vehicle", {}).items():
            ctrl.add("base", [], f"lead_vehicle(ego, {vid}, {t}).")

        for vid in intent.get("queue_members", []):
            ctrl.add("base", [], f"queue_member({vid}).")

        for vid, positions in intent.get("predicted_positions", {}).items():
            for t, (x, y) in positions.items():
                x_scaled = int(round(x * SCALE_FACTOR))
                y_scaled = int(round(y * SCALE_FACTOR))
                ctrl.add(
                    "base", [], f"predicted_pos({vid}, {t}, {x_scaled}, {y_scaled})."
                )

        for direction, active in intent.get("signal_active", {}).items():
            if active:
                for t in range(6):
                    ctrl.add("base", [], f"signal_active(ego, {direction}, {t}).")

        # Overtake side per timestep: {'timestep': 'left'|'right'}
        for t, side in intent.get("overtake_side", {}).items():
            ctrl.add("base", [], f"overtake_side(ego, {t}, {side}).")

        # Lead-vehicle turn exception for R8.3: [vehicle_id, ...] turning left
        for vid in intent.get("lead_turning_left", []):
            ctrl.add("base", [], f"lead_vehicle_turning({vid}, left).")

        # Platoon
        platoon = intent.get("platoon", {})
        if platoon:
            pid = platoon["id"]
            ctrl.add("base", [], f"platoon_member(ego, {pid}).")
            for member in platoon.get("members", []):
                ctrl.add("base", [], f"platoon_member({member}, {pid}).")
            if platoon.get("comm_active", False):
                lead = platoon.get("lead_vehicle")
                if lead:
                    ctrl.add("base", [], f"comm_link_active(ego, {lead}, 0).")

        # Blind spot zones
        for side, zone in intent.get("blind_spots", {}).items():
            x1 = int(round(zone["x1"] * SCALE_FACTOR))
            y1 = int(round(zone["y1"] * SCALE_FACTOR))
            x2 = int(round(zone["x2"] * SCALE_FACTOR))
            y2 = int(round(zone["y2"] * SCALE_FACTOR))
            ctrl.add(
                "base", [], f"blind_spot_zone(ego, {side}, {x1}, {y1}, {x2}, {y2})."
            )

        # HOV occupancy + time-of-day for restricted lanes (R2.4).
        if "occupancy" in intent:
            ctrl.add("base", [], f"occupancy(ego, {int(intent['occupancy'])}).")
        if intent.get("current_time") is not None:
            ctrl.add("base", [], f"current_time({intent['current_time']}).")

    def _add_proximity_to(
        self,
        ctrl,
        ego_traj: np.ndarray,
        other_vehicles: Optional[List[np.ndarray]],
        want_longitudinal: bool = True,
        want_approaching: bool = True,
        want_rolling: bool = True,
    ):
        """Derive gap/closing-rate facts for R3/R4/R13/R15 rules (P-4).

        S36: ego/agent headings, velocities and displacements are
        precomputed with NumPy; fact formatting uses the exact scalar
        rounding of the historical loop. The emitted facts are
        bit-identical to the scalar oracle.
        """
        import math

        if not other_vehicles:
            return

        ego_raw = np.asarray(ego_traj)
        ego = np.asarray(ego_raw, dtype=np.float64)
        n = len(ego)
        if n == 0:
            return
        t2 = np.minimum(np.arange(n) + 1, n - 1)
        t0 = np.maximum(np.arange(n) - 1, 0)
        dt = t2 - t0
        ehx = np.asarray(ego_raw[t2, 0] - ego_raw[t0, 0], dtype=np.float64)
        ehy = np.asarray(ego_raw[t2, 1] - ego_raw[t0, 1], dtype=np.float64)
        elen = np.hypot(ehx, ehy)
        valid = elen >= 1e-9
        uhx = np.where(valid, ehx / np.where(valid, elen, 1.0), 0.0)
        uhy = np.where(valid, ehy / np.where(valid, elen, 1.0), 0.0)
        evx = np.where(dt > 0, ehx / np.where(dt > 0, dt, 1), 0.0)
        evy = np.where(dt > 0, ehy / np.where(dt > 0, dt, 1), 0.0)

        for i, veh in enumerate(other_vehicles):
            vid = f"vehicle_{i}"
            va_raw = np.asarray(veh)
            va = np.asarray(va_raw, dtype=np.float64)
            m = min(n, len(va))
            if m == 0:
                continue
            a2 = np.minimum(np.arange(m) + 1, len(va_raw) - 1)
            a0 = np.maximum(np.arange(m) - 1, 0)
            adt = a2 - a0
            vhx = np.asarray(va_raw[a2, 0] - va_raw[a0, 0], dtype=np.float64)
            vhy = np.asarray(va_raw[a2, 1] - va_raw[a0, 1], dtype=np.float64)
            vvx = np.where(adt > 0, vhx / np.where(adt > 0, adt, 1), 0.0)
            vvy = np.where(adt > 0, vhy / np.where(adt > 0, adt, 1), 0.0)
            dx = va[:m, 0] - ego[:m, 0]
            dy = va[:m, 1] - ego[:m, 1]
            lines = []
            for t in range(m):
                dist = math.hypot(float(dx[t]), float(dy[t]))
                d = int(round(dist * SCALE_FACTOR))
                lines.append(f"gap_dist(ego, {vid}, {t}, {d}).")
                lines.append(f"following_gap({vid}, ego, {t}, {d}).")
                if want_longitudinal:
                    if valid[t]:
                        lon = int(
                            round(
                                (float(dx[t]) * float(uhx[t])
                                 + float(dy[t]) * float(uhy[t]))
                                * SCALE_FACTOR
                            )
                        )
                    else:
                        lon = d
                    lines.append(
                        f"longitudinal_gap(ego, {vid}, {t}, {lon})."
                    )
                    lines.append(
                        f"has_longitudinal_gap(ego, {vid}, {t})."
                    )
                if dist < 1e-9:
                    cr = 0
                else:
                    ux, uy = float(dx[t]) / dist, float(dy[t]) / dist
                    cr = int(
                        round(
                            max(
                                0.0,
                                -((float(vvx[t]) - float(evx[t])) * ux
                                  + (float(vvy[t]) - float(evy[t])) * uy),
                            )
                            * SCALE_FACTOR
                        )
                    )
                lines.append(
                    f"closing_rate(ego, {vid}, {t}, {cr})."
                )
                if want_approaching and cr > 0 and d < 5000:
                    lines.append(f"approaching({vid}, ego, {t}).")
            if lines:
                ctrl.add("base", [], "\n".join(lines))

        if not want_rolling:
            return
        for vid, traj in [("ego", ego_traj)] + [
            (f"vehicle_{i}", veh) for i, veh in enumerate(other_vehicles)
        ]:
            n2 = len(traj)
            if n2 < 2:
                continue
            s2 = {}
            for t in range(1, n2):
                dx = float(traj[t, 0] - traj[t - 1, 0]) * SCALE_FACTOR
                dy = float(traj[t, 1] - traj[t - 1, 1]) * SCALE_FACTOR
                s2[t] = int(round(dx * dx + dy * dy))
            for t in range(n2):
                window = [s2[tt] for tt in (t - 1, t, t + 1) if tt in s2]
                if not window:
                    continue
                avg = int(round(sum(window) / len(window)))
                ctrl.add("base", [], f"rolling_avg_speed({vid}, {t}, {avg}).")

    def _add_invariant_derived_facts_to(
        self,
        ctrl,
        map_data: Optional[Dict],
        ego_intent: Optional[Dict],
    ):
        """Emit derived facts that depend only on context (S36)."""
        ego_intent = ego_intent or {}
        map_data = map_data or {}
        turn_dur = int(ego_intent.get("turn_duration", 30))
        overtake_dur = int(ego_intent.get("overtake_duration", 40))
        ctrl.add("base", [], f"turn_duration(ego, {turn_dur}).")
        ctrl.add("base", [], f"overtake_duration(ego, {overtake_dur}).")

        seen_lanes = set()
        for lid, sds in (map_data.get("sightline") or {}).items():
            try:
                sd = int(round(float(sds) * SCALE_FACTOR))
            except (TypeError, ValueError):
                continue
            ctrl.add("base", [], f"sightline_distance({lid}, {sd}).")
            seen_lanes.add(lid)
        for segments in (map_data.get("lanes") or {}).keys():
            if segments not in seen_lanes:
                ctrl.add(
                    "base", [], f"sightline_distance({segments}, 100000)."
                )
        for lim in (map_data.get("speed_limit") or {}).values():
            try:
                lim_i = int(round(float(lim) * SCALE_FACTOR))
            except (TypeError, ValueError):
                continue
            ctrl.add(
                "base", [], f"required_sightline({lim_i}, {lim_i * 3})."
            )

    def _add_ego_derived_facts_to(
        self,
        ctrl,
        ego_traj: np.ndarray,
        other_vehicles: Optional[List[np.ndarray]],
        map_data: Optional[Dict],
        ego_intent: Optional[Dict],
        extras: Optional[Dict] = None,
    ):
        """Emit merge/oncoming/TTC facts that depend on the ego plan."""
        import math

        if not other_vehicles:
            return
        map_data = map_data or {}
        ego_intent = ego_intent or {}
        self._add_merge_facts_to(
            ctrl, ego_traj, other_vehicles, map_data
        )
        extra_text = ""
        if extras:
            try:
                extra_text = " ".join(extras.get("facts", []))
            except (AttributeError, TypeError):
                pass
        want_conflict = (
            any(
                k in ego_intent
                for k in (
                    "turn",
                    "maneuver",
                    "maneuver_direction",
                    "turn_duration",
                    "overtake_duration",
                )
            )
            or "planned_turn" in extra_text
            or "planned_maneuver" in extra_text
        )
        if not want_conflict:
            return
        for i, veh in enumerate(other_vehicles):
            vid = f"vehicle_{i}"
            n = min(len(ego_traj), len(veh))
            gaps = []
            for t in range(n):
                ex, ey = float(ego_traj[t, 0]), float(ego_traj[t, 1])
                vx, vy = float(veh[t, 0]), float(veh[t, 1])
                gaps.append(math.hypot(ex - vx, ey - vy))
            for t in range(n):
                ex, ey = float(ego_traj[t, 0]), float(ego_traj[t, 1])
                vx, vy = float(veh[t, 0]), float(veh[t, 1])
                t2 = min(t + 1, n - 1)
                t0 = max(t - 1, 0)
                ehx = float(ego_traj[t2, 0] - ego_traj[t0, 0])
                ehy = float(ego_traj[t2, 1] - ego_traj[t0, 1])
                vhx = float(veh[t2, 0] - veh[t0, 0])
                vhy = float(veh[t2, 1] - veh[t0, 1])
                dot = ehx * vhx + ehy * vhy
                gap = gaps[t]
                elen = math.hypot(ehx, ehy)
                if elen > 1e-9:
                    lat = abs(ehy * (vx - ex) - ehx * (vy - ey)) / elen
                else:
                    lat = gap
                if t > 0:
                    cr_m = gaps[t - 1] - gap
                elif n > 1:
                    cr_m = gaps[0] - gaps[1]
                else:
                    cr_m = 0.0
                closing = cr_m > 1e-9
                if dot < 0 and closing and lat * SCALE_FACTOR <= 500:
                    ctrl.add("base", [], f"oncoming({vid}, ego, {t}).")
                if closing:
                    ttc = int(min(10000, gap * 10.0 / cr_m))
                else:
                    ttc = 10000
                ctrl.add(
                    "base",
                    [],
                    f"time_to_conflict_point({vid}, {t}, {ttc}).",
                )

    def _add_derived_facts_to(
        self,
        ctrl,
        ego_traj: np.ndarray,
        other_vehicles: Optional[List[np.ndarray]],
        map_data: Optional[Dict],
        ego_intent: Optional[Dict],
        extras: Optional[Dict] = None,
    ):
        """Derive conflict facts for R6.3/R7.2/R8.1/R8.2/R10.3 (IF-2).

        S36: invariant map/duration facts are separated from the
        ego-dependent merge/oncoming/TTC facts; this method keeps the
        legacy combined behavior.
        """
        self._add_invariant_derived_facts_to(ctrl, map_data, ego_intent)
        self._add_ego_derived_facts_to(
            ctrl, ego_traj, other_vehicles, map_data, ego_intent, extras
        )

    def _add_merge_facts_to(
        self,
        ctrl,
        ego_traj: np.ndarray,
        other_vehicles: List[np.ndarray],
        map_data: Dict,
    ):
        """Derive merge-slot facts for R15.3 (IF-2). See call-site note."""
        import math

        merge_lanes = map_data.get("merge_lanes", {})
        lanes = map_data.get("lanes", {})
        widths = map_data.get("lane_width", {})
        if not merge_lanes:
            return

        def _in_lane_at_any(traj, lid):
            if lid not in widths:
                return False
            try:
                half = float(widths[lid]) / 2.0
            except (TypeError, ValueError):
                return False
            for seg in lanes.get(lid, []):
                try:
                    x1, y1 = float(seg["x1"]), float(seg["y1"])
                    x2, y2 = float(seg["x2"]), float(seg["y2"])
                except (KeyError, TypeError, ValueError):
                    continue
                dx, dy = x2 - x1, y2 - y1
                denom = dx * dx + dy * dy
                for p in traj:
                    try:
                        px, py = float(p[0]), float(p[1])
                    except (TypeError, ValueError, IndexError):
                        continue
                    if denom > 1e-12:
                        s = max(
                            0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / denom)
                        )
                        cx, cy = x1 + s * dx, y1 + s * dy
                    else:
                        cx, cy = x1, y1
                    if math.hypot(px - cx, py - cy) <= half:
                        return True
            return False

        ego_merge = next(
            (lid for lid in merge_lanes if _in_lane_at_any(ego_traj, lid)), None
        )
        if ego_merge is None:
            return

        for i, veh in enumerate(other_vehicles):
            vid = f"vehicle_{i}"
            if _in_lane_at_any(veh, ego_merge):
                continue  # fellow merger, not mainline
            ctrl.add("base", [], f"mainline_vehicle({vid}).")
            # Mean signed along-track offset of V ahead of ego.
            n = min(len(ego_traj), len(veh))
            offs = []
            for t in range(n):
                t2 = min(t + 1, n - 1)
                t0 = max(t - 1, 0)
                hx = float(ego_traj[t2, 0] - ego_traj[t0, 0])
                hy = float(ego_traj[t2, 1] - ego_traj[t0, 1])
                elen = math.hypot(hx, hy)
                if elen < 1e-9:
                    continue
                offs.append(
                    (
                        (float(veh[t, 0]) - float(ego_traj[t, 0])) * hx / elen
                        + (float(veh[t, 1]) - float(ego_traj[t, 1])) * hy / elen
                    )
                )
            if not offs:
                continue
            order = "after" if sum(offs) / len(offs) > 0 else "before"
            ctrl.add("base", [], f"merge_gap_sequence(ego, {vid}, {order}).")

    def _add_lane_membership_to(
        self,
        ctrl,
        trajectories: Dict[str, np.ndarray],
        map_data: Dict,
        map_key: Optional[str] = None,
    ):
        """Emit in_lane_fact/3 via the vectorized LaneIndex (S34).

        The historical per-point loop is retained as
        `_add_lane_membership_loop` (the parity oracle); this path has
        identical membership semantics.
        """
        index = self.lane_index_for(map_data, key=map_key)
        if index is None or index.n_segments == 0:
            return
        for vid, traj in trajectories.items():
            facts = index.in_lane_facts(vid, traj)
            if facts:
                ctrl.add("base", [], "\n".join(facts))

    def _add_lane_membership_loop(
        self, ctrl, trajectories: Dict[str, np.ndarray], map_data: Dict
    ):
        """Loop-based membership oracle retained for parity tests (S34).

        Emit in_lane_fact/3 for exact point-segment membership (MC-1).

        The ASP in_lane/3 derivation only handles axis-aligned segments
        (32-bit integer limits); this covers arbitrary orientations with
        proper perpendicular distance in Python. in_lane/3 holds when
        either derivation holds (both are sound sufficient conditions).

        A vehicle is in-lane when its clamped point-segment distance is
        within half the lane width. Lanes without a lane_width entry
        produce no facts (mirrors the ASP rule's requirement).
        """
        import math

        widths = map_data.get("lane_width", {})
        lanes = map_data.get("lanes", {})
        for vid, traj in trajectories.items():
            try:
                pts = [(float(p[0]), float(p[1])) for p in traj]
            except (TypeError, ValueError, IndexError):
                continue
            for lid, segments in lanes.items():
                if lid not in widths:
                    continue
                try:
                    half = float(widths[lid]) / 2.0
                except (TypeError, ValueError):
                    continue
                lane_w = half * 2.0
                for seg in segments:
                    try:
                        x1, y1 = float(seg["x1"]), float(seg["y1"])
                        x2, y2 = float(seg["x2"]), float(seg["y2"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    dx, dy = x2 - x1, y2 - y1
                    seg_len2 = dx * dx + dy * dy
                    seg_len = math.sqrt(seg_len2) if seg_len2 > 0 else 0.0
                    for t, (px, py) in enumerate(pts):
                        if seg_len2 > 1e-12:
                            s_raw = ((px - x1) * dx + (py - y1) * dy) / seg_len2
                            fx, fy = x1 + s_raw * dx, y1 + s_raw * dy
                        else:
                            s_raw, fx, fy = 0.0, x1, y1
                        # Perpendicular distance to the segment LINE
                        # (not the clamped endpoint): the end tolerance
                        # below handles past-the-end points.
                        if math.hypot(px - fx, py - fy) > half:
                            continue
                        if 0.0 <= s_raw <= 1.0:
                            emit = True
                        else:
                            # Past-the-end tolerance mirrors the ASP
                            # clause ((X-X1)*(X-X2) <= W*W): a point up
                            # to e meters beyond the end counts when
                            # e*(e+seg_len) <= W*W. Orientation-general.
                            e = (
                                abs(s_raw - 1.0) if s_raw > 1.0 else abs(s_raw)
                            ) * seg_len
                            emit = e * (e + seg_len) <= lane_w * lane_w
                        if emit:
                            ctrl.add("base", [], f"in_lane_fact({vid}, {t}, {lid}).")

    def _add_extras_to(self, ctrl, extras: Dict):
        """Add arbitrary extra ASP facts.

        extras structure: {'facts': [str, ...]} where each string is a
        complete ASP fact (e.g. 'speed(ego, 2, 1560).').
        """
        for fact in extras.get("facts", []):
            ctrl.add("base", [], fact)

    def get_safe_trajectory(self, trajectory: np.ndarray, **kwargs) -> np.ndarray:
        """Return corrected trajectory that satisfies all rules.

        Args:
            trajectory: Original trajectory, shape (T, 2)
            **kwargs: Arguments for check() method

        Returns:
            Corrected trajectory, shape (T, 2)
            If already safe, returns original trajectory (no copy)
        """
        is_safe, violations = self.check(trajectory, **kwargs)

        if is_safe:
            return trajectory

        # GAP-8: TrajectoryCorrector owns all correction strategies;
        # delegate instead of duplicating logic here.
        try:
            from corrector import TrajectoryCorrector
        except ImportError:  # pragma: no cover
            from src.corrector import TrajectoryCorrector
        corrector = TrajectoryCorrector(self)
        corrected, _ = corrector.correct(trajectory, **kwargs)
        return corrected

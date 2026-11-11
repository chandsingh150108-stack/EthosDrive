"""S35 Phase 3: multimodal K-best shielding.

Selects among the planner's K=6 modes for the selected navigation
command. Stage 1 checks Mode 0 and then the remaining modes by score,
returning the first natively safe mode. Stage 2 ranks gate-feasible
modes and runs the configured corrector on at most ``max_repair_modes``
candidates, hopping when the first does not converge.

The selector records provenance on the corrector's ``last_stats`` and
(optionally) a ``phase='mode_selection'`` trace entry. It does not
change the checker, corrector, or single-mode pipeline contract.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from corrector import early_gate_decision
except ImportError:  # pragma: no cover - package import path
    from src.corrector import early_gate_decision

_GATE_DEFAULTS = {
    "early_gate_enabled": True,
    "off_road_ratio": 1.0,
    "boxed_in_tol_cm": 1.0,
}


def _mode_diversity(modes: np.ndarray) -> float:
    """Mean pairwise per-timestep displacement across modes."""
    count = len(modes)
    if count < 2:
        return 0.0
    distances = []
    for i in range(count):
        for j in range(i + 1, count):
            distances.append(
                float(
                    np.mean(
                        np.linalg.norm(modes[i] - modes[j], axis=1)
                    )
                )
            )
    return float(np.mean(distances)) if distances else 0.0


class MultimodalShield:
    """Select-and-repair wrapper around a checker + one corrector."""

    def __init__(
        self,
        checker,
        corrector,
        max_repair_modes: int = 2,
        gate_params: Optional[Dict] = None,
    ):
        if max_repair_modes < 1:
            raise ValueError("max_repair_modes must be >= 1")
        self.checker = checker
        self.corrector = corrector
        self.max_repair_modes = int(max_repair_modes)
        self.gate_params = dict(gate_params or self._default_gate_params())

    def _default_gate_params(self) -> Dict:
        params = getattr(self.corrector, "params", None)
        if params:
            return {
                key: params.get(key, default)
                for key, default in _GATE_DEFAULTS.items()
            }
        params = getattr(self.corrector, "gate_params", None)
        if params:
            merged = dict(_GATE_DEFAULTS)
            merged.update(params)
            return merged
        return dict(_GATE_DEFAULTS)

    def _gate(self, trajectory, violations, constraints, kwargs) -> Dict:
        if not self.gate_params.get("early_gate_enabled", True):
            return {"enabled": False, "triggered": False}
        return early_gate_decision(
            self.checker,
            trajectory,
            violations,
            constraints,
            self.gate_params,
            map_data=kwargs.get("map_data"),
        )

    def _check_mode(self, trajectory, kwargs) -> Tuple[bool, List[Dict], Dict]:
        check_kwargs = dict(kwargs)
        check_kwargs["include_constraints"] = True
        result = self.checker.check(trajectory, **check_kwargs)
        if len(result) == 3:
            return result
        is_safe, violations = result
        return is_safe, violations, {}

    def _record(self, provenance: Dict, elapsed_ms: float) -> None:
        provenance["selection_ms"] = float(elapsed_ms)
        record = {
            key: value
            for key, value in provenance.items()
            if key != "trajectory"
        }
        stats = getattr(self.corrector, "last_stats", None)
        if isinstance(stats, dict):
            stats["mode_selection"] = dict(record)
        if getattr(self.corrector, "record_trace", False):
            trace = getattr(self.corrector, "last_trace", None)
            if isinstance(trace, list):
                entry = {"phase": "mode_selection", "final": False}
                entry.update(record)
                trace.append(entry)

    def select(
        self,
        mode_trajectories,
        mode_scores,
        check_kwargs: Dict,
        top_k: Optional[int] = None,
    ) -> Dict:
        """Select or repair one mode; returns the full provenance dict."""
        start = time.perf_counter()
        modes = np.asarray(mode_trajectories, dtype=float)
        if modes.ndim != 3 or modes.shape[-1] != 2:
            raise ValueError(
                "mode_trajectories must be (K, T, 2), got "
                f"{modes.shape}"
            )
        scores = np.asarray(mode_scores, dtype=float).reshape(-1)
        if len(scores) != len(modes):
            raise ValueError(
                f"mode_scores ({len(scores)}) mismatches modes "
                f"({len(modes)})"
            )
        k = len(modes) if top_k is None else min(int(top_k), len(modes))
        if k < 1:
            raise ValueError("top_k must be >= 1")
        modes = modes[:k]
        scores = scores[:k]
        check_kwargs = dict(check_kwargs)

        provenance = {
            "selected_mode_idx": 0,
            "modes_checked": 0,
            "native_safe_mode_found": False,
            "mode_hop_triggered": False,
            "gate_blocked_modes": [],
            "mode_diversity": _mode_diversity(modes),
            "top_k": int(k),
            "repair_attempts": [],
        }

        # Stage 1: Mode 0 first, then the remaining modes by score.
        order = [0] + [
            int(i)
            for i in np.argsort(-scores[1:], kind="stable") + 1
        ]
        feasible = []
        for idx in order:
            is_safe, violations, constraints = self._check_mode(
                modes[idx], check_kwargs
            )
            provenance["modes_checked"] += 1
            if is_safe:
                provenance.update(
                    {
                        "selected_mode_idx": idx,
                        "native_safe_mode_found": True,
                        "mode_hop_triggered": idx != 0,
                        "is_safe": True,
                        "violations": violations,
                        "trajectory": modes[idx].copy(),
                        "applied": [],
                    }
                )
                self._record(
                    provenance, (time.perf_counter() - start) * 1000.0
                )
                return provenance
            gate = self._gate(
                modes[idx], violations, constraints, check_kwargs
            )
            if gate.get("triggered"):
                provenance["gate_blocked_modes"].append(idx)
            else:
                feasible.append(idx)

        # Stage 2: repair the gate-feasible modes by score (M <= 2).
        candidates = sorted(feasible, key=lambda i: -float(scores[i]))
        if not candidates:
            candidates = [
                i for i in order
                if i not in provenance["gate_blocked_modes"]
            ]
        candidates = candidates[: self.max_repair_modes]
        last_error = None
        last_result = None
        repair_kwargs = dict(check_kwargs)
        repair_kwargs.pop("include_constraints", None)
        verify_kwargs = dict(repair_kwargs)
        for idx in candidates:
            provenance["repair_attempts"].append(idx)
            try:
                corrected, applied = self.corrector.correct(
                    modes[idx], **repair_kwargs
                )
            except RuntimeError as exc:
                last_error = exc
                continue
            is_safe, violations = self.checker.check(
                corrected, **verify_kwargs
            )
            last_result = {
                "trajectory": corrected,
                "violations": violations,
                "applied": applied,
                "is_safe": bool(is_safe),
            }
            if is_safe:
                provenance.update(
                    {
                        "selected_mode_idx": idx,
                        "mode_hop_triggered": idx != 0,
                        **last_result,
                    }
                )
                self._record(
                    provenance, (time.perf_counter() - start) * 1000.0
                )
                return provenance

        provenance["selected_mode_idx"] = (
            candidates[0] if candidates else 0
        )
        provenance["mode_hop_triggered"] = provenance[
            "selected_mode_idx"
        ] != 0
        if last_result is not None:
            provenance.update(last_result)
        else:
            provenance.update(
                {
                    "trajectory": modes[
                        provenance["selected_mode_idx"]
                    ].copy(),
                    "violations": [],
                    "applied": [],
                    "is_safe": False,
                }
            )
        provenance["error"] = (
            str(last_error) if last_error is not None else None
        )
        self._record(provenance, (time.perf_counter() - start) * 1000.0)
        if last_error is not None and last_result is None:
            raise last_error
        return provenance

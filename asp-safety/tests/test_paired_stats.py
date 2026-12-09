"""Tests for paired McNemar / bootstrap comparisons (S38)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from metrics_suite import paired_comparisons  # noqa: E402


def _rows(outcomes, l2s, oracles):
    return [
        {
            "scene_idx": i,
            "final_safe": outcomes[i],
            "l2": l2s[i],
            "neutral": {"oracle_score": oracles[i]},
        }
        for i in range(len(outcomes))
    ]


def test_paired_comparisons_mcnemar_and_bootstrap():
    a = _rows([False, False, True, True], [5.0, 6.0, 7.0, 8.0], [70, 71, 72, 73])
    b = _rows([False, True, True, True], [4.0, 5.0, 8.0, 9.0], [75, 76, 77, 78])
    out = paired_comparisons({"a": a, "b": b}, binary_key="final_safe")
    assert len(out) == 1
    pair = out[0]
    assert pair["n"] == 4
    assert pair["mcnemar"]["b01"] == 1
    assert pair["mcnemar"]["b10"] == 0
    assert "l2" in pair["continuous"]
    assert "oracle_score" in pair["continuous"]
    assert pair["continuous"]["l2"]["mean_a"] == 6.5
    assert pair["continuous"]["l2"]["mean_b"] == 6.5


def test_paired_comparisons_skips_small_overlap():
    a = [{"scene_idx": 0, "final_safe": True, "l2": 1.0, "neutral": {}}]
    b = [{"scene_idx": 0, "final_safe": False, "l2": 2.0, "neutral": {}}]
    assert paired_comparisons({"a": a, "b": b}) == []


def test_paired_comparisons_collision_key():
    a = [
        {"scene_idx": i, "collided": value, "l2": 1.0, "neutral": {}}
        for i, value in enumerate([False, False, True])
    ]
    b = [
        {"scene_idx": i, "collided": value, "l2": 1.0, "neutral": {}}
        for i, value in enumerate([True, False, True])
    ]
    out = paired_comparisons({"a": a, "b": b}, binary_key="collided")
    assert out[0]["mcnemar"]["b01"] == 1
    assert out[0]["mcnemar"]["b10"] == 0

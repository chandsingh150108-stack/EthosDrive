"""S34 Phase 2: paired statistics and scale-out report (CPU-only).

Consumes the mini calibration runs (heuristic + QP) and the Phase 1
gate calibration, then reports:

- point estimates and bootstrap CIs (mini reproduction);
- paired heuristic-vs-QP bootstrap deltas (L2, checker/corrector ms);
- exact McNemar tests on fixed / pred-safe outcomes;
- leave-one-scene-out sensitivity for L2 and corrector latency.

No GPU or dataset access. Writes `experiments/stats_s34.json` and
`experiments/stats_s34.md`. The 50-100 scene / trainval run remains
data-blocked (v1.0-trainval is not on disk); this artifact is mini
evidence only.

Usage (from asp-safety/):
    python experiments/stats_s34.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluation import (  # noqa: E402
    bootstrap_ci,
    mcnemar_test,
    paired_bootstrap_diff,
)
from scaleout_utils import leave_one_out  # noqa: E402

ROOT = Path(__file__).parent.parent


def _per_scene(path):
    payload = json.loads(Path(path).read_text())
    return {int(row["scene"]): row for row in payload["per_scene"]}


def _aligned(heur, qp, key):
    scenes = sorted(set(heur) & set(qp))
    return [float(heur[s][key]) for s in scenes], [float(qp[s][key]) for s in scenes]


def _paired_block(heur, qp):
    out = {}
    l2_h, l2_q = _aligned(heur, qp, "l2")
    out["l2"] = paired_bootstrap_diff(l2_h, l2_q)
    ch_h, ch_q = _aligned(heur, qp, "ms_checker")
    out["ms_checker"] = paired_bootstrap_diff(ch_h, ch_q)
    co_h, co_q = _aligned(heur, qp, "ms_corrector")
    out["ms_corrector"] = paired_bootstrap_diff(co_h, co_q)
    scenes = sorted(set(heur) & set(qp))
    fixed_h = [1 if heur[s]["fixed"] else 0 for s in scenes]
    fixed_q = [1 if qp[s]["fixed"] else 0 for s in scenes]
    out["fixed_mcnemar"] = mcnemar_test(fixed_h, fixed_q)
    safe_h = [1 if heur[s]["pred_safe"] else 0 for s in scenes]
    safe_q = [1 if qp[s]["pred_safe"] else 0 for s in scenes]
    out["pred_safe_mcnemar"] = mcnemar_test(safe_h, safe_q)
    out["scenes"] = scenes
    return out


def _gate_paired(path):
    """Paired heuristic-vs-QP fixed outcomes from the gate calibration."""
    payload = json.loads(Path(path).read_text())
    pairs = {}
    for row in payload["rows"]:
        if row["kind"] != "pred":
            continue
        for entry in row["engines"]:
            if entry["ratio"] != 1.0:
                continue
            key = (row["source"], int(row["scene"]))
            pairs.setdefault(key, {})[entry["engine"]] = entry
    h, q = [], []
    for key in sorted(pairs):
        pair = pairs[key]
        if "heuristic" in pair and "qp" in pair:
            h.append(1 if pair["heuristic"]["fixed"] else 0)
            q.append(1 if pair["qp"]["fixed"] else 0)
    return {"n": len(h), "fixed_mcnemar": mcnemar_test(h, q)}


def _md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return lines


def _fmt_ci(ci):
    return (
        f"{ci['point']:.3f} "
        f"[{ci['lo']:.3f}, {ci['hi']:.3f}]"
    )


def main():
    ap = argparse.ArgumentParser(description="S34 Phase 2 statistics")
    ap.add_argument(
        "--heuristic", default=str(ROOT / "experiments" / "calibration_s34.json")
    )
    ap.add_argument(
        "--qp", default=str(ROOT / "experiments" / "calibration_s34_qp.json")
    )
    ap.add_argument(
        "--replay", default=str(ROOT / "experiments" / "replay_s34.json")
    )
    ap.add_argument(
        "--gate",
        default=str(ROOT / "experiments" / "early_gate_calibration_s34.json"),
    )
    ap.add_argument("--out", default=str(ROOT / "experiments" / "stats_s34.json"))
    ap.add_argument("--md", default=str(ROOT / "experiments" / "stats_s34.md"))
    args = ap.parse_args()

    heur_summary = json.loads(Path(args.heuristic).read_text())
    qp_summary = json.loads(Path(args.qp).read_text())
    replay_summary = json.loads(Path(args.replay).read_text())
    heur = _per_scene(args.heuristic)
    qp = _per_scene(args.qp)
    paired = _paired_block(heur, qp)
    gate = _gate_paired(args.gate)

    co_h = [heur[s]["ms_corrector"] for s in sorted(heur)]
    co_q = [qp[s]["ms_corrector"] for s in sorted(qp)]
    payload = {
        "data_scope": "nuScenes v1.0-mini (10 scenes); trainval data-blocked",
        "mini_reproduction": {
            "heuristic": {
                "l2_mean": heur_summary["l2_mean"],
                "l2_ci95": heur_summary["l2_ci95"],
                "gt_safe_rate": heur_summary["gt_safe_rate"],
                "gt_safe_rate_ci95": heur_summary["gt_safe_rate_ci95"],
                "pred_safe_rate": heur_summary["pred_safe_rate"],
                "pred_safe_rate_ci95": heur_summary["pred_safe_rate_ci95"],
                "pred_fixed_rate": heur_summary["pred_fixed_rate"],
                "pred_fixed_rate_ci95": heur_summary["pred_fixed_rate_ci95"],
                "ms_corrector_mean": heur_summary["ms_corrector_mean"],
            },
            "qp": {
                "l2_mean": qp_summary["l2_mean"],
                "l2_ci95": qp_summary["l2_ci95"],
                "gt_safe_rate": qp_summary["gt_safe_rate"],
                "gt_safe_rate_ci95": qp_summary["gt_safe_rate_ci95"],
                "pred_safe_rate": qp_summary["pred_safe_rate"],
                "pred_safe_rate_ci95": qp_summary["pred_safe_rate_ci95"],
                "pred_fixed_rate": qp_summary["pred_fixed_rate"],
                "pred_fixed_rate_ci95": qp_summary["pred_fixed_rate_ci95"],
                "ms_corrector_mean": qp_summary["ms_corrector_mean"],
            },
            "replay_heuristic": {
                "l2_mean": replay_summary["l2_mean"],
                "l2_ci95": replay_summary["l2_ci95"],
                "gt_safe_rate": replay_summary["gt_safe_rate"],
                "gt_safe_rate_ci95": replay_summary["gt_safe_rate_ci95"],
                "pred_fixed_rate": replay_summary["pred_fixed_rate"],
                "pred_fixed_rate_ci95": replay_summary["pred_fixed_rate_ci95"],
                "ms_corrector_mean": replay_summary["ms_corrector_mean"],
            },
        },
        "paired_heuristic_vs_qp": paired,
        "gate_heuristic_vs_qp": gate,
        "leave_one_out": {
            "l2_heuristic": leave_one_out(
                [heur[s]["l2"] for s in sorted(heur)]
            ),
            "l2_qp": leave_one_out([qp[s]["l2"] for s in sorted(qp)]),
            "ms_corrector_heuristic": leave_one_out(co_h),
            "ms_corrector_qp": leave_one_out(co_q),
        },
        "bootstrap": {
            "l2_heuristic": bootstrap_ci(
                [heur[s]["l2"] for s in sorted(heur)]
            ),
            "l2_qp": bootstrap_ci([qp[s]["l2"] for s in sorted(qp)]),
            "ms_corrector_heuristic": bootstrap_ci(co_h),
            "ms_corrector_qp": bootstrap_ci(co_q),
        },
        "notes": [
            "Mini only (10 scenes); v1.0-trainval is not on disk, so the "
            "50-100 scene scale run is data-blocked.",
            "Heuristic and QP calibration runs share the same scenes, "
            "warm predictions and tracked/context setup.",
            "CIs are percentile bootstrap (10,000 resamples, seed 0); "
            "McNemar is the exact two-sided binomial form.",
        ],
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.out}")

    lines = [
        "# S34 Phase 2 - Scale-out Statistics",
        "",
        "Mini reproduction (nuScenes v1.0-mini, 10 scenes). "
        "v1.0-trainval is not on disk: the 50-100 scene run is "
        "data-blocked.",
        "",
        "## Point estimates + 95% bootstrap CIs",
        "",
    ]
    rows = []
    for name, key in (
        ("calibration/heuristic", "heuristic"),
        ("calibration/qp", "qp"),
        ("replay/heuristic", "replay_heuristic"),
    ):
        block = payload["mini_reproduction"][key]
        rows.append(
            [
                name,
                _fmt_ci(block["l2_ci95"]),
                _fmt_ci(block["gt_safe_rate_ci95"]),
                _fmt_ci(block["pred_fixed_rate_ci95"]),
                f"{block['ms_corrector_mean']:.0f}",
            ]
        )
    lines += _md_table(
        ["run", "L2 m", "GT safe", "pred fixed", "corrector ms"],
        rows,
    )
    lines += ["", "## Paired heuristic vs QP (calibration, 10 scenes)", ""]
    rows = []
    for metric in ("l2", "ms_checker", "ms_corrector"):
        block = paired[metric]
        rows.append(
            [
                metric,
                f"{block['mean_a']:.3f}",
                f"{block['mean_b']:.3f}",
                _fmt_ci(block),
            ]
        )
    lines += _md_table(
        ["metric", "heuristic", "qp", "diff (95% CI)"], rows
    )
    lines += [
        "",
        f"- fixed McNemar: b01={paired['fixed_mcnemar']['b01']}, "
        f"b10={paired['fixed_mcnemar']['b10']}, "
        f"p={paired['fixed_mcnemar']['p_value']:.3f}",
        f"- pred-safe McNemar: b01={paired['pred_safe_mcnemar']['b01']}, "
        f"b10={paired['pred_safe_mcnemar']['b10']}, "
        f"p={paired['pred_safe_mcnemar']['p_value']:.3f}",
        f"- gate pred fixed McNemar ({gate['n']} scenes): "
        f"b01={gate['fixed_mcnemar']['b01']}, "
        f"b10={gate['fixed_mcnemar']['b10']}, "
        f"p={gate['fixed_mcnemar']['p_value']:.3f}",
        "",
        "## Leave-one-scene-out (mean sensitivity)",
        "",
    ]
    rows = []
    for key, block in payload["leave_one_out"].items():
        rows.append(
            [
                key,
                f"{block['full_mean']:.3f}",
                f"{block['min_mean']:.3f}",
                f"{block['max_mean']:.3f}",
                f"{block['spread']:.3f}",
                block["most_influential_scene"],
            ]
        )
    lines += _md_table(
        [
            "metric",
            "full mean",
            "LOO min",
            "LOO max",
            "spread",
            "most influential scene",
        ],
        rows,
    )
    lines += ["", "## Notes", ""]
    lines += [f"- {note}" for note in payload["notes"]]
    Path(args.md).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.md}")


if __name__ == "__main__":
    main()

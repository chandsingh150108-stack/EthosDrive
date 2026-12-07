"""Build the P3 ML/coverage assets for the pipeline page.

Outputs (under demo/assets and demo/static):
  - assets/cameras_scene6.png   real nuScenes 6-camera contact sheet
  - assets/plan_scene6.png      lanes/agents + raw plan vs ASP repair
  - static/ml_data.js           coverage matrix + scene-6 stats for pipeline.html

Run with the asp-safety env (needs nuscenes-devkit + matplotlib):
    python demo/build_ml_assets.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
STATIC = HERE / "static"
CACHE = HERE / "cache" / "scenes.json"
RULES = ROOT / "rules"
DATA_DIR = Path("C:/data/sets/nuscenes")
SCENE = 6

CAMERA_NAMES = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

FAMILIES = [
    ("speed", "Speed regulation"),
    ("lane", "Lane discipline"),
    ("following", "Following behavior"),
    ("collision", "Collision avoidance"),
    ("traffic", "Traffic control"),
    ("right_of_way", "Right-of-way"),
    ("turning", "Turning rules"),
    ("overtaking", "Overtaking"),
    ("vru", "Pedestrian & cyclist"),
    ("intersection", "Intersection behavior"),
    ("emergency", "Emergency"),
    ("comfort", "Comfort & quality"),
    ("predictive", "Predictive safety"),
    ("environmental", "Environmental"),
    ("complex", "Complex interactions"),
]

FAMILY_OF_HEAD = {
    "urban_speed": "speed",
    "hwy_speed": "speed",
    "variable_zone_speed": "speed",
    "min_hwy_speed": "speed",
    "vru_proximity_speed": "speed",
    "speed_limit": "speed",
    "lane_keeping": "lane",
    "illegal_lane_change": "lane",
    "unsafe_lane_change_gap": "lane",
    "wrong_way": "lane",
    "restricted_lane": "lane",
    "lane_departure": "lane",
    "following_time": "following",
    "following_min_gap": "following",
    "tailgating": "following",
    "queue_oscillation": "following",
    "collision_avoidance": "collision",
    "lateral_clearance": "collision",
    "longitudinal_clearance": "collision",
    "cut_in": "collision",
    "rear_end_risk": "collision",
    "sideswipe_risk": "collision",
    "red_light": "traffic",
    "unsafe_yellow_response": "traffic",
    "green_with_obstacle": "traffic",
    "flashing_red_no_stop": "traffic",
    "flashing_yellow_speed": "traffic",
    "unprotected_turn": "traffic",
    "uncontrolled_priority": "right_of_way",
    "roundabout_entry": "right_of_way",
    "turn_yield": "right_of_way",
    "emergency_yield": "right_of_way",
    "crosswalk_yield": "right_of_way",
    "rtor_no_sign": "turning",
    "rtor_no_stop": "turning",
    "rtor_unclear": "turning",
    "left_turn_across": "turning",
    "u_turn_prohibited": "turning",
    "u_turn_sightline": "turning",
    "late_signal": "turning",
    "turn_radius": "turning",
    "unsafe_overtake": "overtaking",
    "no_passing_zone": "overtaking",
    "no_passing_sightline": "overtaking",
    "right_overtake": "overtaking",
    "overtake_clearance": "overtaking",
    "implied_crosswalk_yield": "vru",
    "school_guard_stop": "vru",
    "bike_lane_encroachment": "vru",
    "blind_spot_maneuver": "vru",
    "sidewalk_encroachment": "vru",
    "queue_cut": "intersection",
    "box_blocking": "intersection",
    "protected_lane_misuse": "intersection",
    "right_turn_ped_yield": "intersection",
    "unsafe_evasion": "emergency",
    "fixed_obstacle_contact": "emergency",
    "construction_lane": "emergency",
    "construction_worker_clearance": "emergency",
    "excess_accel": "comfort",
    "excess_decel": "comfort",
    "lateral_accel": "comfort",
    "lateral_jerk": "comfort",
    "discontinuous_path": "comfort",
    "predicted_collision": "predictive",
    "wet_speed": "environmental",
    "overdriving_headlights": "environmental",
    "low_visibility_speed": "environmental",
    "multiway_priority": "complex",
    "platoon_gap": "complex",
    "merge_negotiation": "complex",
    "wave_amplification": "complex",
}

N1 = {
    "active": [
        "R2.1", "R2.3", "R2.5", "R3.1-R3.4", "R4.1-R4.5", "R9.3*",
        "R9.5", "R12.1-R12.4", "R13.1-R13.4",
    ],
    "silent": [
        "R1.1-R1.5", "R2.2", "R2.4", "R5.1-R5.5", "R6.1-R6.5",
        "R7.1-R7.5", "R8.1-R8.4", "R9.1", "R9.2", "R9.4",
        "R10.1-R10.4", "R11.1-R11.4", "R14.1-R14.4", "R15.1-R15.3",
    ],
    "gated": [
        "R6.4", "R8.4", "R9.4", "R10.2", "R11.1-R11.2",
        "R15.1", "R15.3", "R15.4",
    ],
}


def font(size: int, bold: bool = False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    try:
        return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)
    except OSError:
        return ImageFont.load_default()


def camera_sheet(scene_idx: int) -> str:
    try:
        from src.data_loader import NuScenesLoader

        loader = NuScenesLoader(str(DATA_DIR))
        sample = loader.get_scene_sample(scene_idx)
        images = np.asarray(sample["images"])
        note = f"nuScenes-mini · scene {scene_idx} · 6 cameras @ 704×256"
    except Exception as exc:  # keep the page honest if the dataset is absent
        images = None
        note = f"camera frames unavailable: {type(exc).__name__}"

    width, height = 1480, 450
    sheet = Image.new("RGB", (width, height), (11, 14, 20))
    draw = ImageDraw.Draw(sheet)
    draw.text((24, 10), note, font=font(13), fill=(139, 147, 167))

    if images is None:
        draw.text(
            (24, 200),
            "Run `python demo/build_ml_assets.py` in the asp-safety env with "
            "C:/data/sets/nuscenes.",
            font=font(16),
            fill=(255, 180, 84),
        )
    else:
        tile_w, tile_h = 470, 171
        for index, name in enumerate(CAMERA_NAMES):
            row, col = divmod(index, 3)
            x = 24 + col * (tile_w + 12)
            y = 38 + row * (tile_h + 30)
            image = Image.fromarray(
                np.transpose(images[index], (1, 2, 0))
            ).resize((tile_w, tile_h), Image.LANCZOS)
            sheet.paste(image, (x, y))
            draw.rectangle(
                [x - 1, y - 1, x + tile_w, y + tile_h],
                outline=(46, 56, 74),
                width=1,
            )
            draw.text(
                (x + 6, y + tile_h + 5),
                name.replace("CAM_", ""),
                font=font(12, True),
                fill=(139, 147, 167),
            )
    out = ASSETS / f"cameras_scene{scene_idx}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return str(out)


def plan_plot(scene: dict) -> str:
    map_data = scene["map"]
    fig, ax = plt.subplots(figsize=(12, 7), dpi=140)
    fig.patch.set_facecolor("#0b0e14")
    ax.set_facecolor("#0b0e14")

    for rect in map_data.get("sidewalks", []):
        ax.add_patch(
            Rectangle(
                (rect["x1"], rect["y1"]),
                rect["x2"] - rect["x1"],
                rect["y2"] - rect["y1"],
                facecolor="#1a1f29",
                edgecolor="#2a3242",
                linewidth=0.6,
                alpha=0.6,
            )
        )
    for rect in map_data.get("crosswalks", []):
        ax.add_patch(
            Rectangle(
                (rect["x1"], rect["y1"]),
                rect["x2"] - rect["x1"],
                rect["y2"] - rect["y1"],
                facecolor="#2a2418",
                edgecolor="#ffb454",
                linewidth=0.5,
                alpha=0.45,
            )
        )
    for lane in map_data.get("lanes", []):
        for seg in lane["segments"]:
            ax.plot(
                [seg[0], seg[2]], [seg[1], seg[3]],
                color="#2c3b57", linewidth=max(2.0, lane["width"] * 0.9),
                solid_capstyle="round", alpha=0.55,
            )
            ax.plot(
                [seg[0], seg[2]], [seg[1], seg[3]],
                color="#6f9ad8", linewidth=0.5, linestyle="--", alpha=0.35,
            )
    for inter in map_data.get("intersections", []):
        ax.add_patch(
            Circle(
                (inter["x"], inter["y"]), inter["radius"],
                facecolor="none", edgecolor="#ffb454",
                linewidth=0.8, linestyle="--", alpha=0.5,
            )
        )

    for agent in scene.get("agents", []):
        pts = np.asarray(agent)
        ax.plot(pts[:, 0], pts[:, 1], color="#8b93a7", linewidth=0.8, alpha=0.25)
        ax.scatter(
            pts[-1, 0], pts[-1, 1], s=18, color="#aab4c8", alpha=0.55,
            edgecolors="#dbe2f0", linewidths=0.4,
        )

    gt = np.asarray(scene["gt"])[: len(scene["pred"])]
    raw = np.asarray(scene["pred"])
    fixed = np.asarray(scene["engines"]["heuristic"]["trajectory"])
    ax.plot(
        gt[:, 0], gt[:, 1], color="#8b93a7", linewidth=1.4,
        linestyle="--", label="GT (3 s)",
    )
    ax.plot(raw[:, 0], raw[:, 1], color="#ff5c5c", linewidth=2.6, marker="o",
            markersize=4, label="Neural plan (raw)")
    ax.plot(fixed[:, 0], fixed[:, 1], color="#3ddc97", linewidth=3.0,
            marker="o", markersize=4, label="ASP repair")

    for violation in scene.get("initial_violations", []):
        t = violation.get("time")
        if isinstance(t, int) and 0 <= t < len(raw):
            ax.scatter(
                raw[t, 0], raw[t, 1], s=260, facecolors="none",
                edgecolors="#ff5c5c", linewidths=1.4,
            )

    ego = np.vstack([raw, gt, fixed])
    pad = 8.0
    xmin, xmax = float(ego[:, 0].min() - pad), float(ego[:, 0].max() + pad)
    ymin, ymax = float(ego[:, 1].min() - pad), float(ego[:, 1].max() + pad)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = max(xmax - xmin, ymax - ymin, 24.0) / 2
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x forward (m)", color="#8b93a7")
    ax.set_ylabel("y left (m)", color="#8b93a7")
    ax.tick_params(colors="#8b93a7", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#222a39")
    ax.grid(color="#161d29", linewidth=0.5)
    ax.set_title(
        "Scene 6 · neural proposal (red) vs ASP repair (green)",
        color="#e7ebf3", fontsize=12, loc="left",
    )
    legend = ax.legend(facecolor="#11151e", edgecolor="#222a39", fontsize=9)
    for text in legend.get_texts():
        text.set_color("#e7ebf3")
    fig.tight_layout()
    out = ASSETS / "plan_scene6.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out)


def parsed_heads() -> list[str]:
    heads = set()
    pattern = re.compile(r"^(violation|hazard|warning)\(([a-z][a-zA-Z0-9_]*)", re.M)
    for path in RULES.glob("*.lp"):
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            heads.add(match.group(2))
    return sorted(heads)


def main() -> None:
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    scenes = {scene["idx"]: scene for scene in cache["scenes"]}
    scene = scenes[SCENE]

    camera_sheet(SCENE)
    plan_plot(scene)

    heads = parsed_heads()
    fired = sorted(
        {v["rule"] for item in cache["scenes"] for v in item["initial_violations"]}
    )
    fired_set = set(fired)
    family_counts = {fid: {idx: 0 for idx in scenes} for fid, _ in FAMILIES}
    for item in cache["scenes"]:
        for violation in item["initial_violations"]:
            family = FAMILY_OF_HEAD.get(violation["rule"])
            if family in family_counts:
                family_counts[family][item["idx"]] += 1

    families = []
    for fid, label in FAMILIES:
        members = [h for h in heads if FAMILY_OF_HEAD.get(h) == fid]
        families.append(
            {
                "id": fid,
                "label": label,
                "heads": members,
                "per_scene": [family_counts[fid][idx] for idx in sorted(scenes)],
            }
        )

    engine = scene["engines"]["heuristic"]
    data = {
        "scene": SCENE,
        "scenes": sorted(scenes),
        "cameras_image": "../assets/cameras_scene6.png",
        "plan_image": "../assets/plan_scene6.png",
        "heads_total": len(heads),
        "heads_fired": fired,
        "heads_silent_count": len(heads) - len(fired_set),
        "heads": [
            {"name": head, "fired": head in fired_set,
             "family": FAMILY_OF_HEAD.get(head, "other")}
            for head in heads
        ],
        "families": families,
        "n1": N1,
        "repair": {
            "initial_safe": scene["initial_safe"],
            "initial": sorted({v["rule"] for v in scene["initial_violations"]}),
            "applied_n": engine["applied_n"],
            "applied": engine["applied"],
            "residual": sorted({v["rule"] for v in engine["residual"]}),
            "post_safe": engine["is_safe"],
            "elapsed_ms": engine["elapsed_ms"],
            "l2_before": scene["l2_before"],
            "l2_after": engine["l2_after"],
        },
    }
    out = STATIC / "ml_data.js"
    out.write_text(
        "window.__ML_DATA__ = " + json.dumps(data, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"[ok] {ASSETS / 'cameras_scene6.png'}")
    print(f"[ok] {ASSETS / 'plan_scene6.png'}")
    print(f"[ok] {out} ({len(heads)} heads, {len(fired)} fired)")


if __name__ == "__main__":
    sys.exit(main())

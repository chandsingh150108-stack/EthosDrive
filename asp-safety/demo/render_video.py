"""Render the opening split-screen video from frozen CARLA S3 runs.

CPU-only: reads two frozen run JSONs (shield off vs heuristic) and draws a
top-down replay with trails, the scripted cut-in hazard, ASP findings, the
correction count, and the collision event. Encodes MP4/GIF with ffmpeg.

Usage (from asp-safety/):
    python demo/render_video.py
    python demo/render_video.py --t0 2 --t1 14 --fps 15
"""

from __future__ import annotations

import argparse
import bisect
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
DEFAULT_OFF = (
    ROOT / "experiments" / "runs" / "_view_demo"
    / "S3_1_off_20261023_004130.json"
)
DEFAULT_SHIELD = (
    ROOT / "experiments" / "runs" / "_view_demo"
    / "S3_1_heuristic_20261023_004500.json"
)

DT = 0.05
W, H = 1600, 900
BG = (11, 14, 20, 255)
PANEL = (17, 21, 30, 255)
BORDER = (34, 42, 57, 255)
TEXT = (231, 235, 243, 255)
MUTED = (139, 147, 167, 255)
RED = (255, 92, 92, 255)
GREEN = (61, 220, 151, 255)
AMBER = (255, 180, 84, 255)
ROAD = (22, 27, 37, 255)
LANE = (58, 70, 92, 255)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    path = Path("C:/Windows/Fonts") / name
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


F_TITLE = font(30, True)
F_SUB = font(15)
F_PANEL = font(20, True)
F_BODY = font(15)
F_SMALL = font(13)
F_BIG = font(42, True)
F_MONO = font(14)


def load_run(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    ticks = [
        (float(t["tick"]) * DT, float(t["x"]), float(t["y"]), float(t.get("v", 0.0)))
        for t in data.get("tick_series", [])
    ]
    times = [t[0] for t in ticks]
    data["_ticks"] = ticks
    data["_times"] = times
    return data


def sample(run: dict, t: float):
    ticks = run["_ticks"]
    times = run["_times"]
    if not ticks:
        return None
    index = bisect.bisect_right(times, t) - 1
    if index < 0:
        return ticks[0]
    return ticks[index]


def trail(run: dict, t: float, stride: int = 6):
    return [(x, y) for (ts, x, y, _) in run["_ticks"] if ts <= t][::stride]


def latest_row(run: dict, t: float) -> dict | None:
    best = None
    for row in run.get("rows", []):
        if float(row.get("sim_s", -1)) <= t:
            best = row
    return best


class View:
    def __init__(self, rect, xmin=-64.0, xmax=-40.0, ymin=60.0, ymax=101.0):
        self.x0, self.y0, self.x1, self.y1 = rect
        self.xmin, self.xmax = xmin, xmax
        self.ymin, self.ymax = ymin, ymax
        pw = self.x1 - self.x0
        ph = self.y1 - self.y0
        self.scale = min(pw / (self.ymax - self.ymin), ph / (self.xmax - self.xmin))
        self.cx = (self.x0 + self.x1) / 2
        self.cy = (self.y0 + self.y1) / 2
        self.midy = (self.ymin + self.ymax) / 2
        self.midx = (self.xmin + self.xmax) / 2

    def pt(self, x: float, y: float):
        sx = self.cx + (y - self.midy) * self.scale
        sy = self.cy + (x - self.midx) * self.scale
        return (sx, sy)


def draw_road(draw: ImageDraw.ImageDraw, view: View):
    left = view.pt(-58, view.ymin)[0]
    right = view.pt(-46, view.ymin)[0]
    top = view.pt(view.xmin, view.ymax)[1]
    bottom = view.pt(view.xmax, view.ymin)[1]
    draw.rectangle(
        [view.pt(-60, view.ymin)[0], top, view.pt(-44, view.ymin)[0], bottom],
        fill=(26, 31, 41, 255),
    )
    draw.rectangle([left, top, right, bottom], fill=ROAD)
    for x in (-58, -55.5, -48.5, -46):
        p0 = view.pt(x, view.ymin)
        p1 = view.pt(x, view.ymax)
        draw.line([p0, p1], fill=(96, 110, 134, 160), width=2)
    for y in range(62, 102, 4):
        p0 = view.pt(-52.1, y)
        p1 = view.pt(-52.1, y + 2)
        draw.line([p0, p1], fill=(255, 210, 120, 120), width=2)
    draw.text(view.pt(-57.6, 61.5), "S3 route", font=F_SMALL, fill=MUTED)


def draw_panel(
    img: Image.Image,
    rect,
    run: dict,
    t: float,
    title: str,
    accent,
    shield: bool,
    collision_time: float | None,
):
    draw = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle(rect, radius=14, fill=PANEL, outline=BORDER, width=1)
    draw.text((x0 + 18, y0 + 12), title, font=F_PANEL, fill=accent)
    draw.text((x0 + 18, y0 + 40), "S3 cut-in · seed 1 · Town10", font=F_SMALL, fill=MUTED)

    inner = (x0 + 18, y0 + 70, x1 - 18, y1 - 86)
    view = View(inner)
    draw_road(draw, view)

    hazard = view.pt(-52.1, 97.8)
    hw = max(8, 1.0 * view.scale)
    hh = max(12, 2.2 * view.scale)
    draw.rounded_rectangle(
        [hazard[0] - hw, hazard[1] - hh, hazard[0] + hw, hazard[1] + hh],
        radius=4,
        fill=(255, 180, 84, 90),
        outline=AMBER,
        width=2,
    )
    draw.text((x0 + 18, y0 + 92), "hazard: cut-in NPC", font=F_SMALL, fill=AMBER)

    pts = trail(run, t)
    if len(pts) >= 2:
        screen = [view.pt(x, y) for (x, y) in pts]
        draw.line(
            screen,
            fill=(accent[0], accent[1], accent[2], 150),
            width=5,
            joint="curve",
        )
    pos = sample(run, t)
    if pos is not None:
        _, x, y, v = pos
        sx, sy = view.pt(x, y)
        draw.rounded_rectangle(
            [sx - 9, sy - 5, sx + 9, sy + 5],
            radius=4,
            fill=accent,
            outline=TEXT,
            width=2,
        )
        draw.text((sx + 14, sy - 8), f"{v:.1f} m/s", font=F_SMALL, fill=TEXT)

    row = latest_row(run, t)
    n_viol = len(row.get("violations", [])) if row else 0
    n_corr = int(row.get("corrections_applied_count", 0)) if row else 0
    status_y = y1 - 74
    draw.text((x0 + 18, status_y), f"ASP findings: {n_viol}", font=F_BODY, fill=TEXT)
    draw.text((x0 + 190, status_y), f"Corrections: {n_corr}", font=F_BODY, fill=TEXT)
    if shield:
        note = "shield holds behind the cut-in — no collision"
        draw.text((x0 + 18, status_y + 24), note, font=F_BODY, fill=GREEN)
    else:
        note = "no shield: executes the raw plan"
        draw.text((x0 + 18, status_y + 24), note, font=F_BODY, fill=RED)

    if (not shield) and collision_time is not None and t >= collision_time:
        draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y0 + 84], fill=(64, 16, 22, 255))
        draw.rounded_rectangle(rect, radius=14, outline=RED, width=3)
        draw.text((x0 + 18, y0 + 12), title, font=F_PANEL, fill=TEXT)
        draw.text((x0 + 220, y0 + 10), "COLLISION", font=F_BIG, fill=RED)
        draw.text(
            (x0 + 222, y0 + 60),
            f"at {collision_time:.2f} s",
            font=F_BODY,
            fill=TEXT,
        )
    elif shield and t >= 8.0:
        draw.text((x1 - 188, y0 + 14), "SHIELD ACTIVE", font=F_PANEL, fill=GREEN)
        draw.text((x1 - 188, y0 + 40), "holds the plan", font=F_SMALL, fill=MUTED)


def render_frame(off: dict, shield: dict, t: float, collision_time: float) -> Image.Image:
    img = Image.new("RGBA", (W, H), BG)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.text((40, 24), "ASP Safety Shield — Cut-in Replay", font=F_TITLE, fill=TEXT)
    draw.text(
        (42, 64),
        "Same frozen CARLA scenario, two engines. The neural/lane plan proposes; "
        "ASP audits and repairs.",
        font=F_SUB,
        fill=MUTED,
    )
    draw.text((W - 470, 28), "S37 Gate A · frame-corrected", font=F_BODY, fill=TEXT)
    draw.text((W - 470, 50), "S3_1 runs · frozen 2026-10-23", font=F_SMALL, fill=MUTED)

    draw_panel(
        img, (20, 104, 790, 806), off, t, "NO SHIELD", RED, False, collision_time
    )
    draw_panel(
        img, (810, 104, 1580, 806), shield, t, "HEURISTIC SHIELD", GREEN, True, None
    )

    bar_x0, bar_x1, bar_y = 40, W - 40, 850
    draw.rounded_rectangle(
        [bar_x0, bar_y, bar_x1, bar_y + 12], radius=6, fill=(30, 38, 52, 255)
    )
    t0, t1 = 2.0, 14.0
    frac = max(0.0, min(1.0, (t - t0) / (t1 - t0)))
    draw.rounded_rectangle(
        [bar_x0, bar_y, bar_x0 + (bar_x1 - bar_x0) * frac, bar_y + 12],
        radius=6,
        fill=GREEN,
    )
    draw.text((bar_x0, bar_y - 24), f"sim time {t:5.2f} s", font=F_MONO, fill=TEXT)
    draw.text((bar_x1 - 190, bar_y - 24), "collision @ 10.15 s", font=F_MONO, fill=RED)
    return img


def encode(frames_dir: Path, out_mp4: Path, fps: int):
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)

    stride = max(1, fps // 10)
    frames = sorted(frames_dir.glob("frame_*.png"))[::stride]
    gif_frames = [
        Image.open(path).convert("RGB").resize((800, 450), Image.LANCZOS)
        for path in frames
    ]
    if gif_frames:
        gif_frames[0].save(
            out_mp4.with_suffix(".gif"),
            save_all=True,
            append_images=gif_frames[1:],
            duration=100,
            loop=0,
            optimize=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off", type=Path, default=DEFAULT_OFF)
    parser.add_argument("--shield", type=Path, default=DEFAULT_SHIELD)
    parser.add_argument("--out", type=Path, default=ASSETS / "opening_s3.mp4")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--t0", type=float, default=2.0)
    parser.add_argument("--t1", type=float, default=14.0)
    parser.add_argument("--keep-frames", action="store_true")
    args = parser.parse_args()

    off = load_run(args.off)
    shield = load_run(args.shield)
    events = off.get("collision_events") or []
    collision_time = float(events[0]["sim_s"]) if events else None
    if collision_time is None:
        raise SystemExit("off run has no collision event")

    frames_dir = ASSETS / "frames_tmp"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    n = max(1, int(round((args.t1 - args.t0) * args.fps)))
    poster_t = min(args.t1, collision_time + 0.4)
    poster_i = int(round((poster_t - args.t0) / (args.t1 - args.t0) * (n - 1)))
    for i in range(n):
        t = args.t0 + (args.t1 - args.t0) * i / max(1, n - 1)
        img = render_frame(off, shield, t, collision_time)
        img.convert("RGB").save(frames_dir / f"frame_{i:04d}.png")
        if i == poster_i:
            img.convert("RGB").save(ASSETS / "opening_s3_poster.png")
    print(f"[ok] {n} frames")
    encode(frames_dir, args.out, args.fps)
    print(f"[ok] wrote {args.out}")
    print(f"[ok] wrote {args.out.with_suffix('.gif')}")
    print(f"[ok] poster {ASSETS / 'opening_s3_poster.png'}")
    if not args.keep_frames:
        shutil.rmtree(frames_dir)


if __name__ == "__main__":
    main()

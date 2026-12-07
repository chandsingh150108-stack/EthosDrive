"""Record a backup walkthrough of the dashboard (CPU-only).

Starts the local Flask server, captures a sequence of dashboard states with
headless Chrome, and assembles an MP4 + GIF under demo/assets/. This is the
fallback for the live demo; it needs Chrome but no GPU or CARLA.

Usage (from asp-safety/):
    python demo/render_walkthrough.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

STATES = [
    ("replay_scene6", "?scene=6", 3.0),
    ("raw_only", "?scene=6&view=raw", 2.0),
    ("shielded_only", "?scene=6&view=shielded", 2.0),
    ("qp_scene3", "?scene=3&engine=qp&t=2", 2.5),
    ("giveup_scene0", "?scene=0", 2.5),
    (
        "playground",
        "?scene=6&mode=playground&points=4,-2,7,-3,10,-2,13,-1,16,0",
        4.0,
    ),
]


def find_chrome() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("Chrome/Chromium not found; install it or capture manually.")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_health(port: int, timeout: float = 25.0) -> None:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/api/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("demo server did not become ready")


def capture(chrome: str, url: str, out: Path, profile: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--window-size=1600,900",
        "--virtual-time-budget=9000",
        f"--user-data-dir={profile}",
        f"--screenshot={out}",
        url,
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        for _ in range(120):
            if out.exists() and out.stat().st_size > 0:
                return
            time.sleep(0.5)
        raise RuntimeError(f"screenshot not produced: {url}")
    finally:
        if proc.poll() is None:
            if sys.platform.startswith("win"):
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                )
            else:
                proc.terminate()


def encode(states: list[tuple[Path, float]], out_mp4: Path) -> None:
    frames_dir = ASSETS / "walk_tmp"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    index = 0
    for path, hold in states:
        image = Image.open(path).convert("RGB")
        for _ in range(max(1, int(round(hold * 10)))):
            image.save(frames_dir / f"frame_{index:04d}.png")
            index += 1
    cmd = [
        "ffmpeg", "-y", "-framerate", "10",
        "-i", str(frames_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    shutil.rmtree(frames_dir)

    gif_frames = [
        Image.open(path).convert("RGB").resize((800, 450), Image.LANCZOS)
        for path, _ in states
    ]
    durations = [int(round(hold * 1000)) for _, hold in states]
    gif_frames[0].save(
        out_mp4.with_suffix(".gif"),
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ASSETS / "dashboard_walkthrough.mp4")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()

    chrome = find_chrome()
    port = args.port or free_port()
    profile_root = Path(tempfile.mkdtemp(prefix="aspdemo_"))
    server = subprocess.Popen(
        [sys.executable, "demo/server.py", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_health(port)
        captured: list[tuple[Path, float]] = []
        for name, query, hold in STATES:
            url = f"http://127.0.0.1:{port}/dashboard.html{query}"
            out = ASSETS / "walk_states" / f"{name}.png"
            print(f"[capture] {name} ...", flush=True)
            capture(chrome, url, out, profile_root / name)
            captured.append((out, hold))
        encode(captured, args.out)
        print(f"[ok] wrote {args.out}")
        print(f"[ok] wrote {args.out.with_suffix('.gif')}")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
        shutil.rmtree(profile_root, ignore_errors=True)


if __name__ == "__main__":
    main()

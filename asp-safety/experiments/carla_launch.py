"""CARLA server launcher (P25-A).

Launch / reuse / kill the CARLA 0.9.15 server.

Usage:
    python experiments/carla_launch.py                 # reuse-or-launch, startup map
    python experiments/carla_launch.py --map Town10HD_Opt
    python experiments/carla_launch.py --kill          # kill stale servers, exit
    python experiments/carla_launch.py --windowed --quality Epic

Quality: 0.9.15 has exactly two tiers, Low (default here; shadows and
postprocess off, 50 m draw distance) and Epic (full detail). When the
server already answers on :2000 the flags are moot (reuse path).

Set CARLA_HOME to override the install location (defaults: Windows
C:\\CARLA, POSIX ~/CARLA_0.9.15).
"""

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SERVER_PORT = 2000


def resolve_carla_paths() -> tuple[str, str]:
    """Return (executable, working directory) for the local CARLA server.

    CARLA_HOME overrides the default install location. On Windows the
    executable may sit either directly in CARLA_HOME or under
    WindowsNoEditor/; on POSIX the launcher is CarlaUE4.sh in CARLA_HOME.
    """
    env_home = os.environ.get("CARLA_HOME")
    if sys.platform == "win32":
        roots = [Path(env_home)] if env_home else [Path(r"C:\CARLA")]
        candidates = []
        for root in roots:
            candidates.extend(
                [root / "WindowsNoEditor" / "CarlaUE4.exe", root / "CarlaUE4.exe"]
            )
    else:
        root = (
            Path(env_home).expanduser()
            if env_home
            else Path.home() / "CARLA_0.9.15"
        )
        candidates = [root / "CarlaUE4.sh"]
    for exe in candidates:
        if exe.is_file():
            return str(exe), str(exe.parent)
    checked = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"CARLA server not found (checked: {checked}); install CARLA 0.9.15 "
        "or set CARLA_HOME to the CARLA root directory"
    )


def port_open(port: int = SERVER_PORT, timeout: float = 2.0) -> bool:
    s = socket.socket()
    s.settimeout(timeout)
    try:
        s.connect(("localhost", port))
        s.close()
        return True
    except OSError:
        return False


def kill_stale_servers() -> bool:
    """Kill every CarlaUE4 server process; call before a fresh run."""
    killed = False
    if sys.platform == "win32":
        images = ("CarlaUE4.exe", "CarlaUE4-Win64-Shipping.exe")
        for image in images:
            r = subprocess.run(
                ["taskkill", "/F", "/IM", image],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                killed = True
    else:
        # The bracketed first character keeps pkill from matching the
        # pkill command line (or a shell wrapper echoing the pattern).
        r = subprocess.run(
            ["pkill", "-f", r"[C]arlaUE4-Linux-Shipping"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            killed = True
    if killed:
        print("killed stale CarlaUE4 server process(es)", flush=True)
        time.sleep(5)
    else:
        print("no stale CarlaUE4 server processes to kill", flush=True)
    for _ in range(20):
        if not port_open():
            return killed
        time.sleep(3)
        print("waiting for :2000 to drain...", flush=True)
    return killed


def launch_server(
    map_name: str | None = None,
    poll_s: int = 10,
    max_polls: int = 60,
    quality: str = "Low",
    windowed: bool = False,
    stream_pool: int | None = None,
    graphics_adapter: int | None = None,
) -> bool:
    """Start the server unless one already answers on :2000.

    map_name: bare asset name (Town10HD_Opt) or full /Game/... path.
    Default None keeps the startup map.

    quality: "Low" (default) or "Epic" -- the only two 0.9.15 tiers.
    windowed: render to a visible window (default offscreen saves VRAM
    and is what every harness run uses). Resolution 1280x720.
    stream_pool: trim UE4 r.Streaming.PoolSize (MB) via -ExecCmds
    (fallback knob when Epic windowed approaches the VRAM gate).
    """
    if port_open():
        print("server already responding on :2000; reusing", flush=True)
        return True
    exe, work = resolve_carla_paths()
    args = [exe, f"-quality-level={quality}"]
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    if stream_pool is not None:
        args.append(f'-ExecCmds="r.Streaming.PoolSize {stream_pool}"')
    if windowed:
        args += ["-windowed", "-ResX=1280", "-ResY=720"]
    else:
        args.append("-RenderOffScreen")
        if sys.platform != "win32":
            args.append("-nosound")
    if map_name:
        if not map_name.startswith("/Game/"):
            map_name = f"/Game/Carla/Maps/{map_name}"
        args.insert(1, map_name)
    print(f"launching {' '.join(args)} ...", flush=True)
    if sys.platform == "win32":
        subprocess.Popen(args, cwd=work)
    else:
        log_path = Path(tempfile.gettempdir()) / "carla_server.log"
        log_file = open(log_path, "ab")
        try:
            proc = subprocess.Popen(
                args,
                cwd=work,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_file.close()
        print(f"server pid {proc.pid}, log: {log_path}", flush=True)
    for i in range(max_polls):
        if port_open():
            print(f"port open after {i * poll_s}s", flush=True)
            return True
        time.sleep(poll_s)
    print("port never opened", flush=True)
    return False


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", default=None, help="map to start the server with")
    p.add_argument(
        "--kill",
        action="store_true",
        help="kill stale CarlaUE4 server processes and exit",
    )
    p.add_argument(
        "--quality",
        default="Low",
        choices=["Low", "Epic"],
        help="render tier; 0.9.15 offers Low and Epic only",
    )
    p.add_argument(
        "--windowed",
        action="store_true",
        help="render to a visible window instead of off-screen",
    )
    p.add_argument(
        "--stream-pool",
        type=int,
        default=None,
        help="UE4 r.Streaming.PoolSize in MB (VRAM trim knob)",
    )
    p.add_argument(
        "--graphics-adapter",
        type=int,
        default=None,
        help="UE4 -graphicsadapter index (0/1); use to avoid the iGPU",
    )
    a = p.parse_args()
    if a.kill:
        sys.exit(0 if kill_stale_servers() else 1)
    sys.exit(
        0
        if launch_server(
            a.map,
            quality=a.quality,
            windowed=a.windowed,
            stream_pool=a.stream_pool,
            graphics_adapter=a.graphics_adapter,
        )
        else 1
    )

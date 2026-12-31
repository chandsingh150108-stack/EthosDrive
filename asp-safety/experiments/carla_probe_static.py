"""Live CARLA static-obstacle probe (Stage 2 static obstacles).

Read-only probe used to justify the environment-object allowlist and
bounding-box conversion in ``carla_context.build_static_obstacle_context``.

Run against a live server on Town10HD_Opt:

    python experiments/carla_launch.py --map Town10HD_Opt
    python experiments/carla_probe_static.py
    python experiments/carla_launch.py --kill || true

Observed on CARLA 0.9.15 / Town10HD_Opt (2026-12-31):

* ``world.get_environment_objects(CityObjectLabel.Any)`` returned 66,599
  EnvironmentObjects.  Type distribution: Vegetation 62,581; Poles 880;
  Buildings 781; Static 667; Dynamic 511; Sidewalks 287; Other 287;
  Fences 148; TrafficSigns 147; RoadLines 64; TrafficLight 62; Roads 35;
  Walls 34; Car 29; Terrain 23; NONE 19; Ground 15; Motorcycle 9;
  Water 6; Bicycle 5; Truck 5; RailTrack 4.
* ``world.get_actors()`` returned only traffic lights/signs and the
  spectator (23 actors, no ``static.*`` actors): mapped static props are
  environment objects, not actors.
* Pre-fix S1 static-pole collision (-33.0, 144.2) sits on the world AABB
  of ``BP_StreetLight_simple78_SM_2`` (type Poles, extent 1.92x0.22x3.88).
* Pre-fix S3 static-pole collision (112.1, 42.2) sits at the front of the
  ego's southbound pose against ``BP_StreetLight_simple55_SM_3`` (type
  Poles, extent 1.92x0.22x3.88).
* ``static.motorcycle`` maps to type ``Motorcycle`` (9 parked props, e.g.
  ``SM_Harley*``/``SM_Vespa*``); parked vehicles are Car 29/Truck 5/
  Bicycle 5.  Road surface/ground/sidewalk/terrain/vegetation/buildings
  are separate labels and are excluded by the allowlist.
* EnvironmentObject.bounding_box.location/rotation are world-frame;
  standard Actor.bounding_box is actor-local (the actor fallback applies
  the actor transform matrix before converting corners to planner-ego).

Stage 3 probe-fix findings (2026-12-31, same live server):

* Static-obstacle holds in `/data/eval/carla_stage3/runs` were caused by
  (a) overhead-only Pole components whose bbox bottom is 4.2--13.7 m
  above the road (traffic-light arms such as ``..._Poles_9/10`` at
  z=[4.22,6.73], streetlight luminaires at z=7.69, highway fixtures),
  and (b) ground-reaching streetlight meshes whose bbox bundles the
  overhead arm (extent 1.92x0.22 m): the 2D footprint spans 3.84 m
  across the lane while the actual vertical shaft is at the object
  transform origin.  ``world.cast_ray`` at z=0.3--4.5 m hits only the
  transform origin (radius ~0.1--0.15 m); the arm is visible only at
  z~7.5 m.  ``build_static_obstacle_context`` now drops objects whose
  bbox bottom is above ego_z + 2.0 m and collapses arm-like Pole boxes
  to a 0.25 m half-extent footprint at the transform origin when that
  origin lies inside the bbox.  Power-line segments (extent <=0.56 m)
  keep their tight bbox unchanged.
* All 39 parked Car/Truck/Bicycle environment props are >=2.9 m from a
  driving-lane centreline (lane half-width 1.75 m); their rotated long
  AABBs clipped the lane on curves (S1_4/S3_4/S4_4).  They were removed
  from the allowlist (dynamic vehicles remain in the agent context).
  Motorcycle props stay allowlisted (static.motorcycle case).
"""

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from carla_context import (  # noqa: E402
    POLE_ARM_EXTENT_M,
    STATIC_EGO_HEIGHT_M,
    STATIC_HAZARD_LABELS,
    _horizontal_point_in_obb,
    _label_name,
)

DEFAULT_LOCATIONS = [
    ("S1_pole_collision", -33.0, 144.2),
    ("S3_pole_collision", 112.1, 42.2),
]


def _world_aabb(obj):
    bb = obj.bounding_box
    c = bb.location
    e = bb.extent
    yaw = math.radians(getattr(getattr(bb, "rotation", None), "yaw", 0.0))
    ca, sa = math.cos(yaw), math.sin(yaw)
    xs, ys = [], []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        dx, dy = sx * abs(e.x), sy * abs(e.y)
        xs.append(c.x + ca * dx - sa * dy)
        ys.append(c.y + sa * dx + ca * dy)
    return min(xs), min(ys), max(xs), max(ys)


def probe(world, locations, radius):
    import carla

    env_objs = world.get_environment_objects(carla.CityObjectLabel.Any)
    type_counts = Counter(_label_name(o.type) for o in env_objs)
    print(f"environment_objects={len(env_objs)}")
    print("type_counts=" + repr(dict(sorted(type_counts.items()))))

    actors = list(world.get_actors())
    static_actors = [
        a for a in actors if str(getattr(a, "type_id", "")).startswith("static")
    ]
    print(f"actors={len(actors)} static_actors={len(static_actors)}")
    print(
        "actor_types="
        + repr(dict(sorted(Counter(a.type_id for a in actors).items())))
    )

    hazards = [o for o in env_objs if _label_name(o.type) in STATIC_HAZARD_LABELS]
    print(f"allowlisted_environment_objects={len(hazards)}")

    for name, px, py in locations:
        print(f"near {name} ({px:.1f}, {py:.1f}) radius={radius:.1f}:")
        near = []
        for o in env_objs:
            loc = o.transform.location
            d = math.hypot(loc.x - px, loc.y - py)
            if d > radius:
                continue
            aabb = _world_aabb(o)
            if d > 5.0 and _label_name(o.type) not in STATIC_HAZARD_LABELS:
                continue
            near.append((d, o, aabb))
        for d, o, aabb in sorted(near, key=lambda r: (r[0], r[1].name)):
            bb = o.bounding_box
            loc = o.transform.location
            z0 = bb.location.z - abs(bb.extent.z)
            z1 = bb.location.z + abs(bb.extent.z)
            ex, ey = abs(bb.extent.x), abs(bb.extent.y)
            tag = ""
            if _label_name(o.type) == "Poles":
                if z0 > STATIC_EGO_HEIGHT_M:
                    tag = " [overhead-dropped]"
                elif max(ex, ey) > POLE_ARM_EXTENT_M:
                    inside = _horizontal_point_in_obb(
                        loc.x,
                        loc.y,
                        (bb.location.x, bb.location.y, bb.location.z),
                        bb.rotation.yaw,
                        ex,
                        ey,
                    )
                    tag = (
                        f" [armlike base_anchor={'transform' if inside else 'bbox'}]"
                    )
            print(
                f"  d={d:5.1f} id={o.id} type={_label_name(o.type)} "
                f"name={o.name} loc=({loc.x:.2f},{loc.y:.2f},{loc.z:.2f}) "
                f"bbox=({bb.location.x:.2f},{bb.location.y:.2f},"
                f"{bb.location.z:.2f}) "
                f"extent=({bb.extent.x:.2f},{bb.extent.y:.2f},"
                f"{bb.extent.z:.2f}) yaw={bb.rotation.yaw:.1f} "
                f"z=[{z0:.2f},{z1:.2f}] "
                f"world_aabb=({aabb[0]:.2f},{aabb[1]:.2f},"
                f"{aabb[2]:.2f},{aabb[3]:.2f}){tag}"
            )
    return env_objs, static_actors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town10HD_Opt")
    parser.add_argument("--radius", type=float, default=25.0)
    parser.add_argument(
        "--locations",
        default=None,
        help="semicolon list name,x,y; default S1/S3 collision points",
    )
    args = parser.parse_args(argv)

    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    print(f"map={world.get_map().name}")
    if args.map and not world.get_map().name.endswith(args.map):
        print(f"warning: expected map {args.map}, server runs {world.get_map().name}")

    locations = list(DEFAULT_LOCATIONS)
    if args.locations:
        locations = []
        for spec in args.locations.split(";"):
            name, xs, ys = spec.split(",")
            locations.append((name, float(xs), float(ys)))
    probe(world, locations, args.radius)
    return 0


if __name__ == "__main__":
    sys.exit(main())

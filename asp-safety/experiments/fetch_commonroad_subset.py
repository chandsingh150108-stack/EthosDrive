"""Fetch a small, diverse official CommonRoad subset (S38).

The CommonRoad scenario database is a separate, sign-in-gated download on
commonroad.in.tum.de. The TUM-AVS ``PlannerForge-Scenarios`` corpus on
Hugging Face redistributes those scenarios unchanged and supports
per-file downloads, so this helper fetches a handful without pulling the
~890 MB corpus.

Downloaded files are plain CommonRoad XML, consumed by
``experiments/commonroad_benchmark.py --scenarios <dir>``.

Usage (from asp-safety/, in the asp-safety env):

    python experiments/fetch_commonroad_subset.py --out C:\\data\\commonroad_s38
    python experiments/fetch_commonroad_subset.py --out DIR --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = "TUM-AVS/PlannerForge-Scenarios"
PREFERRED = [
    "scenarios/DEU_Muc-2_1_T-1.xml",
    "scenarios/USA_Lanker-1_4_T-1.xml",
    "scenarios/ESP_Barcelona-37_31_T-1.xml",
    "scenarios/DEU_Weimar-71_1_T-4.xml",
    "scenarios/GRC_NeaSmyrni-26_1_T-8.xml",
]


def _pick(files, count: int, preferred):
    chosen = [f for f in preferred if f in files]
    countries = {Path(f).name[:3] for f in chosen}
    for f in files:
        if len(chosen) >= count:
            break
        country = Path(f).name[:3]
        if f not in chosen and country not in countries:
            chosen.append(f)
            countries.add(country)
    for f in files:
        if len(chosen) >= count:
            break
        if f not in chosen:
            chosen.append(f)
    return chosen[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=r"C:\data\commonroad_s38")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--preferred", default=",".join(PREFERRED))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", default="manifest.json")
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except Exception:
        print(
            "huggingface_hub is not installed; pip install huggingface_hub "
            "or add it from requirements-s38.txt",
            file=sys.stderr,
        )
        return 2

    files = [
        f
        for f in list_repo_files(args.repo, repo_type="dataset")
        if f.startswith("scenarios/") and f.endswith(".xml")
    ]
    if not files:
        print(f"no scenarios in {args.repo}", file=sys.stderr)
        return 2
    preferred = [p.strip() for p in args.preferred.split(",") if p.strip()]
    chosen = _pick(files, args.count, preferred)
    print(f"{args.repo}: {len(files)} scenarios; selected {len(chosen)}")
    for f in chosen:
        print(" ", f)
    if args.dry_run:
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for f in chosen:
        src = hf_hub_download(args.repo, f, repo_type="dataset")
        dst = out / Path(f).name
        shutil.copyfile(src, dst)
        manifest.append({"file": Path(f).name, "bytes": dst.stat().st_size})
        print(f"  {dst.name}  {dst.stat().st_size} bytes")
    (out / args.manifest).write_text(
        json.dumps({"repo": args.repo, "files": manifest}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {out} ({len(manifest)} scenarios)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

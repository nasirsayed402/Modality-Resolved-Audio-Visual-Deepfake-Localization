# Author: nasir
# Date: 2026-08-09 05:08:55
import argparse
import collections
import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAPPING = {"RealVideo-RealAudio": 0, "RealVideo-FakeAudio": 1, "FakeVideo-RealAudio": 2, "FakeVideo-FakeAudio": 3}

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--per-category", type=int, default=50)
a = ap.parse_args()
root = Path(a.root)
by = collections.defaultdict(list)
for path in root.rglob("*.mp4"):
    category = next((part for part in path.parts if part in MAPPING), None)
    if category:
        by[category].append(path)
rng = random.Random(6106)
selected = [(p, c) for c, paths in sorted(by.items()) for p in rng.sample(paths, min(a.per_category, len(paths)))]
with (HERE / "fakeavceleb_eval_ids.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["video_id", "category", "class_id"])
    w.writerows((p.relative_to(root).as_posix(), c, MAPPING[c]) for p, c in selected)
print(f"fakeavceleb_eval_ids.csv: {len(selected)} rows")

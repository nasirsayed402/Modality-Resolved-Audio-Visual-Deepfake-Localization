# Author: nasir
# Date: 2026-08-03 05:23:03
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import nbload

ap = argparse.ArgumentParser()
ap.add_argument("--lavdf", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--cache", default="feature_cache")
ap.add_argument("--test-per-class", type=int, default=100)
a = ap.parse_args()
p4, p6 = nbload.phase4(a.results, a.lavdf)
raw = torch.load(Path(a.results) / "phase_5_optimization/selected_model.pt", map_location="cpu", weights_only=True)
p4.T = raw["configuration"]["bins"]
p6.set_seed(p6.SEEDS[0])
rows, _ = p4.load_records()
test, _ = p4.choose([r for r in rows if r["split"] == "test"], {"test": a.test_per_class})
cache = Path(a.cache)
cache.mkdir(parents=True, exist_ok=True)
out = REPO / "masks/reference"
out.mkdir(parents=True, exist_ok=True)
n = 0
for r in test:
    if r["cls"] != 2:
        continue
    _, _, _, _, _, mask, valid = p4.extract(r, cache)
    for t in range(p4.T):
        mid = (t + .5) * r["duration"] / p4.T
        if valid[t] and any(s <= mid < e for s, e in r["periods"]):
            cv2.imwrite(str(out / f"{Path(r['path']).stem}_bin{t:02d}.png"), (np.asarray(mask[t]) >= .5).astype(np.uint8) * 255)
            n += 1
print(f"saved {n} reference masks to {out}")

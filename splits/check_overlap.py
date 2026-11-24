# Author: nasir
# Date: 2026-07-20 19:52:14
import itertools
import sys
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent
full = {s: pd.read_csv(D / f"lavdf_{s}_ids.csv") for s in ("train", "dev", "test")}
bad = 0
for a, b in itertools.combinations(full, 2):
    n = len(set(full[a].video_id) & set(full[b].video_id))
    o = len(set(full[a].original.dropna()) & set(full[b].original.dropna()))
    bad += n + o
    print(f"{a} vs {b}: {n} shared videos, {o} shared source identities")
for s in full:
    p = D / f"lavdf_{s}_sampled_ids.csv"
    if p.is_file():
        n = len(set(pd.read_csv(p).video_id) - set(full[s].video_id))
        bad += n
        print(f"{s} sampled IDs outside {s} split: {n}")
sp, te = D / "lavdf_spatial_test_ids.csv", D / "lavdf_test_sampled_ids.csv"
if sp.is_file() and te.is_file():
    n = len(set(pd.read_csv(sp).video_id) - set(pd.read_csv(te).video_id))
    bad += n
    print(f"spatial-test IDs outside sampled test: {n}")
print("PASS" if bad == 0 else "FAIL")
sys.exit(int(bad > 0))

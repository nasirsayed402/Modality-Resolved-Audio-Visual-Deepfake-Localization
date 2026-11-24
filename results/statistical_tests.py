# Author: nasir
# Date: 2026-07-17 05:50:44
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--scores", default=str(REPO / "logs/phase6/per_seed_test_scores.csv"))
ap.add_argument("--pred-dir", default=str(REPO / "predictions"))
ap.add_argument("--comparator", help="variant name as in prediction file names, e.g. without_temporal_context")
ap.add_argument("--out", default=str(REPO / "results/statistical_tests.csv"))
a = ap.parse_args()

rows = []
d = pd.read_csv(a.scores)
for c in [c for c in d.columns if c not in ("seed", "dev_cutoff", "checkpoint")]:
    x = pd.to_numeric(d[c], errors="coerce").dropna().to_numpy(float)
    if not len(x):
        continue
    m = x.mean()
    sd = x.std(ddof=1) if len(x) > 1 else None
    h = 4.303 * sd / math.sqrt(3) if len(x) == 3 else 12.706 * sd / math.sqrt(2) if len(x) == 2 else None
    lo, hi = (None, None) if h is None else ((m - h, m + h) if c.startswith("Boundary") else (max(0., m - h), min(1., m + h)))
    rows.append({"metric": c, "n_seeds": len(x), "mean": m, "sd": sd, "ci95_low": lo, "ci95_high": hi})

if a.comparator:
    def correct(variant):
        out = []
        for f in sorted(Path(a.pred_dir).glob(f"lavdf_test_{variant}_seed*.csv")):
            p = pd.read_csv(f).drop_duplicates("video_id")
            out.append((int(f.stem.split("seed")[-1]), p.set_index("video_id")))
        return dict(out)
    full, base = correct("full"), correct(a.comparator)
    seeds = sorted(set(full) & set(base))
    vids = list(full[seeds[0]].index)
    A = np.array([[int(full[s].loc[v, "true_class"] == full[s].loc[v, "pred_class"]) for v in vids] for s in seeds])
    B = np.array([[int(base[s].loc[v, "true_class"] == base[s].loc[v, "pred_class"]) for v in vids] for s in seeds])
    delta = (A - B).mean(axis=0)
    observed = float(delta.mean())
    rng = np.random.default_rng(4199)
    null = (rng.choice((-1, 1), size=(5000, len(delta))) * delta).mean(axis=1)
    p = (1 + np.sum(np.abs(null) >= abs(observed))) / 5001
    ci = np.percentile(delta[rng.integers(0, len(delta), size=(5000, len(delta)))].mean(axis=1), [2.5, 97.5])
    rows.append({"metric": "Modality accuracy (paired sign-flip permutation)", "n_seeds": len(seeds), "mean": observed,
                 "p_value": float(p), "effect_ci95_low": ci[0], "effect_ci95_high": ci[1], "paired_videos": len(delta),
                 "comparator": a.comparator})
out = pd.DataFrame(rows)
out.to_csv(a.out, index=False)
print(out.to_string(index=False))

# Author: nasir
# Date: 2026-08-18 10:45:15
import argparse
from pathlib import Path

import pandas as pd

from recall_breakdown import tiou

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--events", default=str(HERE.parent / "splits/lavdf_events.csv"))
ap.add_argument("--out", default=str(HERE / "missed_intervals.csv"))
a = ap.parse_args()
pred, ev = pd.read_csv(a.pred), pd.read_csv(a.events)
rows = []
for v, g in pred.groupby("video_id", sort=False):
    cls = g.true_class.iloc[0]
    props = [tuple(x) for x in g[g["rank"] > 0][["start_s", "end_s"]].values]
    periods = [tuple(x) for x in ev[ev.video_id == v][["start_s", "end_s"]].values]
    best = max((tiou(p, q) for p in props for q in periods), default=0.)
    ok = (not props) if cls == "real" else best >= .5
    rows.append({"video_id": v, "true_class": cls, "n_periods": len(periods), "n_proposals": len(props),
                 "best_tiou": round(best, 4), "temporal_ok": ok,
                 "outcome": "ok" if ok else ("false alarm" if cls == "real" else "missed temporal forgery")})
df = pd.DataFrame(rows)
df[~df.temporal_ok].to_csv(a.out, index=False)
print(df.groupby(["true_class", "outcome"]).size().to_string())
print(f"missed: {(df.outcome == 'missed temporal forgery').sum()}/{(df.true_class != 'real').sum()}")

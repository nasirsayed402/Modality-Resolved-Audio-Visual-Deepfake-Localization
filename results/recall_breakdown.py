# Author: nasir
# Date: 2026-07-19 17:50:37
import argparse
import collections
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TI = [round(float(x), 2) for x in np.arange(.5, 1., .05)]


def tiou(p, g):
    overlap = max(0., min(p[1], g[1]) - max(p[0], g[0]))
    return overlap / (max(p[1], g[1]) - min(p[0], g[0])) if overlap else 0.


def load(pred_csv, events_csv):
    pred = pd.read_csv(pred_csv)
    order = list(dict.fromkeys(pred.video_id))
    ev = pd.read_csv(events_csv)
    gt = {v: [tuple(x) for x in ev[ev.video_id == v][["start_s", "end_s"]].values] for v in order}
    props = pred[pred["rank"] > 0]
    ranked = sorted(((c, order.index(v), (s, e)) for v, s, e, c in props[["video_id", "start_s", "end_s", "confidence"]].values),
                    reverse=True)
    return order, gt, ranked


def breakdown(order, gt, ranked):
    ground = sum(map(len, gt.values()))
    rows = []
    for thr in TI:
        matched, hits = collections.defaultdict(set), []
        for _, i, p in ranked:
            periods = gt[order[i]]
            overlap, j = max(((tiou(p, g), j) for j, g in enumerate(periods) if j not in matched[i]), default=(0, -1))
            ok = overlap >= thr
            hits.append(int(ok))
            if ok:
                matched[i].add(j)
        prec = np.cumsum(hits) / np.arange(1, len(hits) + 1) if hits else np.array([])
        env = np.maximum.accumulate(prec[::-1])[::-1] if hits else prec
        rows.append({"tiou": thr, "AP": float(sum(env[j] / ground for j, h in enumerate(hits) if h)),
                     "recall": sum(map(len, matched.values())) / ground, "matched": sum(map(len, matched.values())),
                     "ground_truth": ground})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--events", default=str(HERE.parent / "splits/lavdf_events.csv"))
    ap.add_argument("--out", default=str(HERE / "recall_breakdown.csv"))
    a = ap.parse_args()
    df = breakdown(*load(a.pred, a.events))
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))
    print(f"Average AP = {df.AP.mean():.4f}   AR (0.50:0.95) = {df.recall.mean():.4f}")

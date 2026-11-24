# Author: nasir
# Date: 2026-08-11 08:22:32
import argparse

import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--out", default="training_curves.png")
a = ap.parse_args()
d = pd.read_csv(a.log)
panels = [(c, t) for c, t in [("train_total", "Training loss"), ("dev_total", "Validation loss"),
                              ("dev_ap", "Validation Average AP"), ("dev_modality_f1", "Validation modality macro-F1")]
          if c in d.columns]
fig, ax = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2))
for k, (c, t) in enumerate(panels):
    ax[k].plot(d.epoch, d[c], marker="o", ms=3)
    ax[k].set_title(t)
    ax[k].set_xlabel("Epoch")
fig.tight_layout()
fig.savefig(a.out, dpi=300)
print(f"saved {a.out}")

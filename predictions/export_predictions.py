# Author: nasir
# Date: 2026-07-22 17:57:23
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import nbload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--lavdf", required=True)
    ap.add_argument("--cache", default="feature_cache")
    ap.add_argument("--test-per-class", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--save-masks", action="store_true", help="also save reference/predicted spatial masks (first seed)")
    a = ap.parse_args()
    R = Path(a.results)
    p4, p6 = nbload.phase4(R, a.lavdf)
    raw = torch.load(R / "phase_5_optimization/selected_model.pt", map_location="cpu", weights_only=True)
    p4.T = raw["configuration"]["bins"]
    phase5 = json.loads((R / "phase_5_optimization/optimization_config.json").read_text())
    summary = json.loads((R / "phase_6_evaluation/evaluation_summary.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)

    p6.set_seed(p6.SEEDS[0])
    rows, _ = p4.load_records()
    train_dev, _ = p4.choose([r for r in rows if r["split"] != "test"],
                             {"train": phase5["args"]["train_per_class"], "dev": phase5["args"]["dev_per_class"]})
    test, _ = p4.choose([r for r in rows if r["split"] == "test"], {"test": a.test_per_class})
    test = p6.prepare(p4, test, cache, a.workers)
    dev = None

    def local(path):
        p = Path(path)
        if p.is_file():
            return p
        parts = p.parts
        return R.joinpath(*parts[parts.index("results") + 1:]) if "results" in parts else R / p.name

    def vid(r):
        try:
            return Path(r["path"]).relative_to(p4.ROOT).as_posix()
        except ValueError:
            return Path(r["path"]).as_posix()

    def export(variant, seed, ckpt, cutoff, masks=False):
        model = p6.make_model(p4, variant, device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state.get("state_dict", state))
        nonlocal dev
        if cutoff is None:
            if dev is None:
                dev = p6.prepare(p4, [r for r in train_dev if r["split"] == "dev"], cache, a.workers)
            cutoff = p4.select_cutoff(p4.predictions(model, dev, cache, device, 32))
        items = p4.predictions(model, test, cache, device, 32)
        out = REPO / f"predictions/lavdf_test_{variant.replace(' ', '_')}_seed{seed}.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video_id", "true_class", "pred_class", "cutoff", "rank", "start_s", "end_s", "confidence"])
            for it in items:
                r = it["r"]
                props = sorted(p4.proposals(it["time"], r["duration"], cutoff, it["boundary"]), key=lambda p: -p[2])
                head = [vid(r), p4.CLASSES[r["cls"]], p4.CLASSES[int(it["category"])], f"{cutoff:.4f}"]
                if not props:
                    w.writerow(head + [0, "", "", ""])
                for k, (s, e, c) in enumerate(props, 1):
                    w.writerow(head + [k, f"{s:.3f}", f"{e:.3f}", f"{c:.6f}"])
        print(f"wrote {out.relative_to(REPO)} ({len(items)} videos, cutoff {cutoff:.2f})")
        if masks:
            save_masks(items)

    def save_masks(items):
        import cv2
        idx = []
        for sub in ("reference", "predicted"):
            (REPO / "masks" / sub).mkdir(parents=True, exist_ok=True)
        for it in items:
            r = it["r"]
            if r["cls"] != 2:
                continue
            stem = Path(r["path"]).stem
            for t in range(p4.T):
                mid = (t + .5) * r["duration"] / p4.T
                if not (it["valid"][t] and any(s <= mid < e for s, e in r["periods"])):
                    continue
                name = f"{stem}_bin{t:02d}.png"
                cv2.imwrite(str(REPO / "masks/reference" / name), (np.asarray(it["mask"][t]) >= .5).astype(np.uint8) * 255)
                cv2.imwrite(str(REPO / "masks/predicted" / name), (np.asarray(it["spatial"][t]) * 255).astype(np.uint8))
                idx.append((vid(r), t, f"{mid:.3f}", f"masks/reference/{name}", f"masks/predicted/{name}"))
        with (REPO / "masks/mask_index.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video_id", "bin", "bin_center_s", "reference_mask", "predicted_mask"])
            w.writerows(idx)
        print(f"saved {len(idx)} reference/predicted mask pairs")

    for k, r in enumerate(summary["full_class_wise_per_seed"]):
        export("full", r["seed"], local(r["checkpoint"]), float(r["dev_cutoff"]), masks=a.save_masks and k == 0)
    if not a.no_ablation:
        name = summary["strongest_ablation_selected_by_dev"]
        for seed in summary["seed_list"]:
            ck = R / "phase_6_evaluation/checkpoints" / (name.replace(" ", "_") + f"_seed{seed}.pt")
            if ck.is_file():
                export(name, seed, ck, None)


if __name__ == "__main__":
    main()

# Author: nasir
# Date: 2026-08-05 15:25:37
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
cv2.setNumThreads(1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/kaggle/input/datasets/elin75/localized-audio-visual-deepfake-dataset-lav-df/LAV-DF")
FAKEAV = Path("/kaggle/input/datasets/shreyaty08/fakeavceleb")
FF = Path("/kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23")
OUT = Path("/results/phase_3_baselines")
SEED = 3172026
T, H, W, AUDIO_DIM = 16, 64, 64, 32
THRESHOLDS = np.arange(.5, 1, .05)
NAMES = ("visual-only", "audio-only", "simple AV fusion", "temporal BiGRU")
COLORS = ("#3A6C87", "#BE795A", "#73639B", "#3C967C")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "savefig.dpi": 300})


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def intervals(periods, duration):
    if not isinstance(periods, list):
        return None
    result = []
    for p in periods:
        try:
            a, b = (float(p[0]), float(p[1])) if isinstance(p, (tuple, list)) else (float(p["start"]), float(p["end"]))
            if not np.isfinite(a + b) or a < 0 or b <= a or b > duration + .15:
                return None
            result.append((a, b))
        except (TypeError, ValueError, IndexError, KeyError):
            return None
    return result


def records():
    if not (ROOT / "metadata.min.json").is_file():
        raise FileNotFoundError(f"Missing {ROOT / 'metadata.min.json'}")
    data = json.loads((ROOT / "metadata.min.json").read_text())
    found, missing, bad = [], 0, 0
    for row in data:
        try:
            split = row["split"]
            path = ROOT / row["file"]
            duration = float(row["duration"])
            periods = intervals(row["fake_periods"], duration)
            if split not in ("train", "dev", "test") or not path.is_file():
                missing += 1
                continue
            if duration <= 0 or periods is None or (row["n_fakes"] and not periods):
                bad += 1
                continue
            a, v = row.get("modify_audio"), row.get("modify_video")
            if type(a) is not bool or type(v) is not bool:
                bad += 1
                continue
            category = "av" if a and v else "audio" if a else "visual" if v else "real"
            if (category == "real") != (len(periods) == 0):
                bad += 1
                continue
            found.append({"path": str(path), "split": split, "duration": duration, "periods": periods,
                          "category": category, "original": row.get("original")})
        except (KeyError, TypeError, ValueError):
            bad += 1
    groups = collections.defaultdict(set)
    for r in found:
        if r["original"]:
            groups[str(r["original"])].add(r["split"])
    leakage = sum(len(splits) > 1 for splits in groups.values())
    if leakage:
        raise RuntimeError(f"{leakage} original-source groups span LAV-DF splits; resolve before training")
    return found, {"metadata_rows": len(data), "eligible": len(found), "missing_files_or_split": missing,
                   "invalid_annotations": bad, "cross_split_original_groups": leakage}


def select(all_rows, caps):
    rng = random.Random(SEED)
    strata = collections.defaultdict(list)
    for r in all_rows:
        strata[(r["split"], r["category"])].append(r)
    selected, counts = [], {}
    for key, group in sorted(strata.items()):
        picked = rng.sample(group, min(len(group), caps[key[0]]))
        selected.extend(picked)
        counts["/".join(key)] = {"available": len(group), "selected": len(picked)}
    return selected, counts


def external_rows(limit):
    datasets = {}
    rng = random.Random(SEED)
    for dataset, root in (("FakeAVCeleb", FAKEAV), ("FaceForensics++", FF)):
        if not root.is_dir():
            datasets[dataset] = {"status": "dataset not mounted", "rows": []}
            continue
        strata = collections.defaultdict(list)
        for path in root.rglob("*.mp4"):
            if dataset == "FakeAVCeleb":
                folder = next((p for p in path.parts if p in ("RealVideo-RealAudio", "RealVideo-FakeAudio", "FakeVideo-RealAudio", "FakeVideo-FakeAudio")), None)
                label = {"RealVideo-RealAudio": 0, "RealVideo-FakeAudio": 1,
                         "FakeVideo-RealAudio": 1, "FakeVideo-FakeAudio": 1}.get(folder)
                category = folder
            else:
                label = 0 if path.parent.name == "original" else 1 if path.parent.name in (
                    "Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures", "DeepFakeDetection") else None
                category = path.parent.name
            if label is not None:
                strata[category].append((path, label))
        selected = [item for category, items in sorted(strata.items()) for item in rng.sample(items, min(limit, len(items)))]
        rows, missing = [], 0
        for path, label in selected:
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            if fps > 0 and count > 0:
                rows.append({"path": str(path), "duration": count / fps, "periods": [], "video_label": label})
            else:
                missing += 1
        datasets[dataset] = {"status": "classification only; no temporal ground truth", "rows": rows,
                             "available": sum(map(len, strata.values())), "selected": len(selected), "invalid_metadata": missing,
                             "sampling": {k: {"available": len(v), "selected": min(limit, len(v))} for k, v in strata.items()}}
    return datasets


def extract(r, cache, require_audio=True):
    signature = f"fast-v2|{r['path']}|{T}|{H}|{W}|{AUDIO_DIM}|{r['duration']}|{require_audio}"
    target = cache / (hashlib.sha256(signature.encode()).hexdigest() + ".npz")
    if target.exists():
        try:
            with np.load(target) as z:
                return z["v"], z["a"], z["y"]
        except (OSError, ValueError):
            target.unlink()
    cap = cv2.VideoCapture(r["path"])
    if not cap.isOpened():
        raise ValueError("cannot open video")
    frames = np.empty((T, 1, H, W), np.uint8)
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        indices = [min(count - 1, int((i + .5) * r["duration"] * fps / T)) for i in range(T)] if count > 0 and fps > 0 else None
        position = -1
        for i in range(T):
            if indices is None or indices[i] < position:
                cap.set(cv2.CAP_PROP_POS_MSEC, (i + .5) * 1000 * r["duration"] / T)
                ok, frame = cap.read()
            else:
                while position < indices[i]:
                    ok = cap.grab()
                    if not ok:
                        raise ValueError("cannot decode sampled frame")
                    position += 1
                ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("cannot decode sampled frame")
            frames[i, 0] = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (W, H))
    finally:
        cap.release()
    result = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", r["path"], "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                            capture_output=True, timeout=40)
    if result.returncode and require_audio:
        raise ValueError("audio decode failed")
    wave = np.frombuffer(result.stdout, dtype="<f4")
    if len(wave) < 1600 and require_audio:
        raise ValueError("no audio samples")
    audio = np.zeros((T, AUDIO_DIM), np.float32)
    for i in range(T) if len(wave) >= 1600 else ():
        lo, hi = int(i * len(wave) / T), int((i + 1) * len(wave) / T)
        clip = wave[lo:hi]
        if len(clip) < 512:
            raise ValueError("short audio segment")
        windows = np.array([clip[max(0, int(j * (len(clip) - 512) / 3)):max(0, int(j * (len(clip) - 512) / 3)) + 512] for j in range(4)])
        power = np.abs(np.fft.rfft(windows * np.hanning(512), axis=1)) ** 2
        bands = np.array_split(power[:, 3:250], AUDIO_DIM, axis=1)
        audio[i] = np.log1p([float(b.mean()) for b in bands])
    y = np.array([float(any(a < (i + .5) * r["duration"] / T < b for a, b in r["periods"])) for i in range(T)], np.float32)
    temp = target.with_suffix(".tmp.npz")
    np.savez(temp, v=frames, a=audio.astype(np.float16), y=y.astype(np.uint8))
    temp.replace(target)
    return frames, audio, y


class Media(Dataset):
    def __init__(self, rows, cache, require_audio=True):
        self.rows, self.cache, self.require_audio = rows, cache, require_audio

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        v, a, y = extract(self.rows[i], self.cache, self.require_audio)
        return torch.from_numpy(v.copy()).float().div_(255), torch.from_numpy(a.copy()).float(), torch.from_numpy(y.copy()).float(), i


class Baseline(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.visual = nn.Sequential(nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                                    nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1)) if kind != "audio-only" else None
        self.audio = nn.Sequential(nn.Linear(AUDIO_DIM, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU()) if kind != "visual-only" else None
        width = 64 if kind in ("simple AV fusion", "temporal BiGRU") else 32
        self.head = nn.GRU(width, 64, batch_first=True, bidirectional=True) if kind == "temporal BiGRU" else nn.Sequential(
            nn.Conv1d(width, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 1, 1))
        self.final = nn.Linear(128, 1) if kind == "temporal BiGRU" else None

    def forward(self, v, a):
        pieces = []
        if self.visual is not None:
            n, t = v.shape[:2]
            pieces.append(self.visual(v.reshape(n * t, 1, H, W)).reshape(n, t, 32))
        if self.audio is not None:
            pieces.append(self.audio(a))
        x = torch.cat(pieces, dim=-1)
        return self.final(self.head(x)[0]).squeeze(-1) if self.final else self.head(x.transpose(1, 2)).squeeze(1)


def proposals(scores, duration, threshold):
    active = np.asarray(scores) >= threshold
    edges = np.diff(np.r_[False, active, False].astype(int))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return [(float(a * duration / T), float(b * duration / T), float(max(scores[a:b]))) for a, b in zip(starts, ends)]


def tiou(p, g):
    overlap = max(0, min(p[1], g[1]) - max(p[0], g[0]))
    return overlap / (max(p[1], g[1]) - min(p[0], g[0])) if overlap else 0.


def temporal_eval(rows, scores, threshold):
    paired = [(r, proposals(s, r["duration"], threshold)) for r, s in zip(rows, scores)]
    truths = sum(len(r["periods"]) for r in rows)
    ap, recall, boundaries = {}, {}, []
    if not truths:
        return ap, recall, None
    ranked = sorted([(score, i, (a, b)) for i, (_, ps) in enumerate(paired) for a, b, score in ps], reverse=True)
    for tau in THRESHOLDS:
        hit = collections.defaultdict(set)
        labels = []
        for score, i, proposal in ranked:
            candidates = [(tiou(proposal, g), j) for j, g in enumerate(rows[i]["periods"]) if j not in hit[i]]
            best = max(candidates, default=(0, -1))
            success = best[0] >= tau
            labels.append(int(success))
            if success:
                hit[i].add(best[1])
                if abs(tau - .5) < 1e-6:
                    g = rows[i]["periods"][best[1]]
                    boundaries.append((abs(proposal[0] - g[0]) + abs(proposal[1] - g[1])) / 2)
        tp = np.cumsum(labels)
        precision = tp / np.arange(1, len(labels) + 1)
        curve = np.maximum.accumulate(precision[::-1])[::-1]
        ap[round(float(tau), 2)] = float(sum((curve[k] if k < len(curve) else 0) / truths for k, label in enumerate(labels) if label))
        recall[round(float(tau), 2)] = float(len([1 for h in hit.values() for _ in h]) / truths)
    return ap, recall, float(np.mean(boundaries)) if boundaries else None


def classification(rows, probabilities, cutoff):
    truth = np.array([r.get("video_label", int(bool(r["periods"]))) for r in rows])
    predicted = np.asarray(probabilities) >= cutoff
    p, r, f, _ = precision_recall_fscore_support(truth, predicted, average="binary", zero_division=0)
    return {"Accuracy": float(accuracy_score(truth, predicted)), "Precision": float(p), "Recall": float(r),
            "F1": float(f), "ROC-AUC": float(roc_auc_score(truth, probabilities)) if len(set(truth)) == 2 else None}


def inference(model, rows, cache, device, require_audio=True, batch_size=1):
    model.eval()
    scores, latencies = [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for v, a, y, i in DataLoader(Media(rows, cache, require_audio), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda"):
            v, a = v.to(device, non_blocking=True), a.to(device, non_blocking=True)
            if device.type == "cuda" and batch_size == 1:
                torch.cuda.synchronize()
            start = time.perf_counter()
            logits = model(v, a)
            if device.type == "cuda" and batch_size == 1:
                torch.cuda.synchronize()
            if batch_size == 1:
                latencies.append((time.perf_counter() - start) * 1000)
            scores.extend(torch.sigmoid(logits).cpu().numpy())
    return scores, float(np.median(latencies)) if latencies else None, torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None


def train(kind, train_rows, dev_rows, cache, device, args):
    model = Baseline(kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    loader = DataLoader(Media(train_rows, cache), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")
    best, history, patience = -1, [], 0
    start = time.perf_counter()
    checkpoint = OUT / (kind.lower().replace(" ", "_").replace("-", "_") + ".pt")
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.
        for v, a, y, i in loader:
            v, a, y = v.to(device, non_blocking=True), a.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(v, a)
            video_logit = torch.logsumexp(logits, dim=1) - np.log(T)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y) + .4 * nn.functional.binary_cross_entropy_with_logits(video_logit, y.max(1).values)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
        scores, _, _ = inference(model, dev_rows, cache, device, batch_size=args.batch * 2)
        probs = [float(max(s)) for s in scores]
        cutoff = max(np.arange(.2, .81, .05), key=lambda x: classification(dev_rows, probs, x)["F1"])
        f1 = classification(dev_rows, probs, cutoff)["F1"]
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / len(train_rows), "dev_F1": f1, "dev_cutoff": float(cutoff)})
        print(f"{kind} {epoch + 1}: loss={history[-1]['train_loss']:.4f} F1={f1:.4f}", flush=True)
        if f1 > best:
            best, patience = f1, 0
            torch.save({"state_dict": model.state_dict(), "kind": kind, "epoch": epoch + 1, "dev_cutoff": float(cutoff),
                        "seed": SEED, "input": [T, H, W, AUDIO_DIM]}, checkpoint)
        else:
            patience += 1
        if patience >= 3:
            break
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return model, saved["dev_cutoff"], history, time.perf_counter() - start, checkpoint


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference_rows():
    source = "https://github.com/ControlNet/LAV-DF#baseline-benchmark"
    return [{"Model": "BA-TFD+", "Year": 2023, "Audio": "yes", "Visual": "yes", "Temporal Localization": "yes", "Modality Localization": "reported", "Spatial Localization": "no mask benchmark", "AP@0.5": 96.30, "AP@0.75": 84.96, "Parameters": None, "Value Origin": "literature, percent", "Protocol": "official LAV-DF benchmark; not current sampled experiment", "Source": source, "Reproduced": "no"},
            {"Model": "TransHFC", "Year": 2025, "Audio": "yes", "Visual": "yes", "Temporal Localization": "yes", "Modality Localization": "unverified", "Spatial Localization": "unverified", "AP@0.5": None, "AP@0.75": None, "Parameters": None, "Value Origin": "not entered", "Protocol": "not evaluated", "Source": "https://doi.org/10.1109/TCSVT.2025.3559624", "Reproduced": "no"},
            {"Model": "CLFormer", "Year": None, "Audio": "unverified", "Visual": "unverified", "Temporal Localization": "unverified", "Modality Localization": "unverified", "Spatial Localization": "unverified", "AP@0.5": None, "AP@0.75": None, "Parameters": None, "Value Origin": "not entered", "Protocol": "not evaluated", "Source": None, "Reproduced": "no"},
            {"Model": "ERF-BA-TFD+", "Year": 2025, "Audio": "yes", "Visual": "yes", "Temporal Localization": "yes", "Modality Localization": "unverified", "Spatial Localization": "unverified", "AP@0.5": None, "AP@0.75": None, "Parameters": None, "Value Origin": "not entered", "Protocol": "not evaluated", "Source": "https://arxiv.org/abs/2508.17282", "Reproduced": "no"},
            {"Model": "CCFormer", "Year": None, "Audio": "unverified", "Visual": "unverified", "Temporal Localization": "unverified", "Modality Localization": "unverified", "Spatial Localization": "unverified", "AP@0.5": None, "AP@0.75": None, "Parameters": None, "Value Origin": "not entered", "Protocol": "not evaluated", "Source": None, "Reproduced": "no"}]


def charts(overall, curves, cost):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    xs = np.arange(len(overall))
    for j, key in enumerate(("AP@0.50", "AP@0.75", "Average AP")):
        ax.bar(xs + (j - 1) * .23, [r[key] * 100 for r in overall], width=.22, label=key)
    ax.set(xticks=xs, xticklabels=[r["Model"] for r in overall], ylabel="AP (%)", title="LAV-DF test localization; shared sampled protocol", ylim=(0, 100))
    ax.tick_params(axis="x", rotation=12)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.savefig(OUT / "figure_1_baseline_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    for i, r in enumerate(overall):
        ax.plot(THRESHOLDS, [curves[r["Model"]][f"{x:.2f}"] * 100 for x in THRESHOLDS], marker="o", markersize=3, color=COLORS[i], label=r["Model"])
    ax.set(xlabel="Temporal IoU threshold", ylabel="Average precision (%)", title="Localization AP as temporal overlap tightens", xlim=(.49, .96), ylim=(0, 100))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(OUT / "figure_2_tiou_performance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    for i, (performance, resource) in enumerate(zip(overall, cost)):
        ax.scatter(resource["Median inference latency (ms/video)"], performance["Average AP"] * 100, s=50, color=COLORS[i], label=performance["Model"])
    ax.set(xlabel="Median model forward latency (ms/video)", ylabel="Average localization AP (%)",
           title="Measured test performance versus model forward cost", ylim=(0, 100))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(OUT / "figure_3_performance_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=800)
    parser.add_argument("--dev-per-class", type=int, default=150)
    parser.add_argument("--test-per-class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--external-per-group", type=int, default=50)
    args, _ = parser.parse_known_args()
    if min(args.train_per_class, args.dev_per_class, args.test_per_class, args.epochs, args.batch) < 1 or args.external_per_group < 0 or args.workers < 0:
        parser.error("sample limits, epochs and batch must be positive")
    seed_all()
    all_rows, data_quality = records()
    chosen, strata = select(all_rows, {"train": args.train_per_class, "dev": args.dev_per_class, "test": args.test_per_class})
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "feature_cache"
    cache.mkdir(exist_ok=True)
    source_file = globals().get("__file__")
    if source_file and Path(source_file).is_file() and Path(source_file).resolve() != (OUT / "phase_3_baselines.py").resolve():
        shutil.copy2(source_file, OUT / "phase_3_baselines.py")
    usable, errors = [], collections.Counter()
    print(f"Extracting features: {len(chosen):,}", flush=True)
    def prepare(r):
        try:
            extract(r, cache)
            return r, None
        except (OSError, ValueError, subprocess.TimeoutExpired, cv2.error) as exc:
            return None, type(exc).__name__ + ": " + str(exc)[:70]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, (r, error) in enumerate(pool.map(prepare, chosen), 1):
            if error:
                errors[error] += 1
            else:
                usable.append(r)
            if i % 500 == 0:
                print(f"Prepared {i:,}/{len(chosen):,}", flush=True)
    rows = {split: [r for r in usable if r["split"] == split] for split in ("train", "dev", "test")}
    if min(map(len, rows.values())) == 0 or len({r["category"] for r in rows["test"]}) < 2:
        raise RuntimeError("Insufficient valid samples for train/dev/test evaluation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {"seed": SEED, "dataset": "LAV-DF", "splits": {k: len(v) for k, v in rows.items()}, "strata": strata,
              "total_available": len(all_rows), "selected": len(chosen), "usable": len(usable), "extraction_errors": dict(errors),
              "data_quality": data_quality, "args": vars(args), "time_bins": T, "frame_shape": [H, W], "audio_features": AUDIO_DIM,
              "cache_format": "uncompressed NPZ; uint8 frames; float16 audio", "latency_sample_size": min(64, len(rows["test"])),
              "thresholds": [round(float(t), 2) for t in THRESHOLDS], "classification_cutoff": "dev F1 maximum", "proposal_cutoff": "same dev-selected cutoff",
              "localization": "thresholded contiguous bins; ranked proposal AP; per-video recall averaged over tIoU 0.50:0.05:0.95",
              "device": str(device), "torch": torch.__version__, "opencv": cv2.__version__,
              "limitations": ["Sampling is stratified by split and modality; this is not the full official benchmark.",
                              "Proposal boundaries are quantized to 16 bins; AP@0.95 may be uninformative for short fake intervals.",
                              "Latency excludes disk I/O, frame decoding, audio decoding and feature extraction.",
                              "No SOTA implementation is claimed to be reproduced."]}
    (OUT / "config.json").write_text(json.dumps(config, indent=2, default=str))
    overall, cost, curves, training = [], [], {}, {}
    for kind in NAMES:
        model, cutoff, history, seconds, checkpoint = train(kind, rows["train"], rows["dev"], cache, device, args)
        scores, _, _ = inference(model, rows["test"], cache, device, batch_size=args.batch * 2)
        _, latency, peak = inference(model, rows["test"][:64], cache, device)
        probs = [float(max(s)) for s in scores]
        cls = classification(rows["test"], probs, cutoff)
        ap, ar, boundary = temporal_eval(rows["test"], scores, cutoff)
        row = {"Model": kind, "Dataset": "LAV-DF", "Split": "test", "N": len(rows["test"]), "Protocol": "stratified shared sample; 16 bins",
               "AP@0.50": ap.get(.5), "AP@0.75": ap.get(.75), "AP@0.95": ap.get(.95),
               "Average AP": float(np.mean(list(ap.values()))) if ap else None,
               "AR (0.50:0.95)": float(np.mean(list(ar.values()))) if ar else None, "Boundary error (s)": boundary, **cls}
        overall.append(row)
        cost.append({"Model": kind, "Parameters": sum(p.numel() for p in model.parameters()),
                     "Median inference latency (ms/video)": latency, "Peak allocated GPU memory (MiB)": peak,
                     "Training time (s)": seconds, "Epochs trained": len(history), "Device": str(device),
                     "Input configuration": f"{T} bins; grayscale {H}x{W}; mono 16kHz audio; {AUDIO_DIM} spectral bands",
                     "Latency scope": "model forward only, batch 1"})
        curves[kind] = {f"{tau:.2f}": ap.get(round(float(tau), 2)) for tau in THRESHOLDS}
        training[kind] = {"history": history, "cutoff": cutoff, "checkpoint": str(checkpoint)}
        print(f"{kind}: AP={row['Average AP']:.3f} F1={row['F1']:.3f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_csv(OUT / "table_1_baseline_results.csv", overall)
    write_csv(OUT / "table_2_sota_comparison.csv", reference_rows())
    write_csv(OUT / "table_3_computational_cost.csv", cost)
    charts(overall, curves, cost)
    external = {}
    for dataset, info in external_rows(args.external_per_group).items() if args.external_per_group else ():
        entry = {k: v for k, v in info.items() if k != "rows"}
        available = []
        for row in info["rows"]:
            try:
                extract(row, cache, dataset != "FaceForensics++")
                available.append(row)
            except (OSError, ValueError, subprocess.TimeoutExpired, cv2.error):
                pass
        entry["valid_selected"] = len(available)
        entry["invalid_decode"] = len(info["rows"]) - len(available)
        entry["classification"] = {}
        if available:
            for kind in NAMES:
                if dataset == "FaceForensics++" and kind != "visual-only":
                    continue
                model = Baseline(kind).to(device)
                saved = torch.load(training[kind]["checkpoint"], map_location=device, weights_only=True)
                model.load_state_dict(saved["state_dict"])
                scores, _, _ = inference(model, available, cache, device, dataset != "FaceForensics++", batch_size=args.batch * 2)
                entry["classification"][kind] = classification(available, [float(max(s)) for s in scores], training[kind]["cutoff"])
                del model
        external[dataset] = entry
        print(f"{dataset}: {len(available)} videos", flush=True)
    (OUT / "metrics.json").write_text(json.dumps({"overall": overall, "cost": cost, "AP_by_tIoU": curves,
                                                      "training": training, "external_classification": external,
                                                      "reference_status": "not reproduced; literature BA-TFD+ is a distinct full-benchmark protocol"}, indent=2))
    print(f"Output: {OUT}")
    print("Baselines done")
    print("Not reproduced: BA-TFD+, TransHFC, CLFormer, ERF-BA-TFD+, CCFormer")
    for name in ("figure_1_baseline_comparison.png", "figure_2_tiou_performance.png", "figure_3_performance_efficiency.png",
                 "table_1_baseline_results.csv", "table_2_sota_comparison.csv", "table_3_computational_cost.csv"):
        print(name)


if __name__ == "__main__":
    main()

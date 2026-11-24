# Author: nasir
# Date: 2026-07-23 10:07:02
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import math
import random
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
cv2.setNumThreads(1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/kaggle/input/datasets/elin75/localized-audio-visual-deepfake-dataset-lav-df/LAV-DF")
OUT = Path("/results/phase_4_proposed_model")
SEED = 4172026
T, H, W, S, ADIM = 16, 64, 64, 16, 32
CLASSES = ("real", "audio", "visual", "audio-visual")
TI = np.arange(.5, 1., .05)
LOCAL = threading.local()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "savefig.dpi": 300})


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def periods(value, duration):
    if not isinstance(value, list):
        return None
    out = []
    for item in value:
        try:
            a, b = (float(item[0]), float(item[1])) if isinstance(item, (list, tuple)) else (float(item["start"]), float(item["end"]))
            if not np.isfinite(a + b) or a < 0 or b <= a or b > duration + .15:
                return None
            out.append((a, b))
        except (IndexError, KeyError, TypeError, ValueError):
            return None
    return sorted(out)


def load_records():
    file = ROOT / "metadata.min.json"
    if not file.is_file():
        raise FileNotFoundError(file)
    raw = json.loads(file.read_text())
    result, excluded, seen = [], collections.Counter(), set()
    for item in raw:
        try:
            path = ROOT / item["file"]
            split, duration = item["split"], float(item["duration"])
            audio, visual = item["modify_audio"], item["modify_video"]
            intervals = periods(item["fake_periods"], duration)
            if split not in ("train", "dev", "test") or not path.is_file():
                excluded["missing video or split"] += 1
                continue
            if str(path) in seen:
                excluded["duplicate video metadata"] += 1
                continue
            seen.add(str(path))
            if type(audio) is not bool or type(visual) is not bool or duration <= 0 or intervals is None:
                excluded["invalid labels"] += 1
                continue
            cls = 3 if audio and visual else 1 if audio else 2 if visual else 0
            if bool(cls) != bool(intervals):
                excluded["interval/modality mismatch"] += 1
                continue
            result.append({"path": str(path), "split": split, "duration": duration, "periods": intervals,
                           "cls": cls, "original": item.get("original")})
        except (KeyError, TypeError, ValueError):
            excluded["malformed annotation"] += 1
    groups = collections.defaultdict(set)
    for r in result:
        if r["original"]:
            groups[str(r["original"])].add(r["split"])
    leakage = sum(len(s) > 1 for s in groups.values())
    if leakage:
        raise RuntimeError(f"{leakage} original-source identities span the official splits; resolve leakage before training")
    return result, {"metadata_rows": len(raw), "eligible": len(result), "excluded": dict(excluded), "cross_split_original_groups": leakage}


def choose(rows, caps):
    by = collections.defaultdict(list)
    for row in rows:
        by[(row["split"], row["cls"])].append(row)
    rng = random.Random(SEED)
    chosen, summary = [], {}
    for (split, cls), group in sorted(by.items()):
        picked = rng.sample(group, min(len(group), caps[split]))
        chosen.extend(picked)
        summary[f"{split}/{CLASSES[cls]}"] = {"available": len(group), "selected": len(picked)}
    return chosen, summary


def face_box(gray):
    if not hasattr(LOCAL, "detector"):
        LOCAL.detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    if LOCAL.detector.empty():
        return None
    small = cv2.resize(gray, (160, 160))
    boxes = LOCAL.detector.detectMultiScale(small, scaleFactor=1.15, minNeighbors=3, minSize=(24, 24))
    if not len(boxes):
        return None
    x, y, w, h = max(boxes, key=lambda box: box[2] * box[3])
    return np.array([x, y, x + w, y + h]) / 160


def extract(r, cache):
    signature = f"phase4-v1|{r['path']}|{T}|{H}|{W}|{S}|{r['duration']}"
    path = cache / (hashlib.sha256(signature.encode()).hexdigest() + ".npz")
    if path.is_file():
        try:
            with np.load(path) as z:
                return tuple(z[k] for k in ("v", "a", "y", "modal", "boundary", "mask", "valid"))
        except (OSError, ValueError):
            path.unlink()
    cap = cv2.VideoCapture(r["path"])
    if not cap.isOpened():
        raise ValueError("video open failed")
    video = np.empty((T, 1, H, W), np.uint8)
    masks = np.zeros((T, S, S), np.uint8)
    valid = np.zeros(T, np.uint8)
    targets = [(i + .5) * r["duration"] / T for i in range(T)]
    y = np.array([any(a <= t < b for a, b in r["periods"]) for t in targets], np.uint8)
    modal = np.stack((y * int(r["cls"] == 1), y * int(r["cls"] == 2)), axis=-1)
    boundary = np.zeros((T, 2), np.uint8)
    for a, b in r["periods"]:
        boundary[min(T - 1, max(0, int(a * T / r["duration"]))), 0] = 1
        boundary[min(T - 1, max(0, int(b * T / r["duration"]))), 1] = 1
    count, fps, pos, box = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS), -1, None
    try:
        for i, moment in enumerate(targets):
            index = min(count - 1, int(moment * fps)) if count > 0 and fps > 0 else None
            if index is None or index < pos:
                cap.set(cv2.CAP_PROP_POS_MSEC, moment * 1000)
                ok, frame = cap.read()
            else:
                while pos < index:
                    if not cap.grab():
                        raise ValueError("video frame decode failed")
                    pos += 1
                ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("video frame decode failed")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            video[i, 0] = cv2.resize(gray, (W, H))
            if i % 2 == 0 or box is None:
                box = face_box(gray)
            if box is not None and r["cls"] != 3:
                valid[i] = 1
                if modal[i, 1]:
                    x0, y0, x1, y1 = np.clip(np.round(box * S).astype(int), 0, S)
                    masks[i, y0:y1, x0:x1] = 1
    finally:
        cap.release()
    proc = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", r["path"], "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                          capture_output=True, timeout=40)
    wave = np.frombuffer(proc.stdout, dtype="<f4")
    if proc.returncode or len(wave) < 1600:
        raise ValueError("audio decode failed")
    audio = np.empty((T, ADIM), np.float16)
    for i in range(T):
        clip = wave[int(i * len(wave) / T):int((i + 1) * len(wave) / T)]
        if len(clip) < 512:
            raise ValueError("audio segment too short")
        positions = [int(j * (len(clip) - 512) / 3) for j in range(4)]
        windows = np.array([clip[p:p + 512] for p in positions])
        spec = np.abs(np.fft.rfft(windows * np.hanning(512), axis=1)) ** 2
        audio[i] = np.log1p([b.mean() for b in np.array_split(spec[:, 3:250], ADIM, axis=1)])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, v=video, a=audio, y=y, modal=modal, boundary=boundary, mask=masks, valid=valid)
    tmp.replace(path)
    return video, audio, y, modal, boundary, masks, valid


class Clips(Dataset):
    def __init__(self, rows, cache):
        self.rows, self.cache = rows, cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        v, a, y, m, b, spatial, valid = extract(self.rows[i], self.cache)
        return (torch.from_numpy(v.copy()).float().div_(255), torch.from_numpy(a.copy()).float(),
                torch.from_numpy(y.copy()).float(), torch.from_numpy(m.copy()).float(),
                torch.from_numpy(b.copy()).float(), torch.from_numpy(spatial.copy()).float(),
                torch.from_numpy(valid.copy()).bool(), torch.tensor(self.rows[i]["cls"]), i)


class Proposed(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1, stride=2), nn.GroupNorm(8, 32), nn.GELU(),
                                    nn.Conv2d(32, 64, 3, padding=1, stride=2), nn.GroupNorm(8, 64), nn.GELU())
        self.vproj = nn.Linear(64, width)
        self.audio = nn.Sequential(nn.Linear(ADIM, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))
        self.valign = nn.Conv1d(width, width, 3, padding=1, groups=width)
        self.aalign = nn.Conv1d(width, width, 3, padding=1, groups=width)
        self.position = nn.Parameter(torch.zeros(1, T, width))
        self.va = nn.MultiheadAttention(width, 4, batch_first=True)
        self.av = nn.MultiheadAttention(width, 4, batch_first=True)
        self.disagreement = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Linear(width * 3, width), nn.LayerNorm(width), nn.GELU())
        self.context = nn.GRU(width, width // 2, bidirectional=True, batch_first=True)
        self.temporal = nn.Linear(width, 1)
        self.boundary = nn.Linear(width, 2)
        self.modality_time = nn.Linear(width, 2)
        self.modality_video = nn.Linear(width * 2, 4)
        self.spatial = nn.Sequential(nn.Conv2d(64 + width, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 1, 1))

    def forward(self, video, audio):
        n, t = video.shape[:2]
        feature = self.visual(video.reshape(n * t, 1, H, W))
        v = self.vproj(feature.mean((-2, -1)).reshape(n, t, 64))
        a = self.audio(audio)
        v = v + self.valign(v.transpose(1, 2)).transpose(1, 2) + self.position
        a = a + self.aalign(a.transpose(1, 2)).transpose(1, 2) + self.position
        v_context = self.va(v, a, a, need_weights=False)[0]
        a_context = self.av(a, v, v, need_weights=False)[0]
        discrepancy = (v - a).abs()
        gate = self.disagreement(discrepancy)
        fused = self.fuse(torch.cat((v + gate * v_context, a + gate * a_context, discrepancy), -1))
        context = self.context(fused)[0]
        maps = torch.cat((feature, context.reshape(n * t, -1, 1, 1).expand(-1, -1, S, S)), 1)
        return {"time": self.temporal(context).squeeze(-1), "boundary": self.boundary(context),
                "modal_time": self.modality_time(context),
                "modal_video": self.modality_video(torch.cat((context.mean(1), context.amax(1)), -1)),
                "spatial": self.spatial(maps).reshape(n, t, S, S)}


def objectives(out, y, modal, boundary, mask, valid, cls):
    temporal = nn.functional.binary_cross_entropy_with_logits(out["time"], y)
    temporal += .35 * nn.functional.binary_cross_entropy_with_logits(out["boundary"], boundary)
    modality = nn.functional.cross_entropy(out["modal_video"], cls)
    known_modal_time = cls != 3
    if known_modal_time.any():
        modality += .4 * nn.functional.binary_cross_entropy_with_logits(out["modal_time"][known_modal_time], modal[known_modal_time])
    positive = valid & (mask.sum((-2, -1)) > 0)
    negative = torch.nonzero(valid & ~positive, as_tuple=False)
    selected = positive.clone()
    if len(negative):
        chosen_negative = negative[:max(1, int(positive.sum()))]
        selected[chosen_negative[:, 0], chosen_negative[:, 1]] = True
    if selected.any():
        logits = out["spatial"][selected]
        truth = mask[selected]
        spatial = nn.functional.binary_cross_entropy_with_logits(logits, truth)
        probs = torch.sigmoid(logits)
        spatial += 1 - ((2 * (probs * truth).sum((1, 2)) + 1) / ((probs + truth).sum((1, 2)) + 1)).mean()
    else:
        spatial = out["spatial"].sum() * 0
    return {"temporal": temporal, "modality": modality, "spatial_proxy": spatial,
            "total": temporal + modality + .5 * spatial}


def loader(rows, cache, batch, workers, shuffle=False):
    return DataLoader(Clips(rows, cache), batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


def pass_epoch(model, data, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = collections.Counter()
    gradient_norms = []
    for v, a, y, m, b, mask, valid, cls, i in data:
        v, a, y, m, b, mask, valid, cls = [x.to(device, non_blocking=True) for x in (v, a, y, m, b, mask, valid, cls)]
        with torch.set_grad_enabled(training):
            outputs = model(v, a)
            losses = objectives(outputs, y, m, b, mask, valid, cls)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                gradient_norms.append(float(norm))
                optimizer.step()
        for key, value in losses.items():
            totals[key] += float(value.detach()) * len(cls)
    averages = {k: v / len(data.dataset) for k, v in totals.items()}
    averages["gradient_norm_mean"] = float(np.mean(gradient_norms)) if gradient_norms else None
    averages["gradient_norm_max"] = float(np.max(gradient_norms)) if gradient_norms else None
    averages["weighted_contributions"] = {"temporal": averages["temporal"], "modality": averages["modality"],
                                            "spatial_proxy": .5 * averages["spatial_proxy"]}
    return averages


def predictions(model, rows, cache, device, batch):
    model.eval()
    result = []
    with torch.inference_mode():
        for v, a, y, m, b, mask, valid, cls, index in loader(rows, cache, batch, 0):
            outputs = model(v.to(device), a.to(device))
            tm = torch.sigmoid(outputs["time"]).cpu().numpy()
            mod = torch.sigmoid(outputs["modal_time"]).cpu().numpy()
            bc = torch.sigmoid(outputs["boundary"]).cpu().numpy()
            spat = torch.sigmoid(outputs["spatial"]).cpu().numpy()
            category = outputs["modal_video"].argmax(1).cpu().numpy()
            for j, k in enumerate(index.tolist()):
                result.append({"r": rows[k], "time": tm[j], "modal": mod[j], "boundary": bc[j], "spatial": spat[j],
                               "category": int(category[j]), "mask": mask[j].numpy(), "valid": valid[j].numpy()})
    return result


def proposals(scores, duration, threshold, boundaries=None):
    flags = np.asarray(scores) >= threshold
    edges = np.diff(np.r_[False, flags, False].astype(int))
    result = []
    for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        start, end = a, b
        if boundaries is not None:
            lo, hi = max(0, a - 1), min(T, a + 2)
            start = lo + int(np.argmax(boundaries[lo:hi, 0]))
            if b < T:
                lo, hi = max(start + 1, b - 1), min(T, b + 2)
                end = lo + int(np.argmax(boundaries[lo:hi, 1])) if lo < hi else b
        result.append((start * duration / T, end * duration / T, float(np.max(scores[a:b]))))
    return result


def tiou(p, g):
    overlap = max(0., min(p[1], g[1]) - max(p[0], g[0]))
    return overlap / (max(p[1], g[1]) - min(p[0], g[0])) if overlap else 0.


def localization(items, cutoff):
    ground = sum(len(x["r"]["periods"]) for x in items)
    ranked = sorted([(p[2], i, p[:2]) for i, item in enumerate(items) for p in proposals(item["time"], item["r"]["duration"], cutoff, item["boundary"])], reverse=True)
    ap, recall, errors = {}, {}, []
    if not ground:
        return ap, recall, None
    for threshold in TI:
        matched = collections.defaultdict(set)
        hits = []
        for score, i, proposal in ranked:
            candidates = [(tiou(proposal, gt), j) for j, gt in enumerate(items[i]["r"]["periods"]) if j not in matched[i]]
            overlap, j = max(candidates, default=(0, -1))
            success = overlap >= threshold
            hits.append(int(success))
            if success:
                matched[i].add(j)
                if abs(threshold - .5) < 1e-6:
                    gt = items[i]["r"]["periods"][j]
                    errors.append((abs(gt[0] - proposal[0]) + abs(gt[1] - proposal[1])) / 2)
        precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        key = round(float(threshold), 2)
        ap[key] = float(sum(envelope[j] / ground for j, hit in enumerate(hits) if hit))
        recall[key] = sum(map(len, matched.values())) / ground
    return ap, recall, float(np.mean(errors)) if errors else None


def spatial_score(items):
    intersections = unions = dice_n = dice_d = n = 0
    for item in items:
        relevant = np.asarray(item["valid"], dtype=bool) & np.array([any(a <= (i + .5) * item["r"]["duration"] / T < b for a, b in item["r"]["periods"]) for i in range(T)])
        if item["r"]["cls"] != 2:
            continue
        for pred, truth in zip(item["spatial"][relevant] >= .5, item["mask"][relevant] >= .5):
            intersections += np.logical_and(pred, truth).sum()
            unions += np.logical_or(pred, truth).sum()
            dice_n += 2 * np.logical_and(pred, truth).sum()
            dice_d += pred.sum() + truth.sum()
            n += 1
    return (float(intersections / unions) if unions else None, float(dice_n / dice_d) if dice_d else None, n)


def metrics(items, cutoff):
    ap, ar, err = localization(items, cutoff)
    actual = [item["r"]["cls"] for item in items]
    predicted = [item["category"] for item in items]
    iou, dice, count = spatial_score(items)
    known = [item for item in items if item["r"]["cls"] != 3]
    time_f1 = {}
    for channel, label in enumerate(("Audio temporal F1 (known)", "Visual temporal F1 (known)")):
        truth = [int(item["r"]["cls"] == channel + 1 and any(a <= (i + .5) * item["r"]["duration"] / T < b for a, b in item["r"]["periods"])) for item in known for i in range(T)]
        pred = [int(p >= .5) for item in known for p in item["modal"][:, channel]]
        time_f1[label] = float(f1_score(truth, pred, zero_division=0)) if truth else None
    return {"N videos": len(items), "AP@0.50": ap.get(.5), "AP@0.75": ap.get(.75), "AP@0.95": ap.get(.95),
            "Average AP": float(np.mean(list(ap.values()))) if ap else None,
            "AR (0.50:0.95)": float(np.mean(list(ar.values()))) if ar else None,
            "Boundary error (s)": err, "Modality accuracy": float(accuracy_score(actual, predicted)),
            "Modality macro F1": float(f1_score(actual, predicted, labels=list(range(4)), average="macro", zero_division=0)),
            "Spatial proxy IoU": iou, "Spatial proxy Dice": dice, "Spatial proxy evaluated frames": count,
            "True mask IoU": None, **time_f1}, ap


def select_cutoff(items):
    return max(np.arange(.25, .76, .05), key=lambda x: (metrics(items, x)[0]["Average AP"] or 0))


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def architecture_figure():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(11.5, 5), layout="constrained")
    ax.set(xlim=(0, 11.5), ylim=(0, 5))
    ax.axis("off")
    boxes = [(0.2, 3.4, 1.8, .8, "Video frames"), (0.2, 1.4, 1.8, .8, "Audio windows"),
             (2.4, 3.4, 1.8, .8, "Visual encoder"), (2.4, 1.4, 1.8, .8, "Audio encoder"),
             (4.6, 2.4, 1.7, .8, "Timeline alignment"), (6.65, 2.4, 1.7, .8, "Bidirectional cross-attention\n+ disagreement gate"),
             (9.1, 3.65, 2.1, .8, "Temporal + boundary"), (9.1, 2.35, 2.1, .8, "Modality class + time"),
             (9.1, 1.05, 2.1, .8, "Face-region proxy map")]
    for x, y, w, h, label in boxes:
        color = "#E5EEF3" if x < 6 else "#DDE9E4" if x < 9 else "#F2E8E0"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07", facecolor=color, edgecolor="#3B4B58"))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)
    arrows = [((2, 3.8), (2.4, 3.8)), ((2, 1.8), (2.4, 1.8)), ((4.2, 3.8), (4.6, 3.05)),
              ((4.2, 1.8), (4.6, 2.55)), ((6.3, 2.8), (6.65, 2.8)),
              ((8.35, 2.8), (9.1, 4.05)), ((8.35, 2.8), (9.1, 2.75)),
              ((8.35, 2.8), (9.1, 1.45))]
    for a, b in arrows:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color="#53616D", lw=1.2))
    ax.plot([4.2, 4.35, 8.75], [3.4, .55, .55], color="#53616D", lw=1)
    ax.add_patch(FancyArrowPatch((8.75, .55), (9.1, 1.05), arrowstyle="-|>", mutation_scale=11, color="#53616D", lw=1.2))
    ax.text(6.3, .35, "visual feature skip", ha="center", fontsize=8, color="#53616D")
    ax.set_title("Modality-resolved spatio-temporal localization architecture")
    fig.savefig(OUT / "figure_1_architecture.png", dpi=300)
    plt.close(fig)


def curve_figure(history):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    epoch = [h["epoch"] for h in history]
    for label, color in (("temporal", "#366985"), ("modality", "#BA7654"), ("spatial_proxy", "#63875B")):
        axes[0].plot(epoch, [h["train"][label] for h in history], color=color, label=f"{label} train")
        axes[0].plot(epoch, [h["dev"][label] for h in history], color=color, linestyle="--", label=f"{label} dev")
    axes[0].set(xlabel="Epoch", ylabel="Unweighted loss", title="Multi-task loss components")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    axes[1].plot(epoch, [h["dev_ap"] for h in history], marker="o", label="Dev average AP")
    axes[1].plot(epoch, [h["dev_modality_f1"] for h in history], marker="s", label="Dev modality macro F1")
    axes[1].set(xlabel="Epoch", ylabel="Score", title="Validation-based model selection", ylim=(0, 1))
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "figure_2_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def qualitative_figure(items, cache, cutoff):
    selected = []
    for cls in (1, 2, 3):
        candidates = sorted((x for x in items if x["r"]["cls"] == cls), key=lambda x: hashlib.sha256(x["r"]["path"].encode()).hexdigest())
        if candidates:
            selected.append(candidates[0])
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.5), layout="constrained")
    for row, item in enumerate(selected):
        r = item["r"]
        ax = axes[row, 0]
        duration = r["duration"]
        timeline = np.arange(T) * duration / T
        ax.step(timeline, item["time"], where="post", color="#295F87", label="Predicted fake probability")
        ax.axhline(cutoff, color="gray", linestyle=":", linewidth=1, label="Dev threshold")
        for j, (a, b) in enumerate(r["periods"]):
            ax.axvspan(a, b, alpha=.2, color="#B86557", label="Ground truth" if j == 0 else None)
        for j, (a, b, score) in enumerate(proposals(item["time"], duration, cutoff, item["boundary"])):
            ax.hlines(.93, a, b, color="#224B72", lw=3, label="Predicted interval" if j == 0 else None)
        ax.set(xlim=(0, duration), ylim=(0, 1.05), xlabel="Original video time (s)", ylabel="Fake probability",
               title=f"Truth: {CLASSES[r['cls']]} | predicted: {CLASSES[item['category']]}")
        if row == 0:
            ax.legend(frameon=False, fontsize=7, ncol=2)
        visual = axes[row, 1]
        middle = int(np.clip(np.mean(r["periods"][0]) * T / duration, 0, T - 1))
        v, a, y, modal, boundary, mask, valid = extract(r, cache)
        visual.imshow(v[middle, 0], cmap="gray", vmin=0, vmax=255)
        if r["cls"] in (2, 3) and valid[middle]:
            visual.contour(cv2.resize(mask[middle], (W, H), interpolation=cv2.INTER_NEAREST), levels=[.5], colors=["#22B8A8"], linewidths=1.3)
            visual.imshow(cv2.resize(item["spatial"][middle], (W, H)), cmap="magma", alpha=.35, vmin=0, vmax=1)
            visual.set_title("Face proxy outline + predicted heatmap")
        else:
            visual.set_title("Spatial proxy unavailable or audio-only")
        visual.axis("off")
    for row in range(len(selected), 3):
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("Deterministically selected test examples (hash order)")
    fig.savefig(OUT / "figure_3_localization_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def benchmark(model, rows, cache, device):
    n = min(64, len(rows))
    delays = []
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for v, a, y, m, b, mask, valid, cls, index in loader(rows[:n], cache, 1, 0):
            v, a = v.to(device), a.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(v, a)
            if device.type == "cuda":
                torch.cuda.synchronize()
            delays.append((time.perf_counter() - start) * 1000)
    return float(np.median(delays)), torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None, n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=500)
    parser.add_argument("--dev-per-class", type=int, default=100)
    parser.add_argument("--test-per-class", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    args, _ = parser.parse_known_args()
    if min(args.train_per_class, args.dev_per_class, args.test_per_class, args.epochs, args.batch) < 1 or args.workers < 0:
        parser.error("invalid sample count, epoch, batch or worker value")
    cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade.is_file():
        raise FileNotFoundError(f"Face proxy detector is unavailable: {cascade}")
    seed_all()
    all_rows, audit = load_records()
    selected, strata = choose(all_rows, {"train": args.train_per_class, "dev": args.dev_per_class, "test": args.test_per_class})
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "feature_cache"
    cache.mkdir(exist_ok=True)
    source_file = globals().get("__file__")
    if source_file and Path(source_file).is_file() and Path(source_file).resolve() != (OUT / "phase_4_proposed_model.py").resolve():
        shutil.copy2(source_file, OUT / "phase_4_proposed_model.py")
    print(f"Preparing {len(selected):,} of {len(all_rows):,} LAV-DF videos", flush=True)
    usable, errors, proxy_by_split = [], collections.Counter(), collections.Counter()
    def prepare(row):
        try:
            arrays = extract(row, cache)
            return row, None, bool(arrays[5].any())
        except (ValueError, OSError, subprocess.TimeoutExpired, cv2.error) as exc:
            return None, type(exc).__name__ + ": " + str(exc)[:80], False
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, (row, error, has_proxy) in enumerate(pool.map(prepare, selected), 1):
            if error:
                errors[error] += 1
            else:
                usable.append(row)
                proxy_by_split[row["split"]] += int(has_proxy)
            if i % 250 == 0:
                print(f"Prepared {i:,}/{len(selected):,}", flush=True)
    split = {name: [r for r in usable if r["split"] == name] for name in ("train", "dev", "test")}
    if any(len(rows) < 2 or len({r["cls"] for r in rows}) < 2 for rows in split.values()):
        raise RuntimeError("Not enough valid samples or classes in a split")
    if proxy_by_split["train"] < 10 or proxy_by_split["dev"] < 1 or proxy_by_split["test"] < 1:
        raise RuntimeError(f"Insufficient detected face-region proxies across splits: {dict(proxy_by_split)}")
    config = {"seed": SEED, "args": vars(args), "dataset": "LAV-DF", "audit": audit, "strata": strata,
              "selected": len(selected), "usable": len(usable), "positive_proxy_clips_by_split": dict(proxy_by_split),
              "splits": {k: len(v) for k, v in split.items()}, "extraction_errors": dict(errors),
              "spatial_supervision": "OpenCV Haar-detected whole-face box, propagated for one adjacent temporal bin; positive proxy only for visual-only intervals; no AV-interval spatial proxy without modality-specific timestamps",
              "true_spatial_mask_ground_truth": False, "loss_weights": {"temporal": 1., "modality": 1., "spatial_proxy": .5},
              "loss_definitions": {"temporal": "per-bin fake BCE + 0.35 start/end boundary BCE",
                                   "modality": "four-way clip cross-entropy + 0.4 per-bin two-modality BCE only for real, audio-only and visual-only clips",
                                   "spatial_proxy": "balanced detected-face-region BCE + soft Dice; equal positive/negative sampled face bins where available"},
              "selection": "best dev score: 0.6 average temporal AP + 0.4 modality macro F1",
              "timeline": f"{T} equal-duration bins; video timestamps retained in seconds", "frame_shape": [H, W],
              "proxy_map_shape": [S, S], "audio": "mono 16kHz, 32 log-spectral bands", "limitations": [
                  "Face boxes are coarse pseudo labels, not manipulated-pixel ground truth; proxy IoU cannot be called true localization IoU.",
                  "Selection uses stratified subsamples of official LAV-DF splits.",
                  "For audio-visual clips, modality is supervised at clip level only; modality-specific interval ground truth is unavailable.",
                  "Spatial proxy metrics cover visual-only intervals; audio-visual proxy metrics and true mask IoU remain unavailable."],
              "torch_version": torch.__version__, "opencv_version": cv2.__version__}
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    architecture_figure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Proposed().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=.5, patience=2)
    training = loader(split["train"], cache, args.batch, args.workers, True)
    validation = loader(split["dev"], cache, args.batch, args.workers)
    best, stale, history = -1., 0, []
    checkpoint = OUT / "best_model.pt"
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss = pass_epoch(model, training, device, opt)
        dev_loss = pass_epoch(model, validation, device)
        dev_predictions = predictions(model, split["dev"], cache, device, args.batch * 2)
        cutoff = select_cutoff(dev_predictions)
        dev_metrics, _ = metrics(dev_predictions, cutoff)
        score = .6 * (dev_metrics["Average AP"] or 0) + .4 * dev_metrics["Modality macro F1"]
        scheduler.step(score)
        contribution = train_loss["weighted_contributions"]
        positive = [x for x in contribution.values() if x > 0]
        imbalance = max(positive) / min(positive) if positive else None
        history.append({"epoch": epoch, "train": train_loss, "dev": dev_loss, "dev_ap": dev_metrics["Average AP"],
                        "dev_modality_f1": dev_metrics["Modality macro F1"], "dev_score": score,
                        "gradient_norm": train_loss["gradient_norm_mean"], "weighted_loss_ratio": imbalance, "lr": opt.param_groups[0]["lr"]})
        print(f"Epoch {epoch}: loss={train_loss['total']:.3f} AP={dev_metrics['Average AP']:.3f}", flush=True)
        if score > best + 1e-5:
            best, stale = score, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "cutoff": float(cutoff), "seed": SEED, "dev_score": score}, checkpoint)
        else:
            stale += 1
        (OUT / "training_history.json").write_text(json.dumps(history, indent=2))
        if stale >= 4:
            break
    elapsed = time.perf_counter() - started
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["state_dict"])
    test = predictions(model, split["test"], cache, device, args.batch * 2)
    overall, curve = metrics(test, state["cutoff"])
    overall = {"Model": "proposed cross-modal interaction", "Dataset": "LAV-DF", "Split": "test", **overall,
               "Spatial supervision": "detected face-box proxy; no true mask"}
    categories = []
    real_items = [item for item in test if item["r"]["cls"] == 0]
    for cls in (1, 2, 3):
        subset = [item for item in test if item["r"]["cls"] == cls]
        result, _ = metrics(subset + real_items, state["cutoff"])
        categories.append({"Manipulation": CLASSES[cls], "Fake videos": len(subset), "Real controls": len(real_items),
                           "AP@0.50": result["AP@0.50"], "AP@0.75": result["AP@0.75"],
                           "Average AP": result["Average AP"],
                           "Modality accuracy on fake": float(np.mean([item["category"] == cls for item in subset])) if subset else None,
                           "Spatial proxy IoU": spatial_score(subset)[0], "True mask IoU": None})
    latency, peak, latency_n = benchmark(model, split["test"], cache, device)
    complexity = [{"Model": "proposed cross-modal interaction", "Trainable parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "Total parameters": sum(p.numel() for p in model.parameters()), "MACs": None,
                   "MACs status": "not measured", "Median forward latency (ms/video)": latency,
                   "Peak allocated GPU memory (MiB)": peak, "Training wall time (s)": elapsed,
                   "Latency sample size": latency_n, "Device": str(device),
                   "Input": f"{T} aligned bins; {H}x{W} grayscale; mono 16kHz audio; {ADIM} spectral bands",
                   "Latency scope": "model forward only; excludes decoding and feature extraction"}]
    save_csv(OUT / "table_1_overall_performance.csv", [overall])
    save_csv(OUT / "table_2_modality_performance.csv", categories)
    save_csv(OUT / "table_3_model_complexity.csv", complexity)
    curve_figure(history)
    qualitative_figure(test, cache, state["cutoff"])
    (OUT / "metrics.json").write_text(json.dumps({"overall": overall, "categories": categories, "complexity": complexity,
                                                    "test_AP_by_tIoU": {str(k): v for k, v in curve.items()},
                                                    "best_epoch": state["epoch"], "dev_cutoff": state["cutoff"]}, indent=2))
    print(f"Output: {OUT}")
    for name in ("figure_1_architecture.png", "figure_2_training_curves.png", "figure_3_localization_examples.png",
                 "table_1_overall_performance.csv", "table_2_modality_performance.csv", "table_3_model_complexity.csv"):
        print(name)


if __name__ == "__main__":
    main()

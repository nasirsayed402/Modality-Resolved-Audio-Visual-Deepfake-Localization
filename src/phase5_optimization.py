# Author: nasir
# Date: 2026-08-05 03:05:47
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import resource
import shutil
import statistics
import time
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

OUT = Path("/results/phase_5_optimization")
SEEDS = (4172026, 4172037)
FINAL_SEED = 4172048
EMBEDDED_PHASE4_SOURCE = r'''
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
    signature = f"phase4-v2|{r['path']}|{T}|{H}|{W}|{S}|{r['duration']}"
    path = cache / (hashlib.sha256(signature.encode()).hexdigest() + ".npz")
    if path.is_file():
        try:
            with np.load(path) as z:
                return tuple(z[k] for k in ("v", "a", "y", "modal", "boundary", "mask", "valid"))
        except (OSError, ValueError):
            path.unlink()
    previous = f"phase4-v1|{r['path']}|{T}|{H}|{W}|{S}|{r['duration']}"
    old = cache / (hashlib.sha256(previous.encode()).hexdigest() + ".npz")
    if old.is_file():
        try:
            with np.load(old) as z:
                v, a, y, modal, boundary, mask, valid = (z[k] for k in ("v", "a", "y", "modal", "boundary", "mask", "valid"))
            mask, valid = mask.copy(), valid.copy()
            if r["cls"] in (0, 1):
                valid[:] = 1
            elif r["cls"] == 2:
                valid[y == 0] = 1
            else:
                mask[:] = 0
                valid[:] = 0
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, v=v, a=a, y=y, modal=modal, boundary=boundary, mask=mask, valid=valid)
            temp.replace(path)
            return v, a, y, modal, boundary, mask, valid
        except (OSError, ValueError, KeyError):
            pass
    cap = cv2.VideoCapture(r["path"])
    if not cap.isOpened():
        raise ValueError("video open failed")
    video = np.empty((T, 1, H, W), np.uint8)
    masks = np.zeros((T, S, S), np.uint8)
    valid = np.ones(T, np.uint8) if r["cls"] in (0, 1) else np.zeros(T, np.uint8)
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
            if r["cls"] == 2:
                if not y[i]:
                    valid[i] = 1
                else:
                    if i % 2 == 0 or box is None:
                        box = face_box(gray)
                    if box is not None:
                        valid[i] = 1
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


def append_predictions(result, outputs, mask, valid, index, rows):
    tm = torch.sigmoid(outputs["time"]).detach().cpu().numpy()
    mod = torch.sigmoid(outputs["modal_time"]).detach().cpu().numpy()
    bc = torch.sigmoid(outputs["boundary"]).detach().cpu().numpy()
    spat = torch.sigmoid(outputs["spatial"]).detach().cpu().numpy()
    category = outputs["modal_video"].argmax(1).detach().cpu().numpy()
    for j, k in enumerate(index.tolist()):
        result.append({"r": rows[k], "time": tm[j], "modal": mod[j], "boundary": bc[j], "spatial": spat[j],
                       "category": int(category[j]), "mask": mask[j].numpy(), "valid": valid[j].numpy()})


def pass_epoch(model, data, device, optimizer=None, collect=False):
    training = optimizer is not None
    model.train(training)
    totals = {}
    gradient_norms = []
    collected = []
    for v, a, y, m, b, mask, valid, cls, i in data:
        v, a, y, m, b, mask, valid, cls = [x.to(device, non_blocking=True) for x in (v, a, y, m, b, mask, valid, cls)]
        with torch.set_grad_enabled(training):
            outputs = model(v, a)
            losses = objectives(outputs, y, m, b, mask, valid, cls)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                gradient_norms.append(norm.detach())
                optimizer.step()
        for key, value in losses.items():
            totals[key] = totals.get(key, 0) + value.detach() * len(cls)
        if collect:
            append_predictions(collected, outputs, mask.cpu(), valid.cpu(), i, data.dataset.rows)
    averages = {k: float(v / len(data.dataset)) for k, v in totals.items()}
    norms = torch.stack(gradient_norms) if gradient_norms else None
    averages["gradient_norm_mean"] = float(norms.mean()) if norms is not None else None
    averages["gradient_norm_max"] = float(norms.max()) if norms is not None else None
    averages["weighted_contributions"] = {"temporal": averages["temporal"], "modality": averages["modality"],
                                            "spatial_proxy": .5 * averages["spatial_proxy"]}
    return (averages, collected) if collect else averages


def predictions(model, rows, cache, device, batch):
    model.eval()
    result = []
    with torch.inference_mode():
        for v, a, y, m, b, mask, valid, cls, index in loader(rows, cache, batch, 0):
            outputs = model(v.to(device), a.to(device))
            append_predictions(result, outputs, mask, valid, index, rows)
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
    ground = sum(len(item["r"]["periods"]) for item in items)
    if not ground:
        return .5
    def ap_half(cutoff):
        ranked = sorted([(p[2], i, p[:2]) for i, item in enumerate(items)
                         for p in proposals(item["time"], item["r"]["duration"], cutoff, item["boundary"])], reverse=True)
        matched = collections.defaultdict(set)
        hits = []
        for score, i, p in ranked:
            overlap, j = max(((tiou(p, gt), j) for j, gt in enumerate(items[i]["r"]["periods"]) if j not in matched[i]), default=(0, -1))
            hit = overlap >= .5
            hits.append(hit)
            if hit:
                matched[i].add(j)
        precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        return sum(envelope[j] for j, hit in enumerate(hits) if hit) / ground
    return float(max(np.arange(.25, .76, .1), key=ap_half))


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
    parser.add_argument("--batch", type=int, default=32)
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
              "proposal_cutoff_selection": "maximize dev AP@0.50 over thresholds 0.25, 0.35, ..., 0.75; use once on test",
              "timeline": f"{T} equal-duration bins; video timestamps retained in seconds", "frame_shape": [H, W],
              "cache_format": "uncompressed NPZ with uint8 video frames and float16 audio; compatible v1 cache entries migrated",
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
        dev_loss, dev_predictions = pass_epoch(model, validation, device, collect=True)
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
        print(f"Epoch {epoch}: train={train_loss['total']:.3f} dev={dev_loss['total']:.3f} AP={dev_metrics['Average AP']:.3f} modality F1={dev_metrics['Modality macro F1']:.3f} loss ratio={imbalance:.2f}", flush=True)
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
'''
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "savefig.dpi": 300})


def phase4_module(path):
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(path)
        source = path.read_bytes()
        spec = importlib.util.spec_from_file_location("phase4_proposed", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, source, "separate file"
    if not EMBEDDED_PHASE4_SOURCE:
        raise RuntimeError("Bundled Phase 4 model source is missing")
    module = types.ModuleType("phase4_proposed_embedded")
    exec(compile(EMBEDDED_PHASE4_SOURCE, "phase_4_model_source.py", "exec"), module.__dict__)
    return module, EMBEDDED_PHASE4_SOURCE.encode("utf-8"), "bundled source"


def seed_all(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plan(args):
    base = {"learning_rate": args.lr, "bins": 16, "spatial_weight": .5,
            "optimizer": "AdamW", "weight_decay": .02, "batch_size": args.batch}
    trials = [("reference", "reference", "default", dict(base))]
    for value in (args.lr / 2, args.lr * 2):
        trials.append((f"lr_{value:g}", "learning rate", value, dict(base, learning_rate=value)))
    for value in (8, 24):
        trials.append((f"bins_{value}", "temporal bins", value, dict(base, bins=value)))
    for value in (.25, 1.):
        trials.append((f"spatial_{value:g}", "spatial loss weight", value, dict(base, spatial_weight=value)))
    if args.extended:
        trials.extend([("sgd", "optimizer", "SGD", dict(base, optimizer="SGD")),
                       ("weight_decay_0", "weight decay", 0., dict(base, weight_decay=0.)),
                       ("batch_64", "batch size", 64, dict(base, batch_size=64))])
    return trials


def prepare_features(p4, rows, cache, bins, workers):
    p4.T = bins
    errors = collections.Counter()
    prepared, proxies = [], collections.Counter()
    def work(row):
        try:
            data = p4.extract(row, cache)
            return row, None, bool(data[5].any())
        except (OSError, ValueError, RuntimeError, p4.subprocess.TimeoutExpired, p4.cv2.error) as exc:
            return None, type(exc).__name__ + ": " + str(exc)[:70], False
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        tasks = {pool.submit(work, row): j for j, row in enumerate(rows)}
        for i, task in enumerate(concurrent.futures.as_completed(tasks), 1):
            row, error, proxy = task.result()
            if error:
                errors[error] += 1
            else:
                prepared.append((tasks[task], row))
                proxies[row["split"]] += int(proxy)
            if i % 100 == 0 or i == len(rows):
                elapsed = time.perf_counter() - started
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                print(f"  {i:,}/{len(rows):,} clips", flush=True)
    return [row for _, row in sorted(prepared)], dict(errors), dict(proxies)


class MemoryClips(torch.utils.data.Dataset):
    def __init__(self, p4, rows, cache):
        self.rows = rows
        self.examples = []
        for r in rows:
            arrays = p4.extract(r, cache)
            self.examples.append(tuple(torch.from_numpy(x) for x in arrays))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        v, a, y, m, b, mask, valid = self.examples[i]
        return (v.float().div_(255), a.float(), y.float(), m.float(), b.float(),
                mask.float(), valid.bool(), torch.tensor(self.rows[i]["cls"]), i)


def install_memory_loader(p4):
    original = p4.loader
    datasets = {}

    def loader(rows, cache, batch, workers, shuffle=False):
        key = (p4.T, tuple(r["path"] for r in rows))
        if key not in datasets:
            print(f"Loading {len(rows)} clips at {p4.T} bins into RAM once", flush=True)
            datasets[key] = MemoryClips(p4, rows, cache)
        return torch.utils.data.DataLoader(datasets[key], batch_size=batch, shuffle=shuffle,
                                            num_workers=0, pin_memory=torch.cuda.is_available())

    p4.loader = loader
    return original


def train_batches(p4, rows, cache, batch_size, device, gpu_cache, rng):
    if device.type != "cuda" or not gpu_cache:
        for samples in p4.loader(rows, cache, batch_size, 0, True):
            yield samples[:8]
        return
    key = (p4.T, tuple(r["path"] for r in rows))
    if key not in gpu_cache["data"] and key not in gpu_cache["disabled"]:
        ram = p4.loader(rows, cache, batch_size, 0)
        required = len(rows) * p4.T * (p4.H * p4.W + p4.S * p4.S + p4.ADIM + 20) * 4
        free, total = torch.cuda.mem_get_info(device)
        if required * 1.5 > free * .35:
            print("  GPU cache skipped", flush=True)
            gpu_cache["disabled"].add(key)
        else:
            print(f"  GPU cache: {len(rows)} clips", flush=True)
            try:
                packed = [[] for _ in range(8)]
                for samples in ram:
                    for j, tensor in enumerate(samples[:8]):
                        packed[j].append(tensor.to(device, non_blocking=False))
                gpu_cache["data"][key] = tuple(torch.cat(column) for column in packed)
            except torch.cuda.OutOfMemoryError:
                packed = None
                torch.cuda.empty_cache()
                gpu_cache["disabled"].add(key)
                print("  GPU clip cache could not fit; using RAM loader", flush=True)
    if key in gpu_cache["data"]:
        packed = gpu_cache["data"][key]
        for idx in torch.randperm(len(rows), generator=rng).split(batch_size):
            yield tuple(column[idx.to(device)] for column in packed)
    else:
        for samples in p4.loader(rows, cache, batch_size, 0, True):
            yield samples[:8]


def train_epoch(p4, model, rows, cache, cfg, device, optimizer, gpu_cache):
    model.train()
    count, loss_sum, norm_sum = 0, 0., 0.
    components_sum = collections.Counter()
    batches = train_batches(p4, rows, cache, cfg["batch_size"], device, gpu_cache, cfg.get("_train_rng"))
    scaler = cfg.get("_scaler")
    for video, audio, fake, modality, boundary, mask, valid, cls in batches:
        video, audio, fake, modality, boundary, mask, valid, cls = [x.to(device, non_blocking=True) for x in (video, audio, fake, modality, boundary, mask, valid, cls)]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
            output = model(video, audio)
            components = p4.objectives(output, fake, modality, boundary, mask, valid, cls)
            total = components["temporal"] + components["modality"] + cfg["spatial_weight"] * components["spatial_proxy"]
        optimizer.zero_grad(set_to_none=True)
        if scaler is None:
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        else:
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            scaler.step(optimizer)
            scaler.update()
        count += len(cls)
        loss_sum += float(total.detach()) * len(cls)
        norm_sum += float(norm.detach())
        for key in ("temporal", "modality", "spatial_proxy"):
            components_sum[key] += float(components[key].detach()) * len(cls)
    return {"loss": loss_sum / count, "gradient_norm": norm_sum / max(1, math.ceil(count / cfg["batch_size"])),
            "component_losses": {k: v / count for k, v in components_sum.items()},
            "spatial_weighted_loss": cfg["spatial_weight"] * components_sum["spatial_proxy"] / count}


def score(p4, model, rows, cache, cfg, device):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.get("_scaler") is not None):
        output = p4.predictions(model, rows, cache, device, cfg["batch_size"] * 2)
    threshold = .5
    measured, curve = p4.metrics(output, threshold)
    composite = .50 * (measured["Average AP"] or 0) + .35 * measured["Modality macro F1"] + .15 * (measured["Spatial proxy IoU"] or 0)
    return measured, float(composite), float(threshold)


def fit(p4, cfg, rows, cache, seed, epochs, patience, device, amp, gpu_cache):
    seed_all(seed)
    p4.T = cfg["bins"]
    model = p4.Proposed().to(device)
    if cfg["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["learning_rate"], momentum=.9, weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    cfg = dict(cfg, _scaler=torch.amp.GradScaler("cuda") if amp and device.type == "cuda" else None,
               _train_rng=torch.Generator().manual_seed(seed))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=1)
    best, chosen, stale, trace = -1., None, 0, []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        progress = train_epoch(p4, model, rows["train"], cache, cfg, device, optimizer, gpu_cache)
        metrics, composite, threshold = score(p4, model, rows["dev"], cache, cfg, device)
        scheduler.step(composite)
        trace.append({"epoch": epoch, "train_loss": progress["loss"], "gradient_norm": progress["gradient_norm"],
                      "dev_composite": composite, "dev_ap": metrics["Average AP"], "dev_modality_f1": metrics["Modality macro F1"],
                      "dev_spatial_proxy_iou": metrics["Spatial proxy IoU"], "lr": optimizer.param_groups[0]["lr"]})
        print(f"  epoch {epoch}: AP={metrics['Average AP']:.3f}", flush=True)
        if composite > best + 1e-5:
            best, stale = composite, 0
            chosen = {"epoch": epoch, "cutoff": threshold, "metrics": metrics, "composite": composite}
        else:
            stale += 1
        if stale >= patience:
            break
    elapsed = time.perf_counter() - start
    latency, memory, n = p4.benchmark(model, rows["dev"][:8], cache, device)
    return {"seed": seed, "chosen": chosen, "seconds": elapsed, "inference_ms": latency,
            "gpu_memory_mib": memory, "history": trace, "last_epoch": len(trace)}


def final_training(p4, cfg, rows, cache, epochs, device, amp, gpu_cache):
    seed_all(FINAL_SEED)
    p4.T = cfg["bins"]
    model = p4.Proposed().to(device)
    if cfg["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["learning_rate"], momentum=.9, weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    cfg = dict(cfg, _scaler=torch.amp.GradScaler("cuda") if amp and device.type == "cuda" else None,
               _train_rng=torch.Generator().manual_seed(FINAL_SEED))
    history = []
    for epoch in range(epochs):
        record = train_epoch(p4, model, rows["train"], cache, cfg, device, optimizer, gpu_cache)
        history.append(record)
        print(f"Final epoch {epoch + 1}/{epochs}: loss={record['loss']:.4f}", flush=True)
    checkpoint = OUT / "selected_model.pt"
    torch.save({"state_dict": model.state_dict(), "seed": FINAL_SEED, "epochs": epochs,
                "configuration": {k: v for k, v in cfg.items() if not k.startswith("_")},
                "selection": "two-stage search; final configuration selected by mean validation score across two fixed seeds"}, checkpoint)
    return checkpoint, history


def summary_stats(values):
    good = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return (float(np.mean(good)) if good else None, float(np.std(good, ddof=1)) if len(good) > 1 else None)


def aggregate(name, factor, level, cfg, results, confirmed):
    fields = {"Validation composite": "composite", "Average AP": "Average AP", "AP@0.50": "AP@0.50",
              "Modality macro F1": "Modality macro F1", "Spatial proxy IoU": "Spatial proxy IoU"}
    row = {"Experiment": name, "Factor": factor, "Level": level, "Stage": "confirmed" if confirmed else "screen only",
           "Eligible for selection": bool(confirmed), "Runs": len(results), "Seeds": ";".join(str(x["seed"]) for x in results),
           "Learning rate": cfg["learning_rate"], "Temporal bins": cfg["bins"], "Spatial loss weight": cfg["spatial_weight"],
           "Optimizer": cfg["optimizer"], "Weight decay": cfg["weight_decay"], "Batch size": cfg["batch_size"]}
    for label, key in fields.items():
        vals = [x["chosen"]["composite"] if key == "composite" else x["chosen"]["metrics"][key] for x in results]
        row[label + " mean"], row[label + " SD"] = summary_stats(vals)
    for label, key in (("Training time (s)", "seconds"), ("Forward latency (ms)", "inference_ms"),
                       ("Peak GPU memory (MiB)", "gpu_memory_mib")):
        row[label + " mean"], row[label + " SD"] = summary_stats(x[key] for x in results)
    row["Best epoch median"] = float(np.median([x["chosen"]["epoch"] for x in results]))
    row["Early stop count"] = sum(x["stopped_early"] for x in results)
    return row


def csv_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(rows):
    baseline = next(r for r in rows if r["Experiment"] == "reference")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for ax, factor, xlabel in zip(axes, ("learning rate", "spatial loss weight"), ("Learning rate", "Spatial loss weight")):
        relevant = sorted([r for r in rows if r["Factor"] == factor] + [baseline], key=lambda r: r["Learning rate"] if factor == "learning rate" else r["Spatial loss weight"])
        xs = [r["Learning rate"] if factor == "learning rate" else r["Spatial loss weight"] for r in relevant]
        ys = [r["Validation composite mean"] for r in relevant]
        err = [r["Validation composite SD"] or 0 for r in relevant]
        ax.errorbar(xs, ys, yerr=err, fmt="o-", capsize=3, color="#326D89")
        for x, y, row in zip(xs, ys, relevant):
            if row["Stage"] == "screen only":
                ax.scatter(x, y, facecolors="white", edgecolors="#326D89", s=50, zorder=5)
        ax.set(xlabel=xlabel, ylabel="Validation composite score", title=f"Sensitivity to {factor}")
        if factor == "learning rate":
            ax.set_xscale("log")
        ax.grid(alpha=.2)
    fig.savefig(OUT / "figure_1_hyperparameter_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    lengths = sorted([r for r in rows if r["Factor"] == "temporal bins"] + [baseline], key=lambda r: r["Temporal bins"])
    x = [r["Temporal bins"] for r in lengths]
    for key, color in (("Average AP", "#315C7C"), ("AP@0.50", "#A96356")):
        ax.errorbar(x, [r[key + " mean"] for r in lengths], yerr=[r[key + " SD"] or 0 for r in lengths],
                    marker="o", capsize=3, color=color, label=key)
    for r in lengths:
        if r["Stage"] == "screen only":
            ax.scatter([r["Temporal bins"]] * 2, [r["Average AP mean"], r["AP@0.50 mean"]],
                       facecolors="white", edgecolors="#315C7C", s=48, zorder=5)
    ax.set(xlabel="Aligned temporal bins per video", ylabel="LAV-DF dev localization AP", title="Temporal resolution sensitivity", xticks=x, ylim=(0, 1))
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(OUT / "figure_2_temporal_window_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for r in rows:
        ax.errorbar(r["Training time (s) mean"], r["Validation composite mean"],
                    xerr=r["Training time (s) SD"] or 0, yerr=r["Validation composite SD"] or 0,
                    marker="o", capsize=2, linestyle="none", color="#4C7591" if r["Temporal bins"] == 16 else "#B47D57",
                    markerfacecolor="white" if r["Stage"] == "screen only" else None)
        ax.annotate(r["Experiment"], (r["Training time (s) mean"], r["Validation composite mean"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set(xlabel="Mean training time per run (s)", ylabel="Validation composite score", title="Validation performance versus training cost")
    ax.grid(alpha=.2)
    fig.savefig(OUT / "figure_3_optimization_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase4-script", type=Path, default=None)
    parser.add_argument("--train-per-class", type=int, default=150)
    parser.add_argument("--dev-per-class", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--shortlist", type=int, default=2)
    parser.add_argument("--disk-cache", action="store_true")
    parser.add_argument("--no-gpu-cache", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args, _ = parser.parse_known_args()
    if min(args.train_per_class, args.dev_per_class, args.epochs, args.patience, args.batch, args.shortlist) < 1 or args.workers < 0 or args.lr <= 0:
        parser.error("invalid search parameters")
    p4, phase4_bytes, phase4_mode = phase4_module(args.phase4_script)
    seed_all(SEEDS[0])
    all_rows, audit = p4.load_records()
    fixed_rows, strata = p4.choose([r for r in all_rows if r["split"] != "test"],
                                   {"train": args.train_per_class, "dev": args.dev_per_class})
    if not fixed_rows or not any(r["split"] == "dev" for r in fixed_rows):
        raise RuntimeError("Training and dev samples required")
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "feature_cache"
    cache.mkdir(exist_ok=True)
    (OUT / "phase_4_model_source.py").write_bytes(phase4_bytes)
    source = globals().get("__file__")
    if source and Path(source).is_file() and Path(source).resolve() != (OUT / "phase_5_optimization.py").resolve():
        shutil.copy2(source, OUT / "phase_5_optimization.py")
    experiments = plan(args)
    by_bins, extraction, proxy_coverage = {}, {}, {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_gpu and device.type != "cuda":
        raise RuntimeError("No CUDA GPU available to PyTorch; select a GPU accelerator in Kaggle settings")
    cpu_cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        print(f"Device: {torch.cuda.get_device_name(device)}", flush=True)
    else:
        print("Device: CPU", flush=True)

    def ensure_bins(bins):
        if bins in by_bins:
            return
        print(f"Preparing {len(fixed_rows)} clips", flush=True)
        by_bins[bins], extraction[bins], proxy_coverage[bins] = prepare_features(p4, fixed_rows, cache, bins, args.workers)
        subsets = {s: [r for r in by_bins[bins] if r["split"] == s] for s in ("train", "dev")}
        if any(len(subsets[s]) < 4 or len({r["cls"] for r in subsets[s]}) < 2 for s in subsets):
            raise RuntimeError(f"Insufficient usable examples at {bins} temporal bins")
        if len(by_bins[bins]) != len(fixed_rows):
            raise RuntimeError(f"Feature extraction failed at {bins} bins; fix failures before comparing identical samples: {extraction[bins]}")
        if proxy_coverage[bins].get("train", 0) < 5 or proxy_coverage[bins].get("dev", 0) < 1:
            raise RuntimeError(f"Insufficient face proxy coverage at {bins} temporal bins: {proxy_coverage[bins]}")

    if not args.disk_cache:
        install_memory_loader(p4)
    amp = device.type == "cuda" and not args.no_amp
    gpu_cache = {"data": {}, "disabled": set()} if not args.no_gpu_cache and device.type == "cuda" else None
    print(f"Search: {len(experiments)} runs", flush=True)
    runs_by_name = {}
    for name, factor, level, cfg in experiments:
        ensure_bins(cfg["bins"])
        rows = {s: [r for r in by_bins[cfg["bins"]] if r["split"] == s] for s in ("train", "dev")}
        print(f"Screen {name}: seed {SEEDS[0]} ({cfg['bins']} bins)", flush=True)
        run = fit(p4, cfg, rows, cache, SEEDS[0], args.epochs, args.patience, device, amp, gpu_cache)
        run["stopped_early"] = run["last_epoch"] < args.epochs
        runs_by_name[name] = [run]
        print(f"  score={run['chosen']['composite']:.3f}", flush=True)
    alternatives = sorted((item for item in experiments if item[0] != "reference"),
                          key=lambda item: (-runs_by_name[item[0]][0]["chosen"]["composite"], item[0]))
    confirmed = {"reference"} | {item[0] for item in alternatives[:args.shortlist]}
    print("Confirming: " + ", ".join(sorted(confirmed)), flush=True)
    for name, factor, level, cfg in experiments:
        if name not in confirmed:
            continue
        rows = {s: [r for r in by_bins[cfg["bins"]] if r["split"] == s] for s in ("train", "dev")}
        print(f"Confirm {name}: seed {SEEDS[1]} ({cfg['bins']} bins)", flush=True)
        run = fit(p4, cfg, rows, cache, SEEDS[1], args.epochs, args.patience, device, amp, gpu_cache)
        run["stopped_early"] = run["last_epoch"] < args.epochs
        runs_by_name[name].append(run)
        print(f"  score={run['chosen']['composite']:.3f}", flush=True)
    results = [aggregate(name, factor, level, cfg, runs_by_name[name], name in confirmed)
               for name, factor, level, cfg in experiments]
    details = [{"experiment": name, "factor": factor, "level": level, "config": cfg, "stage": "confirmed" if name in confirmed else "screen only",
                "runs": runs_by_name[name]} for name, factor, level, cfg in experiments]
    ranked = sorted((r for r in results if r["Eligible for selection"]),
                    key=lambda r: (-r["Validation composite mean"], r["Validation composite SD"] or 0,
                                            r["Training time (s) mean"], r["Experiment"]))
    selected = ranked[0]
    selected_cfg = next(cfg for name, factor, level, cfg in experiments if name == selected["Experiment"])
    rows = {s: [r for r in by_bins[selected_cfg["bins"]] if r["split"] == s] for s in ("train", "dev")}
    epochs = max(1, round(selected["Best epoch median"]))
    checkpoint, final_history = final_training(p4, selected_cfg, rows, cache, epochs, device, amp, gpu_cache)
    csv_table(OUT / "table_1_hyperparameter_results.csv", results)
    csv_table(OUT / "table_2_training_strategy_results.csv", [r for r in results if r["Factor"] in (
        "spatial loss weight", "optimizer", "weight decay", "batch size", "reference")])
    final = [{"Selected experiment": selected["Experiment"], "Selection rule": "first-seed screen, reference plus top alternatives confirmed; highest two-seed mean validation composite; no test access",
              "Justification": "0.50 temporal AP + 0.35 modality F1 + 0.15 face-proxy IoU, then SD and training time tie breaks",
              "Validation composite mean": selected["Validation composite mean"], "Validation composite SD": selected["Validation composite SD"],
              "Average AP mean": selected["Average AP mean"], "Modality macro F1 mean": selected["Modality macro F1 mean"],
              "Spatial proxy IoU mean": selected["Spatial proxy IoU mean"], "Number of selection seeds": len(SEEDS),
              "Selection seeds": ";".join(map(str, SEEDS)), "Screened configurations": len(experiments),
              "Confirmed configurations": len(confirmed), "Sweep runs": sum(map(len, runs_by_name.values())),
              "Final training seed": FINAL_SEED, "Final epochs": epochs,
              "Final checkpoint": str(checkpoint), "Train samples": len(rows["train"]), "Dev samples": len(rows["dev"]), **selected_cfg}]
    csv_table(OUT / "table_3_final_configuration.csv", final)
    figures(results)
    configuration = {"objective": "validation only; no test video loaded and no test outcome used", "seed_list": SEEDS, "final_seed": FINAL_SEED,
                     "number_of_sweep_runs": sum(map(len, runs_by_name.values())), "number_of_final_runs": 1,
                     "search_protocol": "screen every configuration with first fixed seed; confirm reference and best preset number of alternatives with second fixed seed; select only among confirmed configurations using two-seed mean",
                     "screen_only_configs": [n for n, _, _, _ in experiments if n not in confirmed],
                     "confirmed_configs": sorted(confirmed), "memory_cached_features": not args.disk_cache,
                     "cuda_training_amp": amp, "gpu_training_clip_cache_enabled": gpu_cache is not None,
                     "gpu_training_clip_cache_bin_count": len(gpu_cache["data"]) if gpu_cache else 0,
                     "dev_proposal_cutoff": .5, "latency_benchmark_dev_videos": 8,
                     "sampling": strata, "metadata_audit": audit, "same_video_ids_across_trials": True,
                     "extraction_errors_by_bins": extraction, "face_proxy_clips_by_bins_and_split": proxy_coverage,
                     "search": [dict(name=n, factor=f, level=l, config=c) for n, f, l, c in experiments],
                     "selection_formula": ".50 dev average AP + .35 dev modality macro F1 + .15 dev spatial face-proxy IoU",
                     "selected": final[0], "phase4_source_mode": phase4_mode,
                     "phase4_source_sha256": hashlib.sha256(phase4_bytes).hexdigest(),
                     "spatial_metric_scope": "visual-only face-box proxy, never true manipulated-pixel ground truth",
                     "controlled_constants": "audio 16kHz, center-of-bin visual sampling, no augmentation or pretrained weights; balanced per-category subsamples",
                     "excluded_factors": "audio sampling, visual sampling and pretraining are held fixed; no verified pretrained encoder checkpoint supplied",
                     "test_metadata_inspected_for_integrity": True, "test_videos_loaded": False,
                     "test_metrics_computed": False, "args": vars(args)}
    (OUT / "optimization_config.json").write_text(json.dumps(configuration, indent=2, default=str))
    (OUT / "run_histories.json").write_text(json.dumps({"sweeps": details, "final_training": final_history}, indent=2, default=str))
    print(f"Selected {selected['Experiment']}")
    print(f"Output: {OUT}; test videos not loaded or evaluated")
    for name in ("figure_1_hyperparameter_sensitivity.png", "figure_2_temporal_window_analysis.png", "figure_3_optimization_tradeoff.png",
                 "table_1_hyperparameter_results.csv", "table_2_training_strategy_results.csv", "table_3_final_configuration.csv"):
        print(name)


if __name__ == "__main__":
    main()

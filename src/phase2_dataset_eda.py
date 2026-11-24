# Author: nasir
# Date: 2026-08-09 21:37:57
import argparse
import collections
import csv
import datetime
import json
import math
import random
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOTS = {
    "LAV-DF": Path("/kaggle/input/datasets/elin75/localized-audio-visual-deepfake-dataset-lav-df"),
    "FakeAVCeleb": Path("/kaggle/input/datasets/shreyaty08/fakeavceleb"),
    "FaceForensics++": Path("/kaggle/input/datasets/xdxd003/ff-c23"),
}
OUT = Path("/results/phase_2_dataset_eda/")
SEED = 20260717
CLASSES = ["real", "audio-only", "visual-only", "audio-visual", "unknown"]
COLORS = ["#355C7D", "#6C96A8", "#C07B53", "#9B5372", "#999999"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10, "savefig.dpi": 300})


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def rate(stream):
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            value = number(Fraction(stream.get(key, "0")))
            if value and value > 0:
                return value
        except (ValueError, ZeroDivisionError, TypeError):
            pass
    return None


def new_record(dataset, path, category, source, split=None, subject=None, duration=None):
    return {"dataset": dataset, "path": path, "category": category, "source": source, "split": split,
            "subject": subject, "metadata_duration": number(duration), "segment_duration": None,
            "annotation_issue": None, "probe": None, "status": "not_probed"}


def intervals(periods, duration):
    if not isinstance(periods, list):
        return None
    spans = []
    for period in periods:
        if isinstance(period, (list, tuple)) and len(period) >= 2:
            a, b = number(period[0]), number(period[1])
        elif isinstance(period, dict):
            a = number(period.get("start", period.get("start_time")))
            b = number(period.get("end", period.get("end_time")))
        else:
            return None
        if a is None or b is None or a < 0 or b <= a or (duration is not None and b > duration + 0.15):
            return None
        spans.append((a, b))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return sum(b - a for a, b in merged)


def discover():
    records = []
    notes = {}
    for dataset, root in ROOTS.items():
        paths = sorted(root.rglob("*.mp4")) if root.is_dir() else []
        notes[dataset] = {"root_found": root.is_dir(), "annotation_type": "none", "metadata_records": None,
                          "duplicate_metadata_keys": 0, "unmatched_metadata_records": 0}
        print(f"{dataset}: {len(paths):,} videos found", flush=True)
        if dataset == "LAV-DF":
            meta_file = root / "LAV-DF/metadata.min.json"
            meta = {}
            if meta_file.exists():
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                    notes[dataset]["metadata_records"] = len(data)
                    notes[dataset]["annotation_type"] = "video labels; fake intervals; duration; original; split"
                    for item in data:
                        key = str(item.get("file", "")).replace("\\", "/").lstrip("/")
                        if key in meta:
                            notes[dataset]["duplicate_metadata_keys"] += 1
                        meta[key] = item
                    del data
                except (OSError, ValueError, TypeError) as exc:
                    notes[dataset]["metadata_error"] = str(exc)[:200]
            else:
                notes[dataset]["metadata_error"] = "metadata.min.json absent"
            seen = set()
            for path in paths:
                key = path.relative_to(root / "LAV-DF").as_posix()
                item = meta.get(key)
                if item:
                    seen.add(key)
                a = item.get("modify_audio") if item else None
                v = item.get("modify_video") if item else None
                category = "unknown" if type(a) is not bool or type(v) is not bool else (
                    "audio-visual" if a and v else "audio-only" if a else "visual-only" if v else "real")
                rec = new_record(dataset, path, category, "metadata flags" if item else "missing metadata",
                                 path.parent.name, item.get("original") if item else None,
                                 item.get("duration") if item else None)
                if item:
                    periods = item.get("fake_periods")
                    if category != "unknown":
                        span = intervals(periods, rec["metadata_duration"])
                        rec["segment_duration"] = span if category != "real" else None
                        if span is None or (category != "real" and span == 0) or (category == "real" and span != 0):
                            rec["annotation_issue"] = "invalid or missing intervals"
                        if item.get("split") and item["split"] != rec["split"]:
                            rec["annotation_issue"] = "split mismatch"
                records.append(rec)
            notes[dataset]["unmatched_metadata_records"] = len(meta) - len(seen)
        elif dataset == "FakeAVCeleb":
            notes[dataset]["annotation_type"] = "directory modality; identity folders; metadata CSV (no fake intervals)"
            mapping = {"RealVideo-RealAudio": "real", "RealVideo-FakeAudio": "audio-only",
                       "FakeVideo-RealAudio": "visual-only", "FakeVideo-FakeAudio": "audio-visual"}
            for path in paths:
                parts = path.relative_to(root).parts
                folder = next((x for x in parts if x in mapping), None)
                subject = next((x for x in parts if x.startswith("id") and x[2:].isdigit()), None)
                records.append(new_record(dataset, path, mapping.get(folder, "unknown"), "directory modality", subject=subject))
            notes[dataset]["identity_count"] = len({r["subject"] for r in records if r["subject"]})
            notes[dataset]["missing_identity_count"] = sum(r["subject"] is None for r in records)
        else:
            notes[dataset]["annotation_type"] = "directory authenticity and visual method; per-method CSV metadata; no fake intervals"
            for path in paths:
                folder = path.parent.name
                category = "real" if folder == "original" else "visual-only" if folder in {
                    "Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures", "DeepFakeDetection"} else "unknown"
                subject = path.stem.split("_")[0] if folder != "DeepFakeDetection" else None
                records.append(new_record(dataset, path, category, "visual method directory", subject=subject))
    return records, notes


def sample(records, limit):
    strata = collections.defaultdict(list)
    for r in records:
        method = r["path"].parent.name if r["dataset"] == "FaceForensics++" else ""
        strata[(r["dataset"], r["category"], r["split"] or "", method)].append(r)
    rng = random.Random(SEED)
    selected = []
    sizes = {}
    for key in sorted(strata):
        group = strata[key]
        take = rng.sample(group, min(limit, len(group)))
        selected.extend(take)
        sizes["|".join(key)] = {"available": len(group), "analyzed": len(take)}
    return selected, sizes


def probe(path):
    if not path.is_file():
        return None, "missing"
    try:
        if path.stat().st_size == 0:
            return None, "empty"
        result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                                capture_output=True, text=True, timeout=20)
        if result.returncode:
            return None, "ffprobe_failed"
        data = json.loads(result.stdout)
        video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
        if not video:
            return None, "no_video_stream"
        dur = number(data.get("format", {}).get("duration")) or number(video.get("duration"))
        fps = rate(video)
        w, h = number(video.get("width")), number(video.get("height"))
        if not dur or not fps or not w or not h:
            return None, "incomplete_media_metadata"
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=20)
        if decoded.returncode:
            return None, "first_frame_decode_failed"
        return {"duration": dur, "fps": fps, "width": int(w), "height": int(h), "pixels": int(w * h),
                "audio": any(s.get("codec_type") == "audio" for s in data.get("streams", []))}, "valid"
    except (OSError, ValueError, ZeroDivisionError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None, "probe_exception"


def values(records, field):
    return np.asarray([v for r in records if (v := r.get(field)) is not None and math.isfinite(float(v))], dtype=float)


def stats(array):
    if not len(array):
        return {k: None for k in ("mean", "median", "std", "q1", "q3", "min", "max")}
    return {"mean": float(np.mean(array)), "median": float(np.median(array)),
            "std": float(np.std(array, ddof=1)) if len(array) > 1 else None,
            "q1": float(np.percentile(array, 25)), "q3": float(np.percentile(array, 75)),
            "min": float(np.min(array)), "max": float(np.max(array))}


def csv_out(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def figures(records, out):
    names = list(ROOTS)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    left = np.zeros(len(names))
    for category, color in zip(CLASSES, COLORS):
        heights = np.asarray([sum(r["category"] == category for r in records if r["dataset"] == name) for name in names])
        ax.barh(names, heights, left=left, color=color, label=category)
        left += heights
    ax.set(xlabel="Number of videos", title="Authenticity and manipulation modality by dataset")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(out / "figure_1_class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    observed = [r["probe"]["duration"] for r in records if r["status"] == "valid"]
    bins = np.linspace(0, max(1, np.percentile(observed, 99.5)), 35) if observed else np.linspace(0, 1, 10)
    for name, color in zip(names, COLORS):
        group = [r for r in records if r["dataset"] == name and r["status"] == "valid"]
        d = np.asarray([r["probe"]["duration"] for r in group])
        if len(d):
            axes[0].hist(d, bins=bins, histtype="step", density=True, linewidth=1.8, label=name, color=color)
    spans = values([r for r in records if r["dataset"] == "LAV-DF" and r["category"] != "real"], "segment_duration")
    if len(spans):
        axes[1].hist(spans, bins=30, color=COLORS[3], edgecolor="white", linewidth=.3)
    else:
        axes[1].text(.5, .5, "No valid interval annotations", ha="center", va="center", transform=axes[1].transAxes)
    axes[0].set(xlabel="Video duration (s)", ylabel="Density", title="Video duration (stratified probe sample)")
    axes[1].set(xlabel="Manipulated duration (s)", ylabel="Number of videos", title="LAV-DF annotated fake intervals")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "figure_2_duration_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), layout="constrained")
    for ax, field, title, unit in zip(axes, ("duration", "height", "fps"),
                                      ("Duration", "Frame height", "Frame rate"), ("Seconds", "Pixels", "Frames/s")):
        groups = [[r["probe"][field] for r in records if r["dataset"] == name and r["status"] == "valid"] for name in names]
        for j, group in enumerate(groups):
            if group:
                ax.boxplot(group, positions=[j], widths=.55, showfliers=False, patch_artist=True,
                           boxprops={"facecolor": COLORS[j], "alpha": .75}, medianprops={"color": "black"})
        ax.set_xticks(range(3), ["LAV-DF", "FakeAV", "FF++"], rotation=20)
        ax.set(title=title, ylabel=unit)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Dataset characteristics in stratified media probe samples")
    fig.savefig(out / "figure_3_dataset_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def comparisons(records):
    output = []
    try:
        from scipy.stats import mannwhitneyu, kruskal
    except ImportError:
        return [{"error": "scipy unavailable; comparisons omitted"}]
    for dataset in ROOTS:
        group = [r for r in records if r["dataset"] == dataset and r["status"] == "valid"]
        for field in ("duration", "fps", "height"):
            a = [r["probe"][field] for r in group if r["category"] == "real"]
            b = [r["probe"][field] for r in group if r["category"] not in ("real", "unknown")]
            if len(a) >= 5 and len(b) >= 5:
                test = mannwhitneyu(a, b, alternative="two-sided")
                output.append({"dataset": dataset, "metric": field, "test": "Mann-Whitney U", "n_real": len(a),
                               "n_fake": len(b), "p": float(test.pvalue), "rank_biserial": float(2 * test.statistic / (len(a) * len(b)) - 1),
                               "median_real": float(np.median(a)), "median_fake": float(np.median(b))})
    groups = [values([r for r in records if r["dataset"] == "LAV-DF" and r["category"] == c], "segment_duration") for c in CLASSES[1:4]]
    if all(len(g) >= 5 for g in groups):
        test = kruskal(*groups)
        output.append({"dataset": "LAV-DF", "metric": "segment_duration", "test": "Kruskal-Wallis", "p": float(test.pvalue),
                       "groups": dict(zip(CLASSES[1:4], map(len, groups)))})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-stratum", type=int, default=120)
    args, _ = parser.parse_known_args()
    if args.per_stratum < 1:
        parser.error("--per-stratum must be positive")
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg and ffprobe are required")
    absent = [name for name, root in ROOTS.items() if not root.is_dir()]
    if absent:
        raise FileNotFoundError(f"Datasets not mounted: {', '.join(absent)}")
    OUT.mkdir(parents=True, exist_ok=True)
    records, notes = discover()
    chosen, strata = sample(records, args.per_stratum)
    print(f"Probing {len(chosen):,}/{len(records):,} videos", flush=True)
    for i, rec in enumerate(chosen, 1):
        rec["probe"], rec["status"] = probe(rec["path"])
        if i % 250 == 0:
            print(f"Probed {i:,}/{len(chosen):,}", flush=True)
    t1, t2, t3 = [], [], []
    for dataset in ROOTS:
        group = [r for r in records if r["dataset"] == dataset]
        tested = [r for r in group if r["status"] != "not_probed"]
        good = [r for r in tested if r["status"] == "valid"]
        counts = collections.Counter(r["category"] for r in group)
        durations = np.asarray([r["probe"]["duration"] for r in good], dtype=float)
        t1.append({"Dataset": dataset, "Total Samples": len(group), "Analyzed": len(tested), "Valid Analyzed": len(good),
                   "Real": counts["real"], "Fake": sum(counts[c] for c in CLASSES[1:4]), "Unknown": counts["unknown"],
                   "Audio-Only": counts["audio-only"], "Visual-Only": counts["visual-only"], "Audio-Visual": counts["audio-visual"],
                   "Mean Duration (probed s)": stats(durations)["mean"], "Median Duration (probed s)": stats(durations)["median"],
                   "Annotation Type": notes[dataset]["annotation_type"]})
        for field, unit, source in (("duration", "s", "probed"), ("fps", "frames/s", "probed"),
                                    ("height", "pixels", "probed"), ("pixels", "pixels/frame", "probed"),
                                    ("segment_duration", "s", "ground-truth intervals")):
            vals = values(group if field == "segment_duration" else [{field: r["probe"][field]} for r in good], field)
            t2.append({"Dataset": dataset, "Metric": field, "Unit": unit, "Source": source, "N": len(vals), **stats(vals)})
        missing_audio = sum(not r["probe"]["audio"] for r in good)
        resolutions = collections.Counter(f"{r['probe']['width']}x{r['probe']['height']}" for r in good)
        invalid = len(tested) - len(good)
        labels = [counts[c] for c in CLASSES[:4] if counts[c]]
        t3.append({"Dataset": dataset, "Total Samples": len(group), "Probed": len(tested), "Not Probed": len(group) - len(tested),
                   "Valid Probed": len(good), "Invalid Probed": invalid,
                   "Invalid Probed %": round(100 * invalid / len(tested), 3) if tested else None,
                   "Missing Audio (valid probed)": missing_audio, "Missing Audio % (valid probed)": round(100 * missing_audio / len(good), 3) if good else None,
                   "Annotation Problems (all)": sum(r["annotation_issue"] is not None for r in group),
                   "Unmatched Metadata (all)": notes[dataset]["unmatched_metadata_records"],
                   "Missing Labels (all)": counts["unknown"], "Missing Annotated Duration (fake)": sum(r["category"] not in ("real", "unknown") and r["segment_duration"] is None for r in group),
                   "Majority Class % (known)": round(100 * max(labels) / sum(labels), 3) if labels else None,
                   "Observed Resolution Groups": json.dumps(dict(resolutions.most_common()), separators=(",", ":")),
                   "Invalid Reasons (probed)": json.dumps(dict(collections.Counter(r["status"] for r in tested if r["status"] != "valid")), separators=(",", ":"))})
    csv_out(OUT / "table_1_dataset_summary.csv", t1, list(t1[0]))
    csv_out(OUT / "table_2_descriptive_statistics.csv", t2, list(t2[0]))
    csv_out(OUT / "table_3_quality_bias_analysis.csv", t3, list(t3[0]))
    figures(records, OUT)
    summary = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "seed": SEED,
               "total_available": len(records), "number_analyzed": len(chosen), "sampling_strategy": "uniform without replacement per dataset, modality, LAV split, and FF++ method",
               "per_stratum_limit": args.per_stratum, "strata": strata, "datasets": notes, "table_1": t1, "table_3": t3,
               "statistical_tests_exploratory_uncorrected": comparisons(records),
               "preprocessing_plan": {"LAV-DF": "Respect existing train/dev/test; carry interval annotations with exact original timestamps; group by original source when available.",
                                      "FakeAVCeleb": "For any future split, group all videos by identity id; retain modality and demographics only for auditing.",
                                      "FaceForensics++": "For any future split, group by original source and source-target pairs; treat audio availability as a dataset bias.",
                                      "shared": "Decode audio and video with synchronized timestamps; resample only after recording original FPS, dimensions, sample rate and interval boundaries."},
               "interpretation": ["Class counts use all listed videos; media properties and corruption rates use only the stratified probe sample.",
                                  "Only the first frame is decoded; full-video corruption beyond it is not assessed.",
                                  "Missing fake intervals are unknown, never inferred from whole-video labels.",
                                  "FakeAVCeleb identity folders permit future subject-disjoint splits; LAV original references may help grouping, but no new splits are created.",
                                  "Cross-dataset resolution, frame rate, duration, and audio presence can act as shortcut cues.",
                                  "Exploratory p-values are uncorrected for multiple comparisons; sampled videos may share identities or source videos."]}
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    for row in t3:
        print(f"{row['Dataset']}: {row['Valid Probed']:,}/{row['Probed']:,} valid")
    print(f"Output: {OUT}")
    for name in ("figure_1_class_distribution.png", "figure_2_duration_distribution.png", "figure_3_dataset_comparison.png",
                 "table_1_dataset_summary.csv", "table_2_descriptive_statistics.csv", "table_3_quality_bias_analysis.csv"):
        print(name)


if __name__ == "__main__":
    main()

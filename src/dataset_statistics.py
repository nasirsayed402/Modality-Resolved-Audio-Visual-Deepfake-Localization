# Author: nasir
# Date: 2026-07-16 07:55:04
import os
import json
import math
import subprocess
from pathlib import Path
from collections import Counter
from fractions import Fraction
from functools import partial
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


LAV_ROOT = Path(
    "/kaggle/input/datasets/elin75/"
    "localized-audio-visual-deepfake-dataset-lav-df/LAV-DF"
)

FAKEAV_BASE = Path(
    "/kaggle/input/datasets/shreyaty08/fakeavceleb"
)

FFPP_ROOT = Path(
    "/kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23"
)

OUT = Path("/kaggle/working/dataset_statistics")
OUT.mkdir(parents=True, exist_ok=True)

WORKERS = min(8, max(1, (os.cpu_count() or 4) * 2))

USE_CACHE = True

STRICT_DECODE_CHECK = False


def first_existing(candidates):
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "None of these paths exists:\n" +
        "\n".join(str(x) for x in candidates)
    )


FAKEAV_ROOT = first_existing([
    FAKEAV_BASE / "FakeAVCeleb_v1.2" / "FakeAVCeleb_v1.2",
    FAKEAV_BASE / "FakeAVCeleb_v1.2",
    FAKEAV_BASE,
])

print("LAV-DF root:", LAV_ROOT)
print("FakeAVCeleb root:", FAKEAV_ROOT)
print("FF++ root:", FFPP_ROOT)


def descriptive_stats(values):
    s = pd.Series(values, dtype="float64")
    s = s.replace([np.inf, -np.inf], np.nan).dropna()

    if len(s) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "median": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "min": np.nan,
            "max": np.nan,
        }

    return {
        "n": int(len(s)),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        "median": float(s.median()),
        "q1": float(s.quantile(0.25)),
        "q3": float(s.quantile(0.75)),
        "min": float(s.min()),
        "max": float(s.max()),
    }


def fps_to_float(value):
    if value in (None, "", "0/0", "N/A"):
        return np.nan

    try:
        return float(Fraction(str(value)))
    except Exception:
        return np.nan


def probe_video(path, require_audio=True, strict_decode=False):

    path = Path(path)

    result = {
        "path": str(path),
        "probe_ok": False,
        "corrupted_video": False,
        "has_video": False,
        "has_audio": False,
        "missing_audio": False,
        "duration": np.nan,
        "fps": np.nan,
        "width": np.nan,
        "height": np.nan,
        "sample_rate": np.nan,
        "valid_media": False,
        "error": "",
    }

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries",
        (
            "stream=codec_type,width,height,r_frame_rate,"
            "sample_rate,channels:"
            "format=duration"
        ),
        "-of", "json",
        str(path),
    ]

    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    except Exception as e:
        result["corrupted_video"] = True
        result["error"] = str(e)
        return result

    if p.returncode != 0:
        result["corrupted_video"] = True
        result["error"] = p.stderr.strip()[:500]
        return result

    try:
        info = json.loads(p.stdout)
    except Exception as e:
        result["corrupted_video"] = True
        result["error"] = f"Invalid ffprobe JSON: {e}"
        return result

    result["probe_ok"] = True

    streams = info.get("streams", [])
    video_streams = [
        s for s in streams
        if s.get("codec_type") == "video"
    ]
    audio_streams = [
        s for s in streams
        if s.get("codec_type") == "audio"
    ]

    result["has_video"] = len(video_streams) > 0
    result["has_audio"] = len(audio_streams) > 0
    result["missing_audio"] = require_audio and not result["has_audio"]

    try:
        result["duration"] = float(
            info.get("format", {}).get("duration", np.nan)
        )
    except Exception:
        result["duration"] = np.nan

    if video_streams:
        vs = video_streams[0]

        try:
            result["width"] = float(vs.get("width", np.nan))
        except Exception:
            pass

        try:
            result["height"] = float(vs.get("height", np.nan))
        except Exception:
            pass

        result["fps"] = fps_to_float(vs.get("r_frame_rate"))

    if audio_streams:
        aus = audio_streams[0]

        try:
            result["sample_rate"] = float(
                aus.get("sample_rate", np.nan)
            )
        except Exception:
            pass

    duration_bad = (
        not np.isfinite(result["duration"])
        or result["duration"] <= 0
    )

    result["corrupted_video"] = (
        not result["has_video"] or duration_bad
    )

    if strict_decode and not result["corrupted_video"]:
        decode_cmd = [
            "ffmpeg",
            "-v", "error",
            "-xerror",
            "-i", str(path),
            "-map", "0:v:0",
            "-f", "null",
            "-"
        ]

        try:
            d = subprocess.run(
                decode_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=180,
            )

            if d.returncode != 0:
                result["corrupted_video"] = True
                result["error"] = (
                    "Decode error: " + d.stderr.strip()[:500]
                )

        except Exception as e:
            result["corrupted_video"] = True
            result["error"] = f"Decode exception: {e}"

    result["valid_media"] = (
        not result["corrupted_video"]
        and result["has_video"]
        and (result["has_audio"] if require_audio else True)
    )

    return result


def scan_dataset(name, root, video_paths, require_audio):

    cache = OUT / f"{name}_media_scan.csv"

    if USE_CACHE and cache.exists():
        print(f"\nLoading cached {name} scan:")
        print(cache)
        return pd.read_csv(cache)

    video_paths = sorted(video_paths)

    print(f"\nScanning {name}")
    print("Videos:", len(video_paths))
    print("Workers:", WORKERS)

    fn = partial(
        probe_video,
        require_audio=require_audio,
        strict_decode=STRICT_DECODE_CHECK,
    )

    results = []

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, result in enumerate(pool.map(fn, video_paths), 1):

            p = Path(result["path"])

            try:
                result["relative_path"] = (
                    p.relative_to(root).as_posix()
                )
            except Exception:
                result["relative_path"] = p.name

            results.append(result)

            if i % 5000 == 0 or i == len(video_paths):
                print(f"{name}: {i:,}/{len(video_paths):,}")

    df = pd.DataFrame(results)
    df.to_csv(cache, index=False)

    return df


metadata_path = LAV_ROOT / "metadata.min.json"

if not metadata_path.exists():
    metadata_path = LAV_ROOT / "metadata.json"

print("\nLoading:", metadata_path)

with open(metadata_path, "r", encoding="utf-8") as f:
    lav_records = json.load(f)

print("Metadata records:", len(lav_records))


def lav_category(record):
    mv = record.get("modify_video")
    ma = record.get("modify_audio")

    if mv is False and ma is False:
        return "Real"
    elif mv is False and ma is True:
        return "Audio-only"
    elif mv is True and ma is False:
        return "Visual-only"
    elif mv is True and ma is True:
        return "Audio--Visual"

    return "Invalid annotation"


lav_meta = pd.DataFrame(lav_records)
lav_meta["category"] = [
    lav_category(r) for r in lav_records
]

category_order = [
    "Real",
    "Audio-only",
    "Visual-only",
    "Audio--Visual",
]

category_counts = (
    lav_meta["category"]
    .value_counts()
    .reindex(category_order, fill_value=0)
)

category_pct = category_counts / len(lav_meta) * 100

category_table = pd.DataFrame({
    "Videos": category_counts,
    "Percentage": category_pct,
})

print("\n=== LAV-DF CATEGORY DISTRIBUTION ===")
print(category_table)


REQUIRED_LAV_FIELDS = {
    "file",
    "n_fakes",
    "fake_periods",
    "duration",
    "modify_video",
    "modify_audio",
    "split",
}


def validate_lav_annotation(r):
    problems = []

    missing = [
        x for x in REQUIRED_LAV_FIELDS
        if x not in r or r[x] is None
    ]

    if missing:
        problems.append(
            "missing_fields:" + ",".join(sorted(missing))
        )

    rel = r.get("file")

    if not isinstance(rel, str) or not rel.strip():
        problems.append("invalid_file_path")

    try:
        duration = float(r.get("duration"))
        if not np.isfinite(duration) or duration <= 0:
            problems.append("invalid_duration")
    except Exception:
        duration = None
        problems.append("invalid_duration")

    mv = r.get("modify_video")
    ma = r.get("modify_audio")

    if not isinstance(mv, bool):
        problems.append("invalid_modify_video")

    if not isinstance(ma, bool):
        problems.append("invalid_modify_audio")

    if r.get("split") not in {"train", "dev", "test"}:
        problems.append("invalid_split")

    nf = r.get("n_fakes")
    if not isinstance(nf, int) or nf < 0:
        problems.append("invalid_n_fakes")

    periods = r.get("fake_periods")

    if not isinstance(periods, list):
        problems.append("fake_periods_not_list")
        periods = []

    for i, period in enumerate(periods):

        if not isinstance(period, (list, tuple)) or len(period) != 2:
            problems.append(f"bad_fake_period_{i}")
            continue

        try:
            start = float(period[0])
            end = float(period[1])
        except Exception:
            problems.append(f"nonnumeric_fake_period_{i}")
            continue

        if not np.isfinite(start) or not np.isfinite(end):
            problems.append(f"nonfinite_fake_period_{i}")

        if start < 0:
            problems.append(f"negative_fake_period_{i}")

        if end <= start:
            problems.append(f"nonpositive_fake_period_{i}")

        if duration is not None and end > duration + 1e-3:
            problems.append(f"fake_period_outside_video_{i}")

    if isinstance(mv, bool) and isinstance(ma, bool):

        is_real = not mv and not ma

        if is_real and len(periods) != 0:
            problems.append("real_video_has_fake_period")

        if not is_real and len(periods) == 0:
            problems.append("manipulated_video_has_no_fake_period")

    return problems


annotation_rows = []

for r in lav_records:
    problems = validate_lav_annotation(r)

    annotation_rows.append({
        "file": r.get("file"),
        "annotation_valid": len(problems) == 0,
        "annotation_problems": ";".join(problems)
    })

annotation_df = pd.DataFrame(annotation_rows)


file_counter = Counter(
    r.get("file")
    for r in lav_records
    if isinstance(r.get("file"), str)
)

duplicate_annotation_files = {
    f for f, n in file_counter.items()
    if n > 1
}

print("\nDuplicate annotation paths:", len(duplicate_annotation_files))


lav_video_paths = sorted(LAV_ROOT.rglob("*.mp4"))

physical_lav_files = {
    p.relative_to(LAV_ROOT).as_posix()
    for p in lav_video_paths
}

annotated_lav_files = {
    r["file"]
    for r in lav_records
    if isinstance(r.get("file"), str)
}

metadata_missing_file = (
    annotated_lav_files - physical_lav_files
)

video_missing_annotation = (
    physical_lav_files - annotated_lav_files
)

bad_annotation_files = set(
    annotation_df.loc[
        ~annotation_df["annotation_valid"],
        "file"
    ].dropna()
)

bad_annotation_files |= duplicate_annotation_files

annotation_invalid_physical = (
    (bad_annotation_files & physical_lav_files)
    | video_missing_annotation
)

all_annotation_inconsistencies = (
    bad_annotation_files
    | video_missing_annotation
    | metadata_missing_file
)

print("\n=== LAV ANNOTATION INTEGRITY ===")
print("Bad annotation records/files:", len(bad_annotation_files))
print("Metadata references missing media:", len(metadata_missing_file))
print("Physical videos missing annotation:", len(video_missing_annotation))
print("Unique annotation inconsistencies:", len(all_annotation_inconsistencies))


lav_scan = scan_dataset(
    name="lavdf",
    root=LAV_ROOT,
    video_paths=lav_video_paths,
    require_audio=True,
)

lav_corrupt = set(
    lav_scan.loc[
        lav_scan["corrupted_video"] == True,
        "relative_path"
    ]
)

lav_missing_audio = set(
    lav_scan.loc[
        lav_scan["missing_audio"] == True,
        "relative_path"
    ]
)

lav_invalid = (
    lav_corrupt
    | lav_missing_audio
    | annotation_invalid_physical
)

lav_valid = physical_lav_files - lav_invalid

print("\n=== LAV-DF VALIDITY ===")
print("Total physical videos :", len(physical_lav_files))
print("Valid                 :", len(lav_valid))
print("Invalid               :", len(lav_invalid))
print("Missing audio         :", len(lav_missing_audio))
print("Corrupted video       :", len(lav_corrupt))
print("Annotation issues     :", len(all_annotation_inconsistencies))


valid_lav_meta = lav_meta[
    lav_meta["file"].isin(lav_valid)
].copy()

valid_lav_meta = valid_lav_meta[
    ~valid_lav_meta["file"].isin(bad_annotation_files)
]

valid_lav_meta = valid_lav_meta.drop_duplicates(
    subset=["file"],
    keep=False
)

video_durations = pd.to_numeric(
    valid_lav_meta["duration"],
    errors="coerce"
).dropna()


fake_segment_durations = []

for r in lav_records:

    rel = r.get("file")

    if rel not in lav_valid:
        continue

    if rel in bad_annotation_files:
        continue

    for period in r.get("fake_periods", []):

        if (
            isinstance(period, (list, tuple))
            and len(period) == 2
        ):
            try:
                start = float(period[0])
                end = float(period[1])
                d = end - start

                if np.isfinite(d) and d > 0:
                    fake_segment_durations.append(d)

            except Exception:
                pass


video_stats = descriptive_stats(video_durations)
fake_stats = descriptive_stats(fake_segment_durations)


lav_good_scan = lav_scan[
    lav_scan["relative_path"].isin(lav_valid)
].copy()

fps_stats = descriptive_stats(lav_good_scan["fps"])
width_stats = descriptive_stats(lav_good_scan["width"])
height_stats = descriptive_stats(lav_good_scan["height"])
audio_rate_stats = descriptive_stats(
    lav_good_scan["sample_rate"]
)


print("\n=== VIDEO DURATION ===")
print(video_stats)

print("\n=== MANIPULATED-SEGMENT DURATION ===")
print(fake_stats)

print("\n=== FRAME RATE ===")
print(fps_stats)

print("\n=== WIDTH ===")
print(width_stats)

print("\n=== HEIGHT ===")
print(height_stats)

print("\n=== AUDIO SAMPLE RATE ===")
print(audio_rate_stats)


pct_video_under_10 = (
    100.0 * (video_durations < 10).mean()
    if len(video_durations) else np.nan
)

fake_arr = np.asarray(fake_segment_durations)

pct_fake_under_1 = (
    100.0 * np.mean(fake_arr < 1.0)
    if len(fake_arr) else np.nan
)

print("\n=== MANUSCRIPT CHECK VALUES ===")
print("Mean video duration:", video_stats["mean"])
print("Median video duration:", video_stats["median"])
print("Maximum video duration:", video_stats["max"])
print("Videos < 10 s (%):", pct_video_under_10)

print("Number fake segments:", len(fake_segment_durations))
print("Mean fake duration:", fake_stats["mean"])
print("Max fake duration:", fake_stats["max"])
print("Fake segments < 1 s (%):", pct_fake_under_1)


fakeav_videos = sorted(FAKEAV_ROOT.rglob("*.mp4"))

fakeav_scan = scan_dataset(
    name="fakeavceleb",
    root=FAKEAV_ROOT,
    video_paths=fakeav_videos,
    require_audio=True,
)

fakeav_valid_df = fakeav_scan[
    fakeav_scan["valid_media"] == True
]

fakeav_total = len(fakeav_scan)
fakeav_valid = len(fakeav_valid_df)
fakeav_invalid = fakeav_total - fakeav_valid
fakeav_mean_duration = (
    fakeav_valid_df["duration"].mean()
    if fakeav_valid else np.nan
)


FFPP_INCLUDED_DIRS = [
    "original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]

ffpp_videos = []

for directory in FFPP_INCLUDED_DIRS:
    d = FFPP_ROOT / directory
    ffpp_videos.extend(sorted(d.glob("*.mp4")))

ffpp_scan = scan_dataset(
    name="ffpp_core5000",
    root=FFPP_ROOT,
    video_paths=ffpp_videos,

    require_audio=False,
)

ffpp_valid_df = ffpp_scan[
    ffpp_scan["valid_media"] == True
]

ffpp_total = len(ffpp_scan)
ffpp_valid = len(ffpp_valid_df)
ffpp_invalid = ffpp_total - ffpp_valid
ffpp_mean_duration = (
    ffpp_valid_df["duration"].mean()
    if ffpp_valid else np.nan
)


dataset_summary = pd.DataFrame([
    {
        "Dataset": "LAV-DF",
        "Total": len(physical_lav_files),
        "Valid": len(lav_valid),
        "Invalid": len(lav_invalid),
        "Mean Duration (s)": video_stats["mean"],
    },
    {
        "Dataset": "FakeAVCeleb",
        "Total": fakeav_total,
        "Valid": fakeav_valid,
        "Invalid": fakeav_invalid,
        "Mean Duration (s)": fakeav_mean_duration,
    },
    {
        "Dataset": "FaceForensics++",
        "Total": ffpp_total,
        "Valid": ffpp_valid,
        "Invalid": ffpp_invalid,
        "Mean Duration (s)": ffpp_mean_duration,
    },
])

print("\nDataset summary")
print(dataset_summary.to_string(index=False))


def stats_row(variable, s):
    return {
        "Variable": variable,
        "Mean": s["mean"],
        "Std": s["std"],
        "Median": s["median"],
        "Q1": s["q1"],
        "Q3": s["q3"],
        "Min": s["min"],
        "Max": s["max"],
    }


descriptive_table = pd.DataFrame([
    stats_row(
        "Video duration (s)",
        video_stats
    ),
    stats_row(
        "Manipulated duration (s)",
        fake_stats
    ),
    stats_row(
        "Frame rate (fps)",
        fps_stats
    ),
    stats_row(
        "Width (pixels)",
        width_stats
    ),
    stats_row(
        "Height (pixels)",
        height_stats
    ),
    stats_row(
        "Audio sampling rate (Hz)",
        audio_rate_stats
    ),
])

print("\nLAV-DF descriptive statistics")
print(descriptive_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


dataset_summary.to_csv(
    OUT / "dataset_summary.csv",
    index=False
)

descriptive_table.to_csv(
    OUT / "lavdf_descriptive_statistics.csv",
    index=False
)

category_table.to_csv(
    OUT / "lavdf_category_distribution.csv"
)

annotation_df.to_csv(
    OUT / "lavdf_annotation_validation.csv",
    index=False
)

pd.DataFrame({
    "duration_seconds": fake_segment_durations
}).to_csv(
    OUT / "lavdf_fake_segment_durations.csv",
    index=False
)


plt.figure(figsize=(7.2, 4.8))

plt.bar(
    category_table.index,
    category_table["Videos"]
)

plt.ylabel("Number of videos")
plt.xlabel("Category")
plt.title("LAV-DF manipulation-category distribution")

for i, (count, pct) in enumerate(
    zip(
        category_table["Videos"],
        category_table["Percentage"]
    )
):
    plt.text(
        i,
        count,
        f"{int(count):,}\n({pct:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(
    OUT / "dataset_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


plt.figure(figsize=(7.2, 4.8))

plt.hist(
    video_durations,
    bins=50,
    density=True,
    alpha=0.8
)

plt.xlabel("Video duration (s)")
plt.ylabel("Density")
plt.title("Distribution of complete-video durations")
plt.tight_layout()

plt.savefig(
    OUT / "video_duration_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


plt.figure(figsize=(7.2, 4.8))

plt.hist(
    fake_segment_durations,
    bins=50,
    density=True,
    alpha=0.8
)

plt.xlabel("Manipulated-segment duration (s)")
plt.ylabel("Density")
plt.title("Distribution of manipulated-segment durations")
plt.tight_layout()

plt.savefig(
    OUT / "manipulated_duration_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


results = {
    "lavdf": {
        "total": len(physical_lav_files),
        "valid": len(lav_valid),
        "invalid": len(lav_invalid),

        "missing_audio": len(lav_missing_audio),
        "corrupted_video": len(lav_corrupt),

        "annotation_inconsistencies":
            len(all_annotation_inconsistencies),

        "metadata_missing_media":
            len(metadata_missing_file),

        "media_missing_annotation":
            len(video_missing_annotation),

        "duplicate_annotations":
            len(duplicate_annotation_files),

        "categories": {
            cat: {
                "count": int(category_counts[cat]),
                "percentage": float(category_pct[cat]),
            }
            for cat in category_order
        },

        "video_duration": video_stats,
        "manipulated_duration": fake_stats,
        "frame_rate": fps_stats,
        "width": width_stats,
        "height": height_stats,
        "audio_sampling_rate": audio_rate_stats,

        "number_fake_segments":
            len(fake_segment_durations),

        "videos_shorter_than_10_seconds_pct":
            float(pct_video_under_10),

        "fake_segments_shorter_than_1_second_pct":
            float(pct_fake_under_1),
    },

    "fakeavceleb": {
        "total": int(fakeav_total),
        "valid": int(fakeav_valid),
        "invalid": int(fakeav_invalid),
        "mean_duration_s": float(fakeav_mean_duration),
    },

    "faceforensics_pp": {
        "included_directories": FFPP_INCLUDED_DIRS,
        "total": int(ffpp_total),
        "valid": int(ffpp_valid),
        "invalid": int(ffpp_invalid),
        "mean_duration_s": float(ffpp_mean_duration),
    },
}

with open(
    OUT / "dataset_statistics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=2)


def f2(x):
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:.2f}"


print("\nLaTeX dataset")

print(f"LAV-DF & {len(physical_lav_files):,} & {len(lav_valid):,} & {len(lav_invalid):,} & {f2(video_stats['mean'])} \\\\")

print(f"FakeAVCeleb & {fakeav_total:,} & {fakeav_valid:,} & {fakeav_invalid:,} & {f2(fakeav_mean_duration)} \\\\")

print(f"FaceForensics++ & {ffpp_total:,} & {ffpp_valid:,} & {ffpp_invalid:,} & {f2(ffpp_mean_duration)} \\\\")


print("\nRun-derived values")

print("Locally valid LAV-DF samples =", f"{len(lav_valid):,}")

print("Excluded LAV-DF samples =", f"{len(lav_invalid):,}")

print("Median video duration =", f"{video_stats['median']:.4f} s")

print("Missing audio samples =", f"{len(lav_missing_audio):,}")

print("Corrupted video samples =", f"{len(lav_corrupt):,}")

print("Annotation inconsistencies =", f"{len(all_annotation_inconsistencies):,}")

print("Fake segments =", f"{len(fake_segment_durations):,}")

print("Mean fake-segment duration =", f"{fake_stats['mean']:.4f} s")

print("Fake segments < 1 s =", f"{pct_fake_under_1:.4f}%")

print("Videos < 10 s =", f"{pct_video_under_10:.4f}%")

print("\nFiles saved to:", OUT)

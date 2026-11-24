# Author: nasir
# Date: 2026-07-21 19:42:10
#!/usr/bin/env python3

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


DATASETS = {
    "ff-c23": Path("/kaggle/input/datasets/xdxd003/ff-c23"),
    "fakeavceleb": Path("/kaggle/input/datasets/shreyaty08/fakeavceleb"),
    "lav-df": Path("/kaggle/input/datasets/elin75/localized-audio-visual-deepfake-dataset-lav-df"),
}
MEDIA_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".mpg", ".mpeg", ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TABLE_EXTS = {".csv", ".tsv", ".json", ".jsonl", ".parquet"}
ARCHIVE_EXTS = {".zip", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz"}
INVENTORY_FIELDS = ["dataset", "relative_path", "kind", "suffix", "size_bytes", "container", "note"]
PACKAGE_NAMES = ("python", "numpy", "pandas", "torch", "torchvision", "torchaudio", "opencv-python", "Pillow", "scikit-learn", "tensorflow", "librosa", "soundfile", "av", "pyarrow", "transformers", "kaggle")
MAX_TREE_DEPTH = 7
MAX_TREE_NODES = 12000
MAX_SAMPLE_PER_EXT = 3
MAX_PROBE_BYTES = 32 * 1024 * 1024


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def suffix_of(name):
    lower = name.lower()
    for compound in (".tar.gz", ".tar.bz2", ".tar.xz"):
        if lower.endswith(compound):
            return compound
    return Path(lower).suffix or "[none]"


def safe_error(exc):
    return f"{type(exc).__name__}: {exc}"


def run(args, timeout=15):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout[:12000].strip(), "stderr": result.stderr[:1000].strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": safe_error(exc)}


def sample_metadata(path):
    ext = suffix_of(path.name)
    try:
        if ext in MEDIA_EXTS and shutil.which("ffprobe"):
            return {"ffprobe": run(["ffprobe", "-v", "error", "-show_entries",
                "format=duration,size,format_name:stream=codec_name,codec_type,width,height,r_frame_rate,sample_rate,channels",
                "-of", "json", str(path)], timeout=20)}
        if ext in IMAGE_EXTS:
            from PIL import Image
            with Image.open(path) as im:
                return {"width": im.width, "height": im.height, "format": im.format, "mode": im.mode}
        if ext in {".csv", ".tsv", ".jsonl", ".json"}:
            if path.stat().st_size > MAX_PROBE_BYTES:
                return {"note": "large file: first 64 KiB only" , **preview_text(path, ext)}
            return preview_text(path, ext)
        if ext == ".parquet":
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            return {"rows": pf.metadata.num_rows, "row_groups": pf.metadata.num_row_groups,
                    "columns": pf.schema_arrow.names, "schema": str(pf.schema_arrow)[:6000]}
    except Exception as exc:
        return {"error": safe_error(exc)}
    return {"note": "no format probe"}


def preview_text(path, ext):
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        sample = handle.read(65536)
    if ext in {".csv", ".tsv"}:
        try:
            dialect = csv.Sniffer().sniff(sample[:8192], delimiters=",\t;|")
            delim = dialect.delimiter
        except csv.Error:
            delim = "\t" if ext == ".tsv" else ","
        rows = list(csv.reader(sample.splitlines()[:6], delimiter=delim))
        return {"delimiter": delim, "columns": rows[0][:150] if rows else [],
                "first_rows": [row[:30] for row in rows[1:4]], "sample_only": True}
    if ext == ".jsonl":
        rows = []
        for line in sample.splitlines()[:3]:
            try:
                value = json.loads(line)
                rows.append({"keys": list(value)[:100]} if isinstance(value, dict) else {"type": type(value).__name__})
            except json.JSONDecodeError:
                rows.append({"error": "invalid JSON line in sample"})
        return {"first_records": rows, "sample_only": True}
    try:
        value = json.loads(sample)
        if isinstance(value, dict):
            return {"root_type": "object", "keys": list(value)[:150], "sample_only": True}
        return {"root_type": type(value).__name__, "length": len(value) if hasattr(value, "__len__") else None, "sample_only": True}
    except json.JSONDecodeError:
        return {"first_characters": sample[:400], "sample_only": True}


def inventory_archive(path, dataset, relative, writer, stats):
    ext = suffix_of(path.name)
    try:
        if ext == ".zip":
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    write_member(dataset, relative, member.filename, member.file_size, writer, stats)
        elif ext in ARCHIVE_EXTS:
            with tarfile.open(path, "r:*") as archive:
                for member in archive:
                    if member.isfile():
                        write_member(dataset, relative, member.name, member.size, writer, stats)
    except Exception as exc:
        stats["archive_errors"].append({"path": relative, "error": safe_error(exc)})


def write_member(dataset, container, name, size, writer, stats):
    writer.writerow([dataset, f"{container}::{name}", "archive_member", suffix_of(name), size, container, "uncompressed size; member not extracted"])
    stats["archive_member_count"] += 1
    stats["archive_uncompressed_bytes"] += size
    stats["archive_member_extensions"][suffix_of(name)] += 1


def new_stats(root):
    return {"path": str(root), "exists": root.is_dir(), "file_count": 0, "directory_count": 0,
            "total_bytes": 0, "extensions": collections.Counter(), "extension_bytes": collections.Counter(),
            "top_level": {}, "tree": {}, "sample_files": collections.defaultdict(list), "sample_metadata": {},
            "archive_member_count": 0, "archive_uncompressed_bytes": 0,
            "archive_member_extensions": collections.Counter(), "archive_errors": [], "scan_errors": [],
            "tree_truncated": False, "content_sample_limits": {"per_extension": MAX_SAMPLE_PER_EXT,
               "video_and_audio": "ffprobe metadata only", "images": "dimensions only",
               "tables": "first 64 KiB or Parquet schema"}}


def analyze_dataset(dataset, root, writer, inspect_archives=True):
    stats = new_stats(root)
    if not root.is_dir():
        stats["scan_errors"].append("Dataset path is missing or is not a directory. Attach the dataset in Kaggle and check its mounted path.")
        return stats
    pending = [(root, 0)]
    tree_nodes = 0
    while pending:
        directory, depth = pending.pop()
        relative_dir = directory.relative_to(root).as_posix()
        try:
            with os.scandir(directory) as scan:
                entries = sorted(scan, key=lambda e: e.name)
        except OSError as exc:
            stats["scan_errors"].append({"path": relative_dir, "error": safe_error(exc)})
            continue
        immediate = {"files": 0, "directories": 0, "direct_bytes": 0}
        for entry in entries:
            rel = entry.name if relative_dir == "." else f"{relative_dir}/{entry.name}"
            try:
                if entry.is_dir(follow_symlinks=False):
                    stats["directory_count"] += 1
                    immediate["directories"] += 1
                    pending.append((Path(entry.path), depth + 1))
                    if depth == 0:
                        stats["top_level"][entry.name] = "directory"
                elif entry.is_file(follow_symlinks=False):
                    size = entry.stat(follow_symlinks=False).st_size
                    ext = suffix_of(entry.name)
                    writer.writerow([dataset, rel, "file", ext, size, "", ""])
                    stats["file_count"] += 1
                    stats["total_bytes"] += size
                    stats["extensions"][ext] += 1
                    stats["extension_bytes"][ext] += size
                    immediate["files"] += 1
                    immediate["direct_bytes"] += size
                    if depth == 0:
                        stats["top_level"][entry.name] = "file"
                    if len(stats["sample_files"][ext]) < MAX_SAMPLE_PER_EXT:
                        stats["sample_files"][ext].append(rel)
                    if inspect_archives and ext in ARCHIVE_EXTS:
                        inventory_archive(Path(entry.path), dataset, rel, writer, stats)
                else:
                    writer.writerow([dataset, rel, "symlink_or_special", "", "", "", "not followed"])
            except OSError as exc:
                stats["scan_errors"].append({"path": rel, "error": safe_error(exc)})
        if depth <= MAX_TREE_DEPTH and tree_nodes < MAX_TREE_NODES:
            stats["tree"][relative_dir] = immediate
            tree_nodes += 1
        else:
            stats["tree_truncated"] = True
    for ext, rels in stats["sample_files"].items():
        if ext in MEDIA_EXTS | IMAGE_EXTS | TABLE_EXTS:
            for rel in rels:
                stats["sample_metadata"][rel] = sample_metadata(root / rel)
    stats["extensions"] = dict(stats["extensions"].most_common())
    stats["extension_bytes"] = dict(stats["extension_bytes"].most_common())
    stats["archive_member_extensions"] = dict(stats["archive_member_extensions"].most_common())
    stats["sample_files"] = dict(stats["sample_files"])
    return stats


def disk(path):
    try:
        total, used, free = shutil.disk_usage(path)
        return {"total_bytes": total, "used_bytes": used, "free_bytes": free}
    except OSError as exc:
        return {"error": safe_error(exc)}


def environment_report(out):
    report = {"generated_utc": now(), "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "architecture": platform.machine(),
        "cpu_count": os.cpu_count(), "working_directory": str(Path.cwd()),
        "output_directory": str(out), "disk": {str(p): disk(p) for p in (Path("/kaggle/working"), Path("/kaggle/input")) if p.exists()},
        "packages": {}, "binaries": {}, "gpu": {},
        "security_note": "Environment variable values, tokens, network settings, and credentials are omitted."}
    for name in PACKAGE_NAMES:
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    for name, cmd in {"ffmpeg": ["ffmpeg", "-version"], "ffprobe": ["ffprobe", "-version"],
                      "nvidia_smi": ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]}.items():
        if shutil.which(cmd[0]):
            result = run(cmd, timeout=10)
            report["binaries"][name] = result["stdout"].splitlines()[:3] if "stdout" in result else result
    try:
        import torch
        report["gpu"]["torch_cuda_available"] = torch.cuda.is_available()
        report["gpu"]["torch_cuda_version"] = torch.version.cuda
        report["gpu"]["torch_gpu_count"] = torch.cuda.device_count()
        report["gpu"]["torch_gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        report["gpu"]["torch_probe_error"] = safe_error(exc)
    try:
        import psutil
        memory = psutil.virtual_memory()
        report["ram"] = {"total_bytes": memory.total, "available_bytes": memory.available}
    except ImportError:
        report["ram"] = {"note": "psutil unavailable"}
    return report


def script_arguments(argv):
    cleaned = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-f", "--f") and i + 1 < len(argv):
            connection_file = argv[i + 1]
            if "/runtime/kernel-" in connection_file.replace("\\", "/") and connection_file.endswith(".json"):
                i += 2
                continue
        if arg.startswith("--f="):
            connection_file = arg[4:]
            if "/runtime/kernel-" in connection_file.replace("\\", "/") and connection_file.endswith(".json"):
                i += 1
                continue
        cleaned.append(arg)
        i += 1
    return cleaned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/dataset_audit"))
    parser.add_argument("--no-archive-members", action="store_true", help="Skip listing entries inside zip/tar files")
    parser.add_argument("--root", action="append", default=[], metavar="NAME=PATH",
                        help="Override or add dataset path; repeat as needed")
    args = parser.parse_args(script_arguments(sys.argv[1:]))
    roots = dict(DATASETS)
    for spec in args.root:
        if "=" not in spec:
            parser.error("--root must use NAME=PATH")
        name, path = spec.split("=", 1)
        if not name or not path:
            parser.error("--root must use NAME=PATH with nonempty values")
        roots[name] = Path(path)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"generated_utc": now(), "dataset_roots": {key: str(value) for key, value in roots.items()},
              "datasets": {}, "inventory_note": "file_inventory.csv lists all reachable files; archive member rows are virtual entries and sizes are uncompressed. Symlinks are not followed.",
              "limitations": ["Only a few files per extension are probed; report does not infer ground-truth labels or train/test split semantics.",
                              "Directory tree summary stops after depth 7 or 12,000 nodes, but inventory scanning continues."]}
    inventory = out / "file_inventory.csv"
    with inventory.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(INVENTORY_FIELDS)
        for name, root in roots.items():
            print(f"Scanning {name}: {root}", flush=True)
            report["datasets"][name] = analyze_dataset(name, root, writer, not args.no_archive_members)
            print(f"  {report['datasets'][name]['file_count']:,} files", flush=True)
    paths = [(out / "dataset_report.json", report), (out / "environment_report.json", environment_report(out))]
    for path, value in paths:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, default=str)
    print("\nThree files ready:")
    for path in (paths[0][0], paths[1][0], inventory):
        print(path)
    try:
        from IPython.display import FileLink, display
        for path in (paths[0][0], paths[1][0], inventory):
            display(FileLink(str(path)))
    except ImportError:
        pass


if __name__ == "__main__":
    main()

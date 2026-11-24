# Author: nasir
# Date: 2026-08-16 11:53:08
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import nbload


def vid(p4, path):
    try:
        return Path(path).relative_to(p4.ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def write(name, header, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lavdf", required=True, help="LAV-DF root containing metadata.min.json")
    ap.add_argument("--results", help="notebook results folder (reads Phase 5 sampling sizes)")
    ap.add_argument("--train-per-class", type=int, default=500)
    ap.add_argument("--dev-per-class", type=int, default=100)
    ap.add_argument("--test-per-class", type=int, default=100)
    a = ap.parse_args()
    p4, _ = nbload.phase4(a.results, a.lavdf)
    if a.results and (Path(a.results) / "phase_5_optimization/optimization_config.json").is_file():
        args = json.loads((Path(a.results) / "phase_5_optimization/optimization_config.json").read_text())["args"]
        a.train_per_class, a.dev_per_class = args["train_per_class"], args["dev_per_class"]
    rows, audit = p4.load_records()
    (HERE / "lavdf_audit.json").write_text(json.dumps(audit, indent=2))
    for split in ("train", "dev", "test"):
        write(f"lavdf_{split}_ids.csv", ["video_id", "class", "original"],
              [(vid(p4, r["path"]), p4.CLASSES[r["cls"]], r["original"]) for r in rows if r["split"] == split])
    ev = []
    for r in rows:
        for k, (s, e) in enumerate(r["periods"]):
            v = vid(p4, r["path"])
            ev.append((f"{Path(v).stem}_e{k}", v, r["split"], f"{s:.3f}", f"{e:.3f}", p4.CLASSES[r["cls"]]))
    write("lavdf_events.csv", ["event_id", "video_id", "split", "start_s", "end_s", "class"], ev)
    train_dev, _ = p4.choose([r for r in rows if r["split"] != "test"], {"train": a.train_per_class, "dev": a.dev_per_class})
    test, _ = p4.choose([r for r in rows if r["split"] == "test"], {"test": a.test_per_class})
    for split, chosen in (("train", [r for r in train_dev if r["split"] == "train"]),
                          ("dev", [r for r in train_dev if r["split"] == "dev"]), ("test", test)):
        write(f"lavdf_{split}_sampled_ids.csv", ["video_id", "class"], [(vid(p4, r["path"]), p4.CLASSES[r["cls"]]) for r in chosen])
    write("lavdf_spatial_test_ids.csv", ["video_id", "class"],
          [(vid(p4, r["path"]), p4.CLASSES[r["cls"]]) for r in test if r["cls"] == 2])


if __name__ == "__main__":
    main()

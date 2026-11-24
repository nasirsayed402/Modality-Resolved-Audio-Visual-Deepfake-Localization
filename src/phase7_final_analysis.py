# Author: nasir
# Date: 2026-08-19 07:13:59
import argparse
import collections
import csv
import hashlib
import json
import math
import os
import tempfile
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path("/results/phase_7_final_analysis")
PHASE5 = Path("/results/phase_5_optimization")
PHASE6 = Path("/results/phase_6_evaluation")
FIGURES = ("figure_1_success_cases.png", "figure_2_failure_cases.png", "figure_3_final_sota_comparison.png")
TABLES = ("table_1_final_sota_comparison.csv", "table_2_error_analysis.csv", "table_3_contribution_summary.csv")
REFERENCES = ("BA-TFD+", "TransHFC", "CLFormer", "ERF-BA-TFD+", "CCFormer")


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_model(phase5):
    import torch
    source = phase5 / "phase_4_model_source.py"
    checkpoint = phase5 / "selected_model.pt"
    config_file = phase5 / "optimization_config.json"
    if not (source.is_file() and checkpoint.is_file() and config_file.is_file()):
        raise FileNotFoundError("Phase 5 source, selected_model.pt and optimization_config.json")
    code = source.read_bytes()
    config = json.loads(config_file.read_text())
    if hashlib.sha256(code).hexdigest() != config["phase4_source_sha256"]:
        raise RuntimeError("Phase 5 source digest does not match the trained model")
    p4 = types.ModuleType("phase4_phase7")
    exec(compile(code, str(source), "exec"), p4.__dict__)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["configuration"]
    p4.T = int(cfg["bins"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = p4.Proposed().to(device)
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()
    return p4, model, device, config, cfg, checkpoint


def selected_test(p4, cap, cache):
    records, audit = p4.load_records()
    chosen, strata = p4.choose([r for r in records if r["split"] == "test"], {"test": cap})
    usable, invalid = [], collections.Counter()
    for n, row in enumerate(chosen, 1):
        try:
            p4.extract(row, cache)
            usable.append(row)
        except Exception as exc:
            invalid[type(exc).__name__] += 1
        if n % 100 == 0 or n == len(chosen):
            print(f"Prepared {n}/{len(chosen)} clips", flush=True)
    if not usable or not any(r["cls"] for r in usable):
        raise RuntimeError(f"No usable annotated fake test samples: {dict(invalid)}")
    return usable, len(chosen), dict(invalid), strata, audit


def reuse_feature_cache(destination):
    linked = 0
    for directory in (PHASE6 / "feature_cache", PHASE5 / "feature_cache"):
        if not directory.is_dir():
            continue
        for item in directory.iterdir():
            if item.suffix != ".npz" or not item.is_file():
                continue
            target = destination / item.name
            if target.exists():
                continue
            try:
                os.link(item, target)
                linked += 1
            except OSError:
                pass
    print(f"Reused {linked} caches", flush=True)


def evaluation_context(p4, model, device, phase5, phase6, cfg, checkpoint, test, selected_total, strata, cache):
    summary_file = phase6 / "evaluation_summary.json"
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text())
        matches = (summary.get("phase5_selected_config") == cfg
                   and summary.get("test_video_count") == len(test) == selected_total
                   and summary.get("test_sample_strata") == strata
                   and summary.get("source_sha256") == hashlib.sha256((phase5 / "phase_4_model_source.py").read_bytes()).hexdigest())
        if matches:
            final = next((run for run in summary.get("full_class_wise_per_seed", [])
                          if Path(run.get("checkpoint", "")).resolve() == checkpoint.resolve()), None)
            if final is not None and number(final.get("dev_cutoff")) is not None:
                return float(final["dev_cutoff"]), summary, True, "Phase 6 recorded dev cutoff for exact Phase 5 checkpoint"
        print("Phase 6 rows excluded", flush=True)
    config = json.loads((phase5 / "optimization_config.json").read_text())
    caps = config["args"]
    all_rows, _ = p4.load_records()
    dev, _ = p4.choose([r for r in all_rows if r["split"] == "dev"], {"dev": caps["dev_per_class"]})
    valid = []
    for row in dev:
        try:
            p4.extract(row, cache)
            valid.append(row)
        except Exception:
            continue
    if not valid:
        raise RuntimeError("Cannot choose proposal cutoff: Phase 6 cutoff unavailable and Phase 5 dev videos unreadable")
    predictions = p4.predictions(model, valid, cache, device, 32)
    return float(p4.select_cutoff(predictions)), None, False, "Dev-only cutoff selected with Phase 4 algorithm"


def video_resolution(path):
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width * height if width > 0 and height > 0 else None
    finally:
        capture.release()


def describe(p4, predictions, cutoff, inspect_resolution):
    observed = []
    for item in predictions:
        row = item["r"]
        estimates = p4.proposals(item["time"], row["duration"], cutoff, item["boundary"])
        pairs = [(p4.tiou(p, gt), p, gt) for p in estimates for gt in row["periods"]]
        best_iou, best_pred, best_gt = max(pairs, key=lambda x: x[0]) if pairs else (0., None, None)
        error = ((abs(best_pred[0] - best_gt[0]) + abs(best_pred[1] - best_gt[1])) / 2
                 if best_pred is not None and best_iou >= .5 else None)
        proxy, _, n_proxy = p4.spatial_score([item])
        cls = row["cls"]
        temporal_ok = not estimates if cls == 0 else best_iou >= .5
        modality_ok = int(item["category"]) == cls
        spatial_ok = True if cls != 2 or proxy is None else proxy >= .5
        observed.append({"item": item, "proposals": estimates, "best_iou": best_iou,
                         "boundary_error": error, "proxy_iou": proxy, "proxy_frames": n_proxy,
                         "resolution": video_resolution(row["path"]) if inspect_resolution else None,
                         "success": temporal_ok and modality_ok and spatial_ok,
                         "temporal_ok": temporal_ok, "modality_ok": modality_ok})
    return observed


def failure_table(p4, outcomes, robustness):
    fake = [x for x in outcomes if x["item"]["r"]["cls"] != 0]
    resolution = [x["resolution"] for x in outcomes if x["resolution"] is not None]
    low_cutoff = float(np.quantile(resolution, .25)) if len(resolution) >= 4 else None
    groups = {
        "very short manipulation (≤ one bin)": [x for x in fake if any((b - a) <= x["item"]["r"]["duration"] / p4.T for a, b in x["item"]["r"]["periods"])],
        "missed temporal forgery": [x for x in fake if not x["temporal_ok"]],
        "inaccurate boundaries among detected fakes": [x for x in fake if x["temporal_ok"] and (x["best_iou"] < .75 or (x["boundary_error"] or 0) > x["item"]["r"]["duration"] / p4.T)],
        "audio-only forgery": [x for x in fake if x["item"]["r"]["cls"] == 1],
        "visual-only forgery": [x for x in fake if x["item"]["r"]["cls"] == 2],
        "simultaneous audio-visual forgery": [x for x in fake if x["item"]["r"]["cls"] == 3],
        "incorrect modality attribution": [x for x in outcomes if not x["modality_ok"]],
        "low source resolution (bottom quartile)": [x for x in outcomes if low_cutoff is not None and x["resolution"] is not None and x["resolution"] <= low_cutoff],
        "false alarm on real video": [x for x in outcomes if x["item"]["r"]["cls"] == 0 and not x["temporal_ok"]],
    }
    rows = []
    for category, group in groups.items():
        count = len(group)
        failed = sum(not x["success"] for x in group)
        event = category in ("incorrect modality attribution", "missed temporal forgery", "false alarm on real video",
                             "inaccurate boundaries among detected fakes")
        if event:
            denominator = (len(outcomes) if category == "incorrect modality attribution" else
                           len(fake) if category == "missed temporal forgery" else
                           len(outcomes) - len(fake) if category == "false alarm on real video" else
                           sum(x["temporal_ok"] for x in fake))
            rate = 100 * count / denominator if denominator else None
            pattern = f"{count} affected of {denominator} eligible; event frequency"
        else:
            rate = 100 * failed / count if count else None
            pattern = f"{failed}/{count} fail joint temporal + modality + assessable face-proxy criterion"
        rows.append({"Error category": category, "Sample count": count, "Failure count": count if event else failed,
                     "Failure rate (%)": rate, "Rate denominator": denominator if event else count,
                     "Relevant metric": "error event frequency" if event else "joint temporal + modality + assessable face-proxy success",
                     "Observed failure pattern": pattern, "Evidence source": "Phase 7 actual held-out predictions",
                     "Definition": f"bottom-quartile pixel area ≤{low_cutoff:.0f}" if category.startswith("low source") and low_cutoff is not None else "boundaries use original seconds; overlap threshold 0.50"})
    unavailable = {
        "weak facial manipulation": "No manipulated-pixel strength ground truth; face box is only a coarse proxy",
        "compression": "No per-video failure labels for the separately measured Phase 6 JPEG perturbations",
        "background noise": "No recorded per-video noise intensity or noisy predictions",
        "audio-video desynchronization": "No per-video Phase 6 offset outcomes available",
    }
    for category, reason in unavailable.items():
        evidence = next((r for r in robustness if
                         ("JPEG" in r.get("Type", "") if category == "compression" else
                          "noise" in r.get("Type", "") if category == "background noise" else
                          "AV offset" in r.get("Type", "") if category == "audio-video desynchronization" else False)
                         and r.get("Status") == "evaluated"), None)
        rows.append({"Error category": category, "Sample count": number(evidence.get("Test videos")) if evidence else None,
                     "Failure count": None, "Failure rate (%)": None, "Rate denominator": None,
                     "Relevant metric": "Phase 6 modality macro F1" if evidence else None,
                     "Observed failure pattern": reason, "Evidence source": "Phase 6 aggregate perturbation results" if evidence else "not measured",
                     "Definition": f"Measured F1 {evidence.get('Modality macro F1')} at severity {evidence.get('Severity')}" if evidence else "unavailable"})
    return rows, low_cutoff


def hash_order(outcomes):
    return sorted(outcomes, key=lambda x: hashlib.sha256(x["item"]["r"]["path"].encode()).hexdigest())


def failure_tags(p4, case):
    row = case["item"]["r"]
    tags = []
    if any((b - a) <= row["duration"] / p4.T for a, b in row["periods"]):
        tags.append("short manipulation")
    if row["cls"] and not case["temporal_ok"]:
        tags.append("missed interval")
    elif row["cls"] and (case["best_iou"] < .75 or (case["boundary_error"] or 0) > row["duration"] / p4.T):
        tags.append("boundary error")
    if not case["modality_ok"]:
        tags.append("wrong modality")
    if row["cls"] == 2 and case["proxy_iou"] is not None and case["proxy_iou"] < .5:
        tags.append("face-proxy mismatch")
    if row["cls"] == 0 and not case["temporal_ok"]:
        tags.append("false alarm")
    return tags or ["other failure"]


def examples(p4, outcomes, kind, limit=3):
    selected, used = [], set()
    if kind == "failure":
        for tag in ("short manipulation", "boundary error", "wrong modality", "missed interval", "face-proxy mismatch", "false alarm"):
            group = hash_order([x for x in outcomes if not x["success"] and
                                x["item"]["r"]["path"] not in used and tag in failure_tags(p4, x)])
            if group:
                selected.append(group[0]); used.add(group[0]["item"]["r"]["path"])
                if len(selected) >= limit:
                    return selected
    if kind == "success":
        spatial = hash_order([x for x in outcomes if x["success"] and x["item"]["r"]["cls"] == 2
                              and x["proxy_iou"] is not None and x["proxy_iou"] >= .5])
        if spatial:
            selected.append(spatial[0]); used.add(spatial[0]["item"]["r"]["path"])
    for cls in ((2, 1, 3, 0) if kind == "success" else (1, 2, 3, 0)):
        group = hash_order([x for x in outcomes if x["item"]["r"]["cls"] == cls and x["success"] == (kind == "success")])
        group = [x for x in group if x["item"]["r"]["path"] not in used]
        if group:
            selected.append(group[0]); used.add(group[0]["item"]["r"]["path"])
            if len(selected) >= limit:
                return selected
    for item in hash_order([x for x in outcomes if x["success"] == (kind == "success")]):
        if item["item"]["r"]["path"] not in used:
            selected.append(item)
            if len(selected) >= limit:
                break
    return selected


def example_figure(p4, cases, cache, cutoff, path, success):
    import cv2
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.7), layout="constrained")
    for row, case in enumerate(cases):
        item, truth = case["item"], case["item"]["r"]
        video, audio, *_ = p4.extract(truth, cache)
        duration = truth["duration"]
        moments = (np.arange(p4.T) + .5) * duration / p4.T
        ax = axes[row, 0]
        ax.plot(moments, item["time"], color="#2E6587", lw=1.5, label="Fake probability")
        ax.axhline(cutoff, color="#575757", linestyle=":", lw=1, label="Dev cutoff")
        for i, (a, b) in enumerate(truth["periods"]):
            ax.axvspan(a, b, color="#DAA263", alpha=.38, label="Truth" if i == 0 else None)
        for i, (a, b, score) in enumerate(case["proposals"]):
            ax.hlines(.96, a, b, color="#1A785F", lw=4, label="Prediction" if i == 0 else None)
        ax.set(xlim=(0, duration), ylim=(0, 1.07), xlabel="Video time (s)", ylabel="Fake probability",
               title=f"Truth: {p4.CLASSES[truth['cls']]} | predicted: {p4.CLASSES[item['category']]}" +
                     ("\n" + ", ".join(failure_tags(p4, case)[:2]) if not success else ""))
        if row == 0:
            ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
        middle = int(np.clip(np.mean(truth["periods"][0]) * p4.T / duration, 0, p4.T - 1)) if truth["periods"] else p4.T // 2
        ax = axes[row, 1]
        ax.imshow(video[middle, 0], cmap="gray", vmin=0, vmax=255)
        if truth["cls"] == 2 and bool(item["valid"][middle]):
            heat = cv2.resize(item["spatial"][middle].astype(np.float32), (p4.W, p4.H))
            ax.imshow(heat, cmap="magma", vmin=0, vmax=1, alpha=.38)
            mask = cv2.resize(item["mask"][middle].astype(np.uint8), (p4.W, p4.H), interpolation=cv2.INTER_NEAREST)
            if mask.any() and not mask.all():
                ax.contour(mask, levels=[.5], colors=["#3CE0D0"], linewidths=1.2)
            ax.set_title(f"Predicted map + face-box proxy (IoU {case['proxy_iou']:.2f})" if case["proxy_iou"] is not None else "Predicted map + face-box proxy", fontsize=9)
        else:
            ax.set_title("Face proxy unavailable for this modality", fontsize=9)
        ax.axis("off")
        ax = axes[row, 2]
        ax.imshow(audio.T, origin="lower", aspect="auto", extent=(0, duration, 0, p4.ADIM), cmap="viridis")
        for a, b in truth["periods"]:
            ax.axvspan(a, b, color="white", alpha=.17)
        ax.set(xlabel="Video time (s)", ylabel="Log spectral band", title="Aligned input audio features")
    for row in range(len(cases), 3):
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(("Deterministically selected successful test videos" if success else "Deterministically selected held-out failures")
                 + "\nInput features and predicted maps are descriptive, not causal explanations", fontsize=12)
    if not cases:
        fig.text(.5, .48, "No cases satisfy this selection criterion", ha="center", fontsize=13)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def phase6_comparable(phase6, verified):
    if not verified:
        return None
    stats = read_csv(phase6 / "table_3_statistical_tests.csv")
    ablation = read_csv(phase6 / "table_1_ablation_results.csv")
    if not stats or not ablation:
        return None
    proposed = next((r for r in ablation if r.get("Ablation") == "full"), None)
    other = next((r for r in ablation if r.get("Ablation") != "full" and number(r.get("Average AP mean")) is not None
                  and number(r.get("Modality macro F1 mean")) is not None), None)
    if proposed is None or other is None:
        return None
    comparator_rows = [r for r in stats if r.get("Model", "").startswith("Strongest ablation:")]
    label = comparator_rows[0]["Model"] if comparator_rows else None
    if label is None:
        return None
    other = next((r for r in ablation if r.get("Ablation") == label.split(": ", 1)[-1]), None)
    if other is None or number(other.get("Training seeds")) != number(proposed.get("Training seeds")):
        return None
    return {"stats": stats, "proposed": proposed, "comparator": other, "label": label}


def published_rows():
    benchmark = "https://github.com/ControlNet/LAV-DF#baseline-benchmark"
    result = []
    for name in REFERENCES:
        official = name == "BA-TFD+"
        result.append({"Model": name, "Dataset": "LAV-DF official full benchmark" if official else "not verified",
                       "Temporal Localization": "reported" if official else "unavailable",
                       "Modality Localization": "not comparable", "Spatial Localization": "not comparable",
                       "AP@0.5": .963 if official else None, "AP@0.75": .8496 if official else None,
                       "AP@0.95": .0444 if official else None, "F1": None, "Source": benchmark if official else "unavailable",
                       "Value origin": "official repository benchmark; percentages / 100" if official else "unavailable; no verified matched run",
                       "Directly comparable": "no; official full-set protocol differs" if official else "no",
                       "Sample count": None})
    return result


def comparison(p4, measured, n, phase6_data):
    rows = [{"Model": "Proposed Phase 5 checkpoint", "Dataset": "LAV-DF stratified held-out sample",
             "Temporal Localization": "evaluated", "Modality Localization": "evaluated",
             "Spatial Localization": "whole-face proxy only; not manipulated-pixel GT",
             "AP@0.5": measured["AP@0.50"], "AP@0.75": measured["AP@0.75"], "AP@0.95": measured["AP@0.95"],
             "F1": measured["Modality macro F1"], "Source": "Phase 7 actual test inference",
             "Value origin": "measured; single saved checkpoint", "Directly comparable": "only if identical sample and metric protocol", "Sample count": n}]
    if phase6_data:
        for name in ("Proposed", phase6_data["label"]):
            base = phase6_data["proposed"] if name == "Proposed" else phase6_data["comparator"]
            metrics = {r["Metric"]: number(r.get("Mean")) for r in phase6_data["stats"] if r["Model"] == name}
            rows.append({"Model": f"{name} (Phase 6 matched seeds)", "Dataset": "LAV-DF matched Phase 6 test sample",
                         "Temporal Localization": "evaluated", "Modality Localization": "evaluated",
                         "Spatial Localization": "face proxy only; not manipulated-pixel GT",
                         "AP@0.5": metrics.get("AP@0.50"), "AP@0.75": metrics.get("AP@0.75"),
                         "AP@0.95": metrics.get("AP@0.95"), "F1": number(base.get("Modality macro F1 mean")),
                         "Source": "Phase 6 table_3_statistical_tests.csv + table_1_ablation_results.csv",
                         "Value origin": f"reproduced; {base['Training seeds']} independent training seeds",
                         "Directly comparable": "yes; these two Phase 6 aggregate rows share samples and thresholds",
                         "Sample count": number(base.get("Test videos"))})
    return rows + published_rows()


def contribution_rows(measured, phase6_data, phase6, complexity):
    metrics = (
        ("Temporal localization", "Average AP", "Average AP mean"),
        ("Modality identification", "Modality macro F1", "Modality macro F1 mean"),
        ("Spatial localization", "Spatial proxy IoU", "Spatial proxy IoU mean"),
    )
    rows = []
    for topic, result_key, phase6_key in metrics:
        baseline = number(phase6_data["comparator"].get(phase6_key)) if phase6_data else None
        current = number(measured.get(result_key))
        if topic == "Spatial localization":
            baseline = None if not phase6_data or "without visual input" in phase6_data["comparator"].get("Ablation", "") else baseline
        rows.append({"Contribution": topic, "Proposed Result": current,
                     "Best Comparable Baseline": baseline,
                     "Difference": None,
                     "Evidence Source": "Phase 7 held-out inference for proposed; Phase 6 mean is a different aggregation" if baseline is not None else "Phase 7 held-out inference only; spatial value is face-box proxy, not pixel GT",
                     "Interpretation": "Compare Phase 6 paired aggregates for an effect estimate; do not subtract a single checkpoint from a multi-seed mean"})
    if phase6_data:
        for topic, key in (("Temporal localization (paired Phase 6 means)", "Average AP mean"),
                           ("Modality identification (paired Phase 6 means)", "Modality macro F1 mean"),
                           ("Spatial face-box proxy (paired Phase 6 means)", "Spatial proxy IoU mean")):
            a, b = number(phase6_data["proposed"].get(key)), number(phase6_data["comparator"].get(key))
            rows.append({"Contribution": topic, "Proposed Result": a,
                         "Best Comparable Baseline": b, "Difference": a - b if a is not None and b is not None else None,
                         "Evidence Source": "Phase 6 matched-seed ablations; same held-out videos",
                         "Interpretation": "descriptive difference; statistical significance only if paired test supplied"})
    robust = read_csv(phase6 / "table_2_robustness_generalization.csv") if phase6_data else []
    external = next((r for r in robust if r.get("Type") == "FakeAVCeleb classification"), None)
    clean = next((r for r in robust if r.get("Type") == "clean"), None)
    perturbed = [r for r in robust if r.get("Status") == "evaluated" and r.get("Type") != "clean"]
    robust_metric = min((number(r.get("Modality macro F1")) for r in perturbed if number(r.get("Modality macro F1")) is not None), default=None)
    rows.extend([
        {"Contribution": "Cross-dataset generalization", "Proposed Result": number(external.get("Modality macro F1")) if external else None,
         "Best Comparable Baseline": None, "Difference": None,
         "Evidence Source": "Phase 6 FakeAVCeleb classification only" if external else "unavailable",
         "Interpretation": "No external temporal or spatial labels; FF++ audio-visual protocol incompatible"},
        {"Contribution": "Robustness (worst observed perturbation F1)", "Proposed Result": robust_metric,
         "Best Comparable Baseline": number(clean.get("Modality macro F1")) if clean else None,
         "Difference": robust_metric - number(clean.get("Modality macro F1")) if robust_metric is not None and clean and number(clean.get("Modality macro F1")) is not None else None,
         "Evidence Source": "Phase 6 same-checkpoint clean and perturbation rows" if clean else "unavailable",
         "Interpretation": "clean-to-perturbed change, not a comparison against another model"},
        {"Contribution": "Computational efficiency", "Proposed Result": complexity, "Best Comparable Baseline": None,
         "Difference": None, "Evidence Source": "Phase 7 eight held-out videos; model forward only; no matched Phase 3 protocol",
         "Interpretation": "parameter count and GPU latency require the same hardware and input protocol"},
    ])
    return rows


def comparison_plot(data, output, phase6_data):
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    if phase6_data:
        subset = [r for r in data if r["Model"].endswith("(Phase 6 matched seeds)")]
        x = np.arange(3)
        for shift, row, color in zip((-.18, .18), subset, ("#326A84", "#B77954")):
            ax.bar(x + shift, [row[k] if row[k] is not None else np.nan for k in ("AP@0.5", "AP@0.75", "AP@0.95")],
                   width=.34, label=row["Model"], color=color)
        ax.set(xticks=x, xticklabels=["AP@0.50", "AP@0.75", "AP@0.95"],
               ylabel="Held-out localization AP", ylim=(0, 1),
               title="Directly comparable Phase 6 matched-seed LAV-DF results")
        ax.legend(frameon=False, fontsize=8)
    else:
        row = data[0]
        ax.bar(["AP@0.50", "AP@0.75", "AP@0.95"], [row[k] if row[k] is not None else np.nan for k in ("AP@0.5", "AP@0.75", "AP@0.95")],
               color="#326A84", width=.55)
        ax.set(ylabel="Held-out localization AP", ylim=(0, 1),
               title="Proposed model only: no verified matched baseline results")
    ax.text(.5, -.18, "Official BA-TFD+ full-set values are listed; its protocol is not directly comparable.",
            transform=ax.transAxes, ha="center", fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Real Phase 7 held-out error analysis; requires trained Phase 5 artifacts")
    parser.add_argument("--test-per-class", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--skip-resolution-probe", action="store_true")
    args, _ = parser.parse_known_args()
    if args.test_per_class < 1 or args.batch < 1:
        parser.error("test-per-class and batch must be positive")
    p4, model, device, config, cfg, checkpoint = load_model(PHASE5)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".phase7_cache_") as directory:
        cache = Path(directory)
        reuse_feature_cache(cache)
        test, total, invalid, strata, audit = selected_test(p4, args.test_per_class, cache)
        cutoff, phase6_summary, verified, cutoff_origin = evaluation_context(p4, model, device, PHASE5, PHASE6,
                                                                              cfg, checkpoint, test, total, strata, cache)
        predictions = p4.predictions(model, test, cache, device, args.batch)
        measured, curve = p4.metrics(predictions, cutoff)
        latency, memory, latency_n = p4.benchmark(model, test[:8], cache, device)
        complexity = f"{sum(x.numel() for x in model.parameters()):,} parameters; {latency:.2f} ms/video median forward on {device}; N={latency_n}"
        outcomes = describe(p4, predictions, cutoff, not args.skip_resolution_probe)
        matched = phase6_comparable(PHASE6, verified)
        comparison_rows = comparison(p4, measured, len(test), matched)
        quality_rows, low_threshold = failure_table(p4, outcomes,
                                                    read_csv(PHASE6 / "table_2_robustness_generalization.csv") if verified else [])
        contribution = contribution_rows(measured, matched, PHASE6, complexity)
        save_csv(OUT / TABLES[0], comparison_rows)
        save_csv(OUT / TABLES[1], quality_rows)
        save_csv(OUT / TABLES[2], contribution)
        example_figure(p4, examples(p4, outcomes, "success"), cache, cutoff, OUT / FIGURES[0], True)
        example_figure(p4, examples(p4, outcomes, "failure"), cache, cutoff, OUT / FIGURES[1], False)
        comparison_plot(comparison_rows, OUT / FIGURES[2], matched)
    print(f"Measured {len(test)}/{total} videos")
    print(f"AP@0.50={measured['AP@0.50']}")
    print(f"Phase 6 matched: {matched}")
    print(f"Output: {OUT}")
    for name in FIGURES + TABLES:
        print(name)


if __name__ == "__main__":
    main()

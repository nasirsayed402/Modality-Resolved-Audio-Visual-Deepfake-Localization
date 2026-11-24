# Author: nasir
# Date: 2026-08-14 02:06:57
import argparse
import csv
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}".replace(" ", "_")
        if isinstance(v, dict):
            out.update(flat(v, key + "_"))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def write_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(REPO)} ({len(rows)} rows)")


def copy(src, dst):
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"copied {src.name} -> {dst.relative_to(REPO)}")


def history_rows(history):
    rows = []
    for h in history:
        r = {}
        for k, v in h.items():
            r.update(flat(v, k + "_") if isinstance(v, dict) else {k: v})
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder holding phase_2_dataset_eda ... phase_7_final_analysis")
    R = Path(ap.parse_args().results)
    p2, p3, p4, p5, p6, p7 = (R / n for n in ("phase_2_dataset_eda", "phase_3_baselines", "phase_4_proposed_model",
                                              "phase_5_optimization", "phase_6_evaluation", "phase_7_final_analysis"))
    copy(p3 / "config.json", REPO / "configs/phase3_config.json")
    copy(p4 / "config.json", REPO / "configs/phase4_config.json")
    copy(p5 / "optimization_config.json", REPO / "configs/phase5_optimization_config.json")
    copy(p6 / "config.json", REPO / "configs/phase6_config.json")
    if (p4 / "training_history.json").is_file():
        write_rows(REPO / "logs/phase4/epochs.csv", history_rows(json.loads((p4 / "training_history.json").read_text())))
    if (p5 / "run_histories.json").is_file():
        rh = json.loads((p5 / "run_histories.json").read_text())
        write_rows(REPO / "logs/phase5/final_training_epochs.csv", history_rows(rh.get("final_training") or []))
        copy(p5 / "run_histories.json", REPO / "logs/phase5/run_histories.json")
    if (p5 / "training_history.json").is_file():
        write_rows(REPO / "logs/phase5/training_history_epochs.csv", history_rows(json.loads((p5 / "training_history.json").read_text())))
    if (p6 / "evaluation_summary.json").is_file():
        s = json.loads((p6 / "evaluation_summary.json").read_text())
        write_rows(REPO / "logs/phase6/per_seed_test_scores.csv",
                   [{"seed": r["seed"], "dev_cutoff": r["dev_cutoff"], "checkpoint": r["checkpoint"], **flat(r["metrics"])}
                    for r in s.get("full_class_wise_per_seed", [])])
        copy(p6 / "evaluation_summary.json", REPO / "logs/phase6/evaluation_summary.json")
    if (p6 / "ablation_run_details.json").is_file():
        d = json.loads((p6 / "ablation_run_details.json").read_text())
        write_rows(REPO / "logs/phase6/ablation_per_seed_scores.csv",
                   [{"variant": v, "seed": r["seed"], **flat(r["metrics"])} for v, runs in d.items() for r in runs])
    if (p4 / "metrics.json").is_file():
        m = json.loads((p4 / "metrics.json").read_text())
        write_rows(REPO / "results/phase4_test_ap_by_tiou.csv",
                   [{"tiou": k, "AP": v} for k, v in (m.get("test_AP_by_tIoU") or {}).items()])
        copy(p4 / "metrics.json", REPO / "results/phase4_metrics.json")
    for src, dst in [(p2 / "table_1_dataset_summary.csv", "results/phase2/table_1_dataset_summary.csv"),
                     (p2 / "table_2_descriptive_statistics.csv", "results/phase2/table_2_descriptive_statistics.csv"),
                     (p2 / "table_3_quality_bias_analysis.csv", "results/phase2/table_3_quality_bias_analysis.csv"),
                     (p3 / "table_1_baseline_results.csv", "results/phase3/table_1_baseline_results.csv"),
                     (p3 / "table_2_sota_comparison.csv", "results/phase3/table_2_sota_comparison.csv"),
                     (p3 / "table_3_computational_cost.csv", "results/phase3/table_3_computational_cost.csv"),
                     (p4 / "table_1_overall_performance.csv", "results/phase4/table_1_overall_performance.csv"),
                     (p4 / "table_2_modality_performance.csv", "results/phase4/table_2_modality_performance.csv"),
                     (p4 / "table_3_model_complexity.csv", "results/phase4/table_3_model_complexity.csv"),
                     (p5 / "table_1_hyperparameter_results.csv", "results/phase5/table_1_hyperparameter_results.csv"),
                     (p5 / "table_2_training_strategy_results.csv", "results/phase5/table_2_training_strategy_results.csv"),
                     (p5 / "table_3_final_configuration.csv", "results/phase5/table_3_final_configuration.csv"),
                     (p6 / "table_1_ablation_results.csv", "results/phase6/table_1_ablation_results.csv"),
                     (p6 / "table_2_robustness_generalization.csv", "results/phase6/table_2_robustness_generalization.csv"),
                     (p6 / "table_3_statistical_tests.csv", "results/phase6/table_3_statistical_tests.csv"),
                     (p7 / "table_1_final_sota_comparison.csv", "results/phase7/table_1_final_sota_comparison.csv"),
                     (p7 / "table_2_error_analysis.csv", "results/phase7/table_2_error_analysis.csv"),
                     (p7 / "table_3_contribution_summary.csv", "results/phase7/table_3_contribution_summary.csv")]:
        copy(src, REPO / dst)


if __name__ == "__main__":
    main()

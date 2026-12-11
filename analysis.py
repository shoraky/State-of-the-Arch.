"""Aggregate completed AID transfer-learning runs."""

import argparse
import csv
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

from utils import MODELS, ROOT, digest, file_sha256, make_run_id, save_json

METRICS = ("val_top1", "test_top1", "test_top5", "macro_precision", "macro_recall",
           "macro_f1", "latency_ms", "memory_mib", "throughput_images_s", "training_hours")


def collect_runs(runs_dir):
    rows, issues = [], []
    for directory in sorted(p for p in Path(runs_dir).glob("*") if p.is_dir()):
        try:
            train, evaluation, benchmark = (json.loads((directory / f"{name}.json").read_text())
                                            for name in ("train", "evaluation", "benchmark"))
            resolved = train["resolved"]
            if resolved.get("dataset", "aid") != "aid":
                raise ValueError("Only AID runs are supported")
            run_id = directory.name
            if (run_id != make_run_id(resolved) or resolved["model"] not in MODELS or
                    any(item["run_id"] != run_id or item["status"] != "completed"
                        for item in (train, evaluation, benchmark))):
                raise ValueError("Run identity or status differs")
            checkpoint_path = directory / "best.pt"
            if (checkpoint_path.is_file() and
                    file_sha256(checkpoint_path) != train["checkpoint_sha256"]):
                raise ValueError("Checkpoint checksum differs")
            if (evaluation["split"] != "test" or
                    evaluation["split_hash"] != resolved["split_hash"] or
                    evaluation["samples"] != resolved["split_counts"]["test"] or
                    train["best_epoch"] != evaluation["checkpoint_epoch"] or
                    train["best_epoch"] != benchmark["checkpoint_epoch"]):
                raise ValueError("Test split or checkpoint differs")
            history = train["history"]
            if (not history or
                    train["best_epoch"] != max(history, key=lambda item: item["dev_top1"])["epoch"] or
                    not math.isclose(train["best_dev_top1"],
                                     max(item["dev_top1"] for item in history))):
                raise ValueError("Best checkpoint differs from validation history")
            for item in (evaluation, benchmark):
                if (item["model"] != resolved["model"] or
                        item.get("dataset", resolved.get("dataset", "aid")) !=
                        resolved.get("dataset", "aid") or
                        item["seed"] != resolved["seed"] or
                        item["parameter_count"] != resolved["parameter_count"]):
                    raise ValueError("Model identity differs")
            batch_one = next(batch for batch in benchmark["batches"] if batch["batch_size"] == 1)
            throughput = max(benchmark["batches"], key=lambda batch: batch["batch_size"])
            row = {"run_id": run_id, "dataset": resolved.get("dataset", "aid"),
                   "resolution": resolved["data"]["image_size"],
                   "model": resolved["model"], "seed": resolved["seed"],
                   "parameters": resolved["parameter_count"],
                   "pretrained": resolved["pretrained"],
                   "best_epoch": train["best_epoch"],
                   "val_top1": train["best_dev_top1"],
                   "test_top1": evaluation["top1"], "test_top5": evaluation["top5"],
                   "macro_precision": evaluation["macro_precision"],
                   "macro_recall": evaluation["macro_recall"],
                   "macro_f1": evaluation["macro_f1"],
                   "latency_ms": batch_one["median_ms_per_batch"],
                   "memory_mib": batch_one["peak_allocated_mib"],
                   "throughput_images_s": throughput["throughput_images_per_s"],
                   "training_hours": train["training_seconds"] / 3600,
                   "history": history,
                   "protocol": digest({"split": resolved["split_hash"],
                                       "data": {key: value for key, value in resolved["data"].items()
                                                if key not in {"data_dir", "download", "num_workers"}},
                                       "training": resolved["training"],
                                       "evaluation_precision": evaluation["precision"],
                                       "benchmark_precision": benchmark["precision"],
                                       "benchmark_settings": {key: benchmark.get(key) for key in
                                           ("warmup_iterations", "repetitions", "input_seed", "measurement_boundary")},
                                       "benchmark_batches": [item["batch_size"] for item in benchmark["batches"]],
                                       "gpu": benchmark["gpu"]})}
            row["shared_protocol"] = digest({
                "split": resolved["split_hash"],
                "data": {key: value for key, value in resolved["data"].items()
                         if key not in {"data_dir", "download", "num_workers", "image_size"}},
                "training": resolved["training"],
                "evaluation_precision": evaluation["precision"],
                "benchmark": {key: benchmark.get(key) for key in
                              ("precision", "warmup_iterations", "repetitions", "input_seed",
                               "measurement_boundary", "gpu")},
                "batch_sizes": [item["batch_size"] for item in benchmark["batches"]]})
            if any(not math.isfinite(row[name]) or row[name] < 0 for name in METRICS):
                raise ValueError("Invalid metric")
            rows.append(row)
        except (OSError, ValueError, KeyError, StopIteration, TypeError) as error:
            issues.append({"run_id": directory.name, "error": str(error)})
    return rows, issues


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["resolution"], row["model"])].append(row)
    summary = []
    for (dataset, resolution, model), group in sorted(groups.items()):
        point = {"dataset": dataset, "resolution": resolution, "model": model, "runs": len(group),
                 "seeds": ",".join(str(r["seed"]) for r in sorted(group, key=lambda r: r["seed"])),
                 "parameters": group[0]["parameters"]}
        for name in METRICS:
            values = [row[name] for row in group]
            point[f"{name}_mean"] = statistics.mean(values)
            point[f"{name}_std"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(point)
    return summary


def plot_results(rows, summary, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for row in rows:
        axes[0].plot([p["epoch"] for p in row["history"]],
                     [p["dev_top1"] for p in row["history"]],
                     label=f"{row['dataset']} {row['model']} r{row['resolution']} seed {row['seed']}")
    for point in summary:
        axes[1].scatter(point["latency_ms_mean"], point["test_top1_mean"],
                        label=f"{point['dataset']} {point['model']} r{point['resolution']}")
    axes[0].set(xlabel="Epoch", ylabel="Validation Top-1 (%)")
    axes[1].set(xlabel="Median latency (ms/image)", ylabel="Test Top-1 (%)")
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                      ncol=2, fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "overview.png", dpi=160)
    plt.close(fig)


def analyze(runs_dir, output_dir):
    runs_dir, output_dir = Path(runs_dir), Path(output_dir)
    if runs_dir.resolve() == output_dir.resolve():
        raise ValueError("output_dir must differ from runs_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, issues = collect_runs(runs_dir)
    incompatible_datasets = set()
    for dataset in {row["dataset"] for row in rows}:
        if len({row["shared_protocol"] for row in rows if row["dataset"] == dataset}) > 1:
            issues.append({"run_id": dataset, "error": "Shared protocol differs across experiments"})
    for dataset, resolution in {(row["dataset"], row["resolution"]) for row in rows}:
        if len({row["protocol"] for row in rows if row["dataset"] == dataset and row["resolution"] == resolution}) > 1:
            issues.append({"run_id": f"{dataset}/r{resolution}", "error": "Protocol mismatch"})
            incompatible_datasets.add((dataset, resolution))
    duplicate_runs = len({(row["dataset"], row["resolution"], row["model"], row["seed"])
                          for row in rows}) != len(rows)
    if duplicate_runs:
        issues.append({"run_id": "all", "error": "Duplicate model, resolution and seed"})
        for dataset, resolution, model, seed in {
                (row["dataset"], row["resolution"], row["model"], row["seed"]) for row in rows}:
            if sum((row["dataset"], row["resolution"], row["model"], row["seed"]) ==
                   (dataset, resolution, model, seed) for row in rows) > 1:
                incompatible_datasets.add((dataset, resolution))
    for dataset, resolution in {(row["dataset"], row["resolution"]) for row in rows}:
        dataset_rows = [row for row in rows if row["dataset"] == dataset and row["resolution"] == resolution]
        seed_sets = [{row["seed"] for row in dataset_rows if row["model"] == model}
                     for model in {row["model"] for row in dataset_rows}]
        if len({tuple(sorted(seeds)) for seeds in seed_sets}) > 1:
            issues.append({"run_id": f"{dataset}/r{resolution}", "error": "Seed mismatch"})
            incompatible_datasets.add((dataset, resolution))
    comparable = [row for row in rows if (row["dataset"], row["resolution"]) not in incompatible_datasets]
    summary = summarize(comparable)
    fields = ("dataset", "resolution", "model", "runs", "seeds", "parameters",
              *(f"{name}_{stat}" for name in METRICS for stat in ("mean", "std")))
    temporary = output_dir / "summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    os.replace(temporary, output_dir / "summary.csv")
    plot_results(comparable, summary, output_dir)
    missing = {f"{dataset}/r{resolution}": sorted(set(MODELS) -
               {row["model"] for row in comparable
                if row["dataset"] == dataset and row["resolution"] == resolution})
               for dataset in ("aid",) for resolution in (224, 384, 592)}
    missing = {key: models for key, models in missing.items() if models}
    parameter_counts = {f"{row['dataset']}/{row['model']}/r{row['resolution']}": row["parameters"]
                        for row in rows}
    manifest = {"status": "complete" if not missing and not issues else "incomplete",
                "runs_found": len(rows), "comparable_runs": len(comparable),
                "missing_models": missing, "parameters": parameter_counts,
                "parameter_matched": len(set(parameter_counts.values())) <= 1,
                "issues": issues}
    save_json(output_dir / "analysis.json", {"manifest": manifest, "summary": summary,
                                              "runs": [{k: v for k, v in row.items() if k != "history"}
                                                       for row in rows]})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default=str(ROOT / "artifacts" / "runs"))
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts" / "analysis"))
    args = parser.parse_args()
    print(json.dumps(analyze(args.runs_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()

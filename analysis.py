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
                   "throughput_batch_size": throughput["batch_size"],
                   "benchmark_precision": benchmark["precision"],
                   "benchmark_gpu": benchmark["gpu"],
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
    """Export comparable metrics and unsmoothed validation curves for publication."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, MaxNLocator, ScalarFormatter

    models = {"resnet": ("ResNet-18", "#0072B2", "o"),
              "deit": ("DeiT-Tiny", "#D55E00", "s"),
              "vim": ("Vim-Tiny", "#009E73", "^")}
    resolutions = (224, 384, 592)
    points = {(p["model"], p["resolution"]): p for p in summary}
    legend = [Line2D([], [], label=name, color=color, marker=marker,
                     linewidth=2, markersize=7)
              for name, color, marker in models.values()]
    style = {"font.family": "DejaVu Sans", "font.size": 11,
             "axes.labelcolor": "#334155", "text.color": "#0F172A",
             "axes.edgecolor": "#CBD5E1", "axes.spines.top": False,
             "axes.spines.right": False, "axes.titleweight": "bold",
             "axes.titlesize": 13, "axes.titlepad": 14,
             "svg.fonttype": "none", "svg.hashsalt": "aid-analysis"}

    def finish(fig, stem, bottom, top=0.87, legend_y=0.90):
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, legend_y),
                   ncol=3, frameon=False, columnspacing=3)
        fig.text(0.06, 0.025, bottom, fontsize=9, color="#475569", va="bottom")
        fig.tight_layout(rect=(0.02, 0.065, 0.99, top), h_pad=3, w_pad=2.5)
        for extension in ("png", "svg"):
            fig.savefig(output_dir / f"{stem}.{extension}", dpi=300,
                        facecolor="white", metadata={"Date": None} if extension == "svg" else None)
        plt.close(fig)

    def decorate(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.8)
        ax.tick_params(length=0, pad=8)

    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.text(0.06, 0.98, "AID | Accuracy and efficiency", va="top",
                 fontsize=22, fontweight="bold")
        seeds = sorted({row["seed"] for row in rows})
        fig.text(0.06, 0.93, f"{len(rows)} completed runs  /  seeds: {', '.join(map(str, seeds)) or 'none'}"
                 "  /  checkpoints selected on validation", color="#475569", va="top")
        metrics = [("test_top1", "a  Test accuracy", "Top-1 (%)", False),
                   ("macro_f1", "b  Class-balanced performance", "Macro F1 (%)", False),
                   ("latency_ms", "c  Single-image latency | lower is better", "Median latency (ms), log scale", True),
                   ("throughput_images_s", "d  Batched inference | higher is better", "Throughput (images/s), log scale", True),
                   ("training_hours", "e  Training + validation time", "Epoch time total (hours)", False),
                   ("memory_mib", "f  Inference memory | batch 1", "Peak allocated memory (MiB)", False)]
        for ax, (metric, title, label, logarithmic) in zip(axes.flat, metrics):
            for model, (_, color, marker) in models.items():
                values = [points.get((model, size)) for size in resolutions]
                means = [p[f"{metric}_mean"] if p else float("nan") for p in values]
                ax.plot(range(3), means, color=color, marker=marker,
                        linewidth=2.2, markersize=7)
                for x, point in enumerate(values):
                    # Show variation across seeds only when it was actually measured.
                    if point and point[f"{metric}_std"] is not None:
                        ax.errorbar(x, means[x], yerr=point[f"{metric}_std"],
                                    color=color, capsize=4, linewidth=1.3)
            ax.set(title=title, xlabel="Input resolution (pixels)", ylabel=label,
                   xticks=range(3), xticklabels=resolutions, xlim=(-0.15, 2.15))
            if logarithmic:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(ScalarFormatter())
            elif metric not in ("test_top1", "macro_f1"):
                ax.set_ylim(bottom=0)
            decorate(ax)
        precisions = ", ".join(sorted({r["benchmark_precision"].upper() for r in rows})) or "unavailable"
        batches = ", ".join(map(str, sorted({r["throughput_batch_size"] for r in rows}))) or "unavailable"
        finish(fig, "overview", f"{precisions} GPU-resident inference; latency batch 1, throughput batch {batches}.\n"
               "Points are seed means; error bars show seed SD when available. Single-seed results have no uncertainty estimate.\n"
               "Timing reflects recorded runtimes and storage. Recheck latency scaling on a common idle GPU.")

        fig, axes = plt.subplots(1, 3, figsize=(15, 5.7), sharey=True)
        fig.text(0.06, 0.98, "AID | Validation learning curves", va="top",
                 fontsize=22, fontweight="bold")
        fig.text(0.06, 0.89, "Raw epoch measurements  /  no smoothing  /  test data excluded",
                 color="#475569", va="top")
        for ax, size in zip(axes, resolutions):
            for row in rows:
                if row["resolution"] != size:
                    continue
                _, color, marker = models[row["model"]]
                ax.plot([p["epoch"] for p in row["history"]],
                        [p["dev_top1"] for p in row["history"]], color=color,
                        linewidth=1.8, alpha=0.85)
                ax.scatter(row["best_epoch"], row["val_top1"], color=color,
                           marker=marker, s=65, edgecolor="white", linewidth=0.8, zorder=3)
            ax.set(title=f"{size} × {size}", xlabel="Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            decorate(ax)
        axes[0].set_ylabel("Validation Top-1 (%)")
        finish(fig, "learning_curves", "Each line is one run; markers identify the checkpoint selected by validation Top-1.\n"
               "Missing experiments are omitted; the analysis manifest records incomplete or incompatible runs.",
               top=0.77, legend_y=0.83)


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

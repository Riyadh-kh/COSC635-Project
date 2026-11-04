"""Evaluate FaceMoE Rank-1/Rank-5 by distance, model size, and forward latency."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backbones import get_model
from backbones.swin_moe import MoEMlp
from preprocess import image_tensor, split_paths


def load_model(checkpoint, device):
    model = get_model("swin_moe", num_features=512, num_experts=3, k=2, fp16=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict_backbone", state), strict=True)
    return model.to(device).eval(), state


@torch.inference_mode()
def embed(model, paths, batch_size, device):
    features = []
    for start in range(0, len(paths), batch_size):
        images = torch.stack([image_tensor(p) for p in paths[start : start + batch_size]])
        features.append(F.normalize(model(images.to(device)), dim=1).cpu())
    return torch.cat(features)


def rank_metrics(similarities, subjects, probes):
    probe_ids = np.array([int(p.stem.split("_")[0]) for p in probes])
    distances = np.array([int(p.stem.split("_")[-1]) for p in probes])
    ranked = np.argsort(-similarities, axis=1, kind="stable")
    correct = np.array(subjects)[ranked] == probe_ids[:, None]
    metrics = {}
    for label, mask in [
        ("overall", np.ones(len(probes), dtype=bool)),
        ("4.20m", distances == 1),
        ("2.60m", distances == 2),
        ("1.00m", distances == 3),
    ]:
        metrics[label] = {
            "probes": int(mask.sum()),
            "rank1_percent": float(correct[mask, 0].mean() * 100),
            "rank5_percent": float(correct[mask, :5].any(axis=1).mean() * 100),
        }
    return metrics, ranked, correct


@torch.inference_mode()
def latency_ms(model, image, device):
    image = image.unsqueeze(0).to(device)
    for _ in range(5):
        F.normalize(model(image), dim=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(20):
        F.normalize(model(image), dim=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000 / 20


def save_results_csv(path, results):
    """Replace this run's rows, then recalculate mean/sample std across seeds."""
    fields = [
        "experiment", "split", "seed", "distance", "probes", "rank1_percent",
        "rank5_percent", "total_parameters", "effective_active_parameters_per_token",
        "latency_ms_batch1",
    ]
    seed = str(results["seed"]) if results["seed"] is not None else "fixed"
    run_key = (results["experiment"], results["split"], seed)
    rows = []
    if path.exists():
        with path.open(newline="") as f:
            rows = [
                row for row in csv.DictReader(f)
                if row["seed"] not in ("mean", "std")
                and (row["experiment"], row["split"], row["seed"]) != run_key
            ]
    for distance, metrics in results["metrics"].items():
        row = {field: results[field] for field in fields if field in results}
        row.update(metrics, seed=seed, distance=distance)
        rows.append(row)

    summaries = []
    groups = sorted({(r["experiment"], r["split"], r["distance"]) for r in rows if r["seed"] != "fixed"})
    for experiment, split, distance in groups:
        runs = [
            r for r in rows if r["seed"] != "fixed"
            and (r["experiment"], r["split"], r["distance"]) == (experiment, split, distance)
        ]
        for statistic in ("mean", "std"):
            row = dict.fromkeys(fields, "")
            row.update(experiment=experiment, split=split, seed=statistic, distance=distance)
            for field in fields[4:]:
                values = np.array([float(r[field]) for r in runs])
                row[field] = float(values.mean() if statistic == "mean" else values.std(ddof=1 if len(values) > 1 else 0))
            summaries.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows + summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/aligned"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/model.pt"))
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--experiment", help="CSV group; defaults to the checkpoint stage or baseline")
    parser.add_argument("--seed", type=int, help="Defaults to the seed recorded in the checkpoint")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    gallery, probes, subjects = split_paths(args.data, args.split)
    model, state = load_model(args.checkpoint, device)
    config = state.get("config", {})
    seed = args.seed if args.seed is not None else config.get("seed")
    stage = config.get("stage", "baseline")
    experiment = args.experiment or {1: "warmup", 2: "finetune"}.get(stage, stage)
    del state
    model.requires_grad_(False)
    print(f"Embedding {len(gallery)} gallery images and {len(probes)} probes...", flush=True)
    gallery_features = embed(model, gallery, args.batch_size, device)
    probe_features = embed(model, probes, args.batch_size, device)
    similarities = (probe_features @ gallery_features.T).numpy()
    metrics, ranked, correct = rank_metrics(similarities, subjects, probes)

    total = sum(p.numel() for p in model.parameters())
    # Per-token MoE estimate; different tokens can use all three experts in one image.
    inactive = sum(
        sum(p.numel() for p in layer.experts.parameters()) * (1 - layer.k / layer.num_experts)
        for layer in model.modules() if isinstance(layer, MoEMlp)
    )
    results = {
        "experiment": experiment, "seed": seed, "split": args.split,
        "checkpoint": str(args.checkpoint), "data": str(args.data),
        "gallery_images": len(gallery), "batch_size": args.batch_size,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": str(torch.__version__), "precision": "float32",
        "total_parameters": total, "effective_active_parameters_per_token": round(total - inactive),
        "latency_ms_batch1": latency_ms(model, image_tensor(probes[0]), device),
        "latency_warmup_iterations": 5, "latency_measured_iterations": 20,
        "metrics": metrics,
    }
    run = Path(experiment) / args.split / (f"seed_{seed}" if seed is not None else "fixed")
    output = args.output / "evaluations" / run
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    with (output / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["probe", "subject", "distance_id", "predicted_subject", "cosine", "rank1", "rank5"])
        for i, probe in enumerate(probes):
            writer.writerow([
                str(probe), int(probe.stem.split("_")[0]), int(probe.stem.split("_")[-1]),
                subjects[ranked[i, 0]], float(similarities[i, ranked[i, 0]]),
                bool(correct[i, 0]), bool(correct[i, :5].any()),
            ])

    failures = args.output / "failure_cases" / run
    failures.mkdir(parents=True, exist_ok=True)
    for old_panel in failures.glob("failure_*.jpg"):
        old_panel.unlink()
    for distance in (1, 2, 3):
        indices = [i for i, p in enumerate(probes) if not correct[i, 0] and p.stem.endswith(f"_{distance}")]
        for i in indices[:3]:
            true_gallery = gallery[subjects.index(int(probes[i].stem.split("_")[0]))]
            panel = np.hstack([cv2.imread(str(p)) for p in (probes[i], true_gallery, gallery[ranked[i, 0]])])
            cv2.imwrite(str(failures / f"failure_{probes[i].stem}.jpg"), panel)
    save_results_csv(args.output / "results.csv", results)
    print(json.dumps(results, indent=2))
    print(f"Saved evaluation to {output} and summary to {args.output / 'results.csv'}")


if __name__ == "__main__":
    main()

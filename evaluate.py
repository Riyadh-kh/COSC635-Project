"""Dev/Test identification, a fixed final suite, latency and result reports."""

import argparse
from collections import defaultdict
import csv
import html
import io
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image, ImageDraw

from common import (DISTANCES, Faces, cli_error, config_read, device_from, digest,
                    execution_identity, file_hash, image_path, image_tensor,
                    load_model, parameter_counts, preparation_identity,
                    read_json, read_records, require_same, seed_everything,
                    run_script, source_identity, write_csv, write_json)


def normalize_embeddings(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Embeddings must be a finite nonempty matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Cannot normalize a zero or overflowing embedding")
    return values / norms


def retrieval_loss(scores, gallery_ids, probe_ids, temperature=.1):
    """Gallery-class cross entropy; independent of the World CosFace head."""
    scores = np.asarray(scores, dtype=np.float64)
    gallery_ids, probe_ids = list(gallery_ids), list(probe_ids)
    if scores.shape != (len(probe_ids), len(gallery_ids)) or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Retrieval scores must match nonempty probe/gallery identity lists")
    if not np.isfinite(temperature) or temperature <= 0 or len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("Use a positive finite temperature and unique gallery identities")
    index = {sid: i for i, sid in enumerate(gallery_ids)}
    if not set(probe_ids).issubset(index):
        raise ValueError("Every probe needs a matching gallery identity")
    with np.errstate(over="ignore", invalid="ignore"):
        logits = (scores-scores.max(axis=1, keepdims=True))/temperature
    if not np.isfinite(logits).all():
        raise ValueError("Retrieval temperature is too small for these scores")
    true = [index[sid] for sid in probe_ids]
    return float(np.mean(np.log(np.exp(logits).sum(axis=1))-logits[np.arange(len(true)), true]))


def rank_metrics(gallery, probes, gallery_ids, probe_ids, distances, temperature=.1):
    gallery, probes = normalize_embeddings(gallery), normalize_embeddings(probes)
    gallery_ids, probe_ids, distances = np.asarray(gallery_ids), np.asarray(probe_ids), np.asarray(distances)
    if len(set(gallery_ids)) != len(gallery_ids) or len(gallery) != len(gallery_ids):
        raise ValueError("Use exactly one gallery image per identity")
    if len(probes) != len(probe_ids) or len(probes) != len(distances):
        raise ValueError("Probe labels and embeddings differ in length")
    if not set(probe_ids).issubset(set(gallery_ids)) or not set(distances).issubset(DISTANCES):
        raise ValueError("Every probe needs a gallery identity and a valid distance")
    scores = probes @ gallery.T
    canonical = np.argsort(gallery_ids, kind="stable")
    order = canonical[np.argsort(-scores[:, canonical], axis=1, kind="stable")]
    correct = gallery_ids[order] == probe_ids[:, None]
    metrics = {}
    for group, mask in [("overall", np.ones(len(probes), dtype=bool))] + [(f"distance_{d}", distances == d) for d in DISTANCES]:
        if mask.any():
            metrics[group] = {"probes": int(mask.sum()), "rank1_percent": float(100*correct[mask, 0].mean()),
                              "rank5_percent": float(100*correct[mask, :5].any(axis=1).mean()),
                              "retrieval_loss": retrieval_loss(scores[mask], gallery_ids, probe_ids[mask], temperature)}
    return metrics, order, scores, gallery, probes


def seed_summary(reports):
    if not reports or len({r["seed"] for r in reports}) != len(reports):
        raise ValueError("Use nonempty results with distinct seeds")
    if len({r["identity"]["dataset_id"] for r in reports}) != 1:
        raise ValueError("Cannot average runs on different prepared data")
    result = {}
    for group in reports[0]["metrics"]:
        count = reports[0]["metrics"][group]["probes"]
        if any(r["metrics"][group]["probes"] != count for r in reports):
            raise ValueError("Probe counts differ between seeds")
        result[group] = {"probes": count}
        for metric in ("rank1_percent", "rank5_percent"):
            values = [r["metrics"][group][metric] for r in reports]
            result[group][metric] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values) if len(values) > 1 else None}
    return result


class RoutingObserver:
    def __init__(self, model):
        from backbones.swin_moe import TopKRouter
        self.groups = []
        self.counts = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
        self.tokens = defaultdict(lambda: defaultdict(int))
        self.spatial = defaultdict(dict)
        self.images = defaultdict(lambda: defaultdict(int))
        self.handles = [module.register_forward_hook(self._hook(name)) for name, module in model.named_modules() if isinstance(module, TopKRouter)]

    def _hook(self, name):
        def capture(module, inputs, output):
            if self.groups:
                mask = output[0].detach().reshape(len(self.groups), -1, module.num_experts)
                for group, assignments in zip(self.groups, mask.long().cpu().numpy()):
                    values = assignments.sum(axis=0).tolist()
                    self.counts[group][name] = [a+b for a, b in zip(self.counts[group][name], values)]
                    self.tokens[group][name] += mask.shape[1]
                    if name not in self.spatial[group]:
                        self.spatial[group][name] = np.zeros_like(assignments, dtype=np.int64)
                    self.spatial[group][name] += assignments
                    self.images[group][name] += 1
        return capture

    def report(self):
        return {group: {name: {"selected_token_counts": counts, "tokens": self.tokens[group][name],
                               "assignment_fraction": [v/sum(counts) for v in counts],
                               "images": self.images[group][name],
                               "spatial_selection_probability": (self.spatial[group][name]/self.images[group][name]).tolist()}
                        for name, counts in layers.items()} for group, layers in self.counts.items()}

    def close(self):
        for handle in self.handles:
            handle.remove()


def extract(model, prepared, rows, device, batch_size=8, observer=None, before_batch=None):
    import torch
    from torch.utils.data import DataLoader
    output, offset = [], 0
    loader = DataLoader(Faces(prepared, rows), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    with torch.inference_mode():
        batches = iter(loader)
        while True:
            if before_batch is not None:
                before_batch()
            try:
                images = next(batches)
            except StopIteration:
                break
            if observer:
                observer.groups = ["gallery" if r["role"] == "gallery" else f"distance_{r['distance']}" for r in rows[offset:offset+len(images)]]
            features = model(images.to(device, non_blocking=device.type == "cuda")).float()
            if features.shape != (len(images), 512) or not torch.isfinite(features).all() or (features.norm(dim=1) <= 1e-12).any():
                raise ValueError("Model must return finite, nonzero 512-dimensional embeddings")
            output.append(features.cpu().numpy())
            offset += len(images)
    if observer:
        observer.groups = []
    return np.concatenate(output)


def measure(model, prepared, split, device, batch_size=8, observer=None, temperature=.1):
    gallery, probes = read_records(prepared, split, "gallery"), read_records(prepared, split, "probe")
    model.eval()
    gf, pf = extract(model, prepared, gallery, device, batch_size, observer), extract(model, prepared, probes, device, batch_size, observer)
    metrics, order, scores, gf, pf = rank_metrics(gf, pf, [r["subject_id"] for r in gallery], [r["subject_id"] for r in probes], [int(r["distance"]) for r in probes], temperature)
    return metrics, gallery, probes, gf, pf, order, scores


def failure_cases(prepared, output, gallery, probes, order, scores):
    output.mkdir(parents=True, exist_ok=True)
    for previous in output.glob("*.png"):
        previous.unlink()
    selected = []
    for distance in DISTANCES:
        selected.extend([i for i, r in enumerate(probes) if int(r["distance"]) == distance and gallery[order[i, 0]]["subject_id"] != r["subject_id"]][:3])
    gallery_index = {r["subject_id"]: i for i, r in enumerate(gallery)}
    rows = []
    for i in selected:
        target, predicted = gallery_index[probes[i]["subject_id"]], int(order[i, 0])
        panel, name = Image.new("RGB", (720, 280), "white"), Path(probes[i]["path"]).stem + ".png"
        draw = ImageDraw.Draw(panel)
        for j, (record, label) in enumerate(((probes[i], "probe"), (gallery[target], "true gallery"), (gallery[predicted], "predicted gallery"))):
            with Image.open(image_path(prepared, record["path"])) as image:
                panel.paste(image.convert("RGB").resize((240, 240)), (j*240, 40))
            draw.text((j*240+5, 5), f"{label}: {record['subject_id']}", fill="black")
        draw.text((5, 23), f"{DISTANCES[int(probes[i]['distance'])]} m; true={scores[i,target]:.5f}; predicted={scores[i,predicted]:.5f}", fill="black")
        panel.save(output / name)
        rows.append({"probe": probes[i]["path"], "true_id": probes[i]["subject_id"], "predicted_id": gallery[predicted]["subject_id"],
                     "distance": probes[i]["distance"], "true_cosine": float(scores[i, target]), "predicted_cosine": float(scores[i, predicted]), "panel": name})
    write_csv(output / "index.csv", rows, ["probe", "true_id", "predicted_id", "distance", "true_cosine", "predicted_cosine", "panel"])


def evaluate(checkpoint, prepared, output, device, split="dev", batch_size=8, experiment=None, seed=None, resume=False, temperature=.1):
    if split not in ("dev", "test"):
        raise ValueError("Evaluate only dev or test")
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    seed_everything(0)
    checkpoint, output = Path(checkpoint), Path(output)
    data_id = preparation_identity(prepared)
    execution_id, runtime = execution_identity(device)
    identity = {"checkpoint_sha256": file_hash(checkpoint), "dataset_id": data_id, "source_id": source_identity(),
                "execution_id": execution_id, "batch_size": batch_size, "precision": "fp32", "split": split,
                "retrieval_temperature": temperature}
    previous_path = output / "metrics.json"
    if previous_path.exists():
        previous = read_json(previous_path)
        if not resume:
            raise FileExistsError(f"Evaluation exists: {output}; use --resume to reuse matching outputs")
        require_same(previous["identity"], identity, "Evaluation identity")
        if experiment is not None:
            require_same(previous["experiment"], experiment, "Experiment label")
        if seed is not None:
            require_same(previous["seed"], seed, "Seed label")
        for name, checksum in previous["artifacts"].items():
            require_same(file_hash(output / name), checksum, f"Saved evaluation artifact {name}")
        print(f"Reusing saved {split} evaluation: {output}", flush=True)
        return previous
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"Incomplete evaluation directory: {output}; use --resume or another output")
    model, payload = load_model(checkpoint, device)
    metadata = payload.get("metadata", {})
    if metadata.get("dataset_id"):
        require_same(metadata["dataset_id"], data_id, "Checkpoint preprocessing identity")
    experiment = experiment or metadata.get("stage", "zero_shot")
    if experiment == "warmup":
        raise ValueError("Stage 1 is a classifier handoff; evaluate the zero-shot or adapted backbone")
    if metadata.get("seed") is not None:
        if seed is not None:
            require_same(seed, metadata["seed"], "Checkpoint seed")
        seed = metadata["seed"]
    if experiment in ("partial", "full") and seed is None:
        raise ValueError("Adaptation evaluation needs a recorded or explicit seed")
    selected_epoch, training_parameters = metadata.get("epoch"), metadata.get("parameters")
    del payload
    model.requires_grad_(False)
    observer = RoutingObserver(model)
    try:
        metrics, gallery, probes, gf, pf, order, scores = measure(model, prepared, split, device, batch_size, observer, temperature)
    finally:
        observer.close()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "routing.json", observer.report())
    np.savez_compressed(output / "embeddings.npz", gallery=gf, probes=pf,
                        gallery_ids=np.array([r["subject_id"] for r in gallery]), probe_ids=np.array([r["subject_id"] for r in probes]),
                        gallery_paths=np.array([r["path"] for r in gallery]), probe_paths=np.array([r["path"] for r in probes]))
    predictions, index = [], {r["subject_id"]: i for i, r in enumerate(gallery)}
    for i, row in enumerate(probes):
        ids = [gallery[j]["subject_id"] for j in order[i, :5]]
        predictions.append({"path": row["path"], "subject_id": row["subject_id"], "camera": int(row["camera"]), "distance": int(row["distance"]),
                            "predicted_id": ids[0], "top5_ids": " ".join(ids), "top1_cosine": float(scores[i, order[i, 0]]),
                            "true_cosine": float(scores[i, index[row["subject_id"]]]), "correct_rank1": int(ids[0] == row["subject_id"]),
                            "correct_rank5": int(row["subject_id"] in ids)})
    write_csv(output / "predictions.csv", predictions)
    failure_cases(prepared, output / "failure_cases", gallery, probes, order, scores)
    artifacts = {name: file_hash(output / name) for name in ("embeddings.npz", "predictions.csv", "routing.json", "failure_cases/index.csv")}
    report = {"experiment": experiment, "seed": seed, "split": split, "selected_epoch": selected_epoch,
              "metrics": metrics, "gallery_images": len(gallery), "identity": identity, "environment": runtime,
              "parameters": parameter_counts(model), "training_parameters": training_parameters, "artifacts": artifacts}
    write_json(previous_path, report)
    print(f"{experiment} {split}: {metrics['overall']}", flush=True)
    return report


def benchmark(checkpoint, prepared, output, device, configuration, resume=False):
    import torch
    from backbones.swin_moe import Expert
    seed_everything(0)
    output, settings = Path(output), configuration["benchmark"]
    execution_id, runtime = execution_identity(device)
    identity = {"checkpoint_sha256": file_hash(checkpoint), "dataset_id": preparation_identity(prepared),
                "source_id": source_identity(), "execution_id": execution_id, "settings": settings}
    if output.exists():
        if not resume:
            raise FileExistsError(output)
        report = read_json(output)
        require_same(report["identity"], identity, "Benchmark identity")
        return report
    model, payload = load_model(checkpoint, device)
    del payload
    model.requires_grad_(False)
    rows = [r for role in ("gallery", "probe") for r in read_records(prepared, "dev", role) if int(r["subject_id"]) in settings["subjects"]]
    order = np.random.default_rng(0).permutation(len(rows)).tolist()
    rows = [rows[i] for i in order]
    images = [image_tensor(image_path(prepared, r["path"])).unsqueeze(0).to(device) for r in rows]
    timings = []
    with torch.inference_mode():
        for i in range(settings["warmup"]):
            torch.nn.functional.normalize(model(images[i % len(images)]).float(), dim=1)
        for i in range(settings["iterations"]):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            torch.nn.functional.normalize(model(images[i % len(images)]).float(), dim=1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start)*1000)
        sizes, active, handles = {}, set(), []
        for name, module in model.named_modules():
            if isinstance(module, Expert):
                sizes[name] = sum(p.numel() for p in module.parameters())
                handles.append(module.register_forward_pre_hook(lambda _m, _x, name=name: active.add(name)))
        counts = parameter_counts(model)
        shared, unions = counts["total_parameters"] - counts["expert_parameters"], []
        try:
            for image in images:
                active.clear()
                model(image)
                unions.append(shared + sum(sizes[name] for name in active))
        finally:
            for handle in handles:
                handle.remove()
    report = {"identity": identity, "environment": runtime, "batch_size": 1, "precision": "fp32", "tf32": False,
              "timing_scope": "device-resident forward plus embedding normalization; no routing hooks",
              "parameters": counts, "warmup_iterations": settings["warmup"], "measured_iterations": settings["iterations"],
              "latency_ms_mean": statistics.mean(timings), "latency_ms_sample_std": statistics.stdev(timings),
              "latency_ms_median": statistics.median(timings), "latency_ms_samples": timings,
              "input_paths": [r["path"] for r in rows], "timed_input_paths": [rows[i % len(rows)]["path"] for i in range(len(timings))],
              "image_active_parameter_union": {"min": min(unions), "max": max(unions), "mean": statistics.mean(unions)}}
    write_json(output, report)
    print(f"Mean batch-1 latency: {report['latency_ms_mean']:.3f} ms/image", flush=True)
    return report


def final_suite(results, prepared, device):
    """Reuse completed matching outputs; never train or select using Test."""
    results = Path(results)
    suite = read_json(results / "experiment.json")
    if not suite.get("ready_for_test"):
        raise ValueError("Complete train.py --stage all before the final Test suite")
    require_same(preparation_identity(prepared, suite["configuration"]), suite["dataset_id"], "Final data identity")
    require_same(source_identity(), suite["source_id"], "Final code identity")
    execution_id, _ = execution_identity(device)
    require_same(execution_id, suite["execution_id"], "Final execution environment")
    configuration_path = results / "configuration.json"
    write_json(configuration_path, suite["configuration"])
    for spec in suite["models"]:
        checkpoint = (results / spec["checkpoint"]).resolve()
        require_same(file_hash(checkpoint), spec["sha256"], f"Selected checkpoint {spec['name']}")
        if spec["kind"] in ("partial", "full"):
            from common import checkpoint_state
            payload, _ = checkpoint_state(checkpoint)
            require_same(payload["metadata"]["epoch"], spec["selected_epoch"], "Selected epoch")
            require_same(payload["metadata"]["seed"], spec["seed"], "Selected seed")
            del payload
        previous = read_json(results / "dev" / spec["name"] / "metrics.json")
        require_same(previous["identity"]["checkpoint_sha256"], spec["sha256"], "Dev-selected checkpoint")
        args = ["--checkpoint", checkpoint, "--prepared", prepared, "--output", results / "test" / spec["name"],
                "--split", "test", "--experiment", spec["kind"], "--config", configuration_path, "--device", str(device), "--resume"]
        if spec["seed"] is not None:
            args += ["--seed", spec["seed"]]
        run_script("evaluate.py", args)
    return generate_report(results, split="test")


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |"] + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def training_plot(path, title, lines, ylabel):
    """Write a portable SVG directly from logged numeric values."""
    points = [(float(x), float(y)) for _, values in lines for x, y in values if np.isfinite(y)]
    if not points:
        return
    xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
    ymin, ymax = min(y for _, y in points), max(y for _, y in points)
    if ymin == ymax:
        ymin, ymax = ymin-.5, ymax+.5
    padding = (ymax-ymin)*.08
    ymin, ymax = ymin-padding, ymax+padding
    xmap = lambda x: 70 + (x-xmin)/max(1, xmax-xmin)*600
    ymap = lambda y: 305 - (y-ymin)/(ymax-ymin)*230
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="370" viewBox="0 0 900 370" role="img"><title>{html.escape(title)}</title>',
                '<rect width="900" height="370" fill="white"/>', f'<text x="70" y="30" font-family="sans-serif" font-size="19">{html.escape(title)}</text>']
    for i in range(5):
        value = ymin + (ymax-ymin)*i/4
        y = ymap(value)
        elements += [f'<path d="M70 {y:.2f}H670" stroke="#ddd"/>', f'<text x="62" y="{y+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.3g}</text>']
    for x in sorted({xmin, xmax, (xmin+xmax)//2}):
        elements.append(f'<text x="{xmap(x):.2f}" y="325" text-anchor="middle" font-family="sans-serif" font-size="12">{x:g}</text>')
    colors = ["#163d60", "#157c84", "#b86419", "#7658a4", "#a03749", "#464646"]
    for i, (label, values) in enumerate(lines):
        coords = " ".join(f"{xmap(x):.2f},{ymap(y):.2f}" for x, y in values if np.isfinite(y))
        color = colors[i % len(colors)]
        elements += [f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>',
                     f'<text x="700" y="{80+i*20}" fill="{color}" font-family="sans-serif" font-size="12">{html.escape(label)}</text>']
        elements += [f'<circle cx="{xmap(x):.2f}" cy="{ymap(y):.2f}" r="3" fill="{color}"/>' for x, y in values if np.isfinite(y)]
    elements += ['<path d="M70 75V305H670" fill="none" stroke="black"/>', '<text x="360" y="351" font-family="sans-serif" font-size="12">Epoch</text>',
                 f'<text x="16" y="190" transform="rotate(-90 16 190)" text-anchor="middle" font-family="sans-serif" font-size="12">{html.escape(ylabel)}</text>', '</svg>']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements), encoding="utf-8")


def history_snapshot(path):
    """Read flushed epochs, ignoring an in-progress final CSV line."""
    text = Path(path).read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text = text.rsplit("\n", 1)[0] + "\n" if "\n" in text else ""
    rows = list(csv.DictReader(io.StringIO(text)))
    previous = 0
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Incomplete CSV row in {path}")
        epoch = int(row["epoch"])
        if epoch <= previous:
            raise ValueError(f"Epochs must increase in {path}")
        previous = epoch
    return rows


def generate_curves(results, output=None):
    """Plot existing logs, including unfinished or pre-validation-loss runs."""
    results, output = Path(results), Path(output) if output is not None else Path(results)
    fields = [("loss", "Training total loss"), ("identity_loss", "Training CosFace loss"),
              ("aux_loss", "Training router auxiliary loss"), ("world_accuracy_percent", "World classifier accuracy percent"),
              ("dev_retrieval_loss", "Dev validation retrieval loss"), ("dev_rank1_percent", "Dev validation Rank-1 percent"),
              ("dev_rank5_percent", "Dev validation Rank-5 percent"), ("lr_last", "Learning rate at epoch end")]
    plots, histories = [], []
    for stage in ("warmup", "partial", "full"):
        series = []
        for log in sorted((results / "runs" / stage).glob("seed_*/training.csv")):
            seed, rows = int(log.parent.name.removeprefix("seed_")), history_snapshot(log)
            if rows:
                series.append((seed, rows))
                histories.append((stage, seed, len(rows), rows[-1]["epoch"], all(r.get("dev_retrieval_loss") not in (None, "") for r in rows)))
        for field, label in fields:
            curves = []
            for seed, rows in series:
                points = [(int(r["epoch"]), float(r[field])) for r in rows if r.get(field) not in (None, "")]
                if any(not np.isfinite(value) for _, value in points):
                    raise ValueError(f"Nonfinite {field} in {stage}, seed {seed}")
                if points:
                    curves.append((f"seed {seed}", points))
            if curves and not (stage == "warmup" and field == "aux_loss"):
                relative = Path("plots") / f"{stage}_{field}.svg"
                training_plot(output / relative, f"{stage}: {label}", curves, label)
                plots.append({"title": f"{stage}: {label}", "path": relative.as_posix(), "stage": stage, "field": field})
    if not plots:
        raise FileNotFoundError(f"No completed epochs found under {results / 'runs'}; retry after the first epoch is saved")
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Training and validation curves</title>',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<style>body{font-family:system-ui,sans-serif;max-width:1040px;margin:32px auto;padding:0 20px;color:#163d60}img{max-width:100%;height:auto}table{border-collapse:collapse}th,td{border:1px solid #ccd3da;padding:6px 12px}p{line-height:1.5}</style>',
             '<h1>Training and validation curves</h1><p>A snapshot of completed epochs. Rerun the plotting command and refresh this page for updates. No checkpoint or Test inference is used.</p>',
             '<p>Training losses and accuracy use the World CosFace classifier. Validation uses Development gallery–probe retrieval. These losses have different definitions; their numerical gap is not an ordinary training–validation generalization gap. Rank-1 selects checkpoints; retrieval loss is diagnostic only.</p>',
             '<p>Stage 1 freezes the embedding model: new logs repeat one measured Dev result throughout warm-up. Older logs may have no warm-up validation or retrieval loss. Missing measurements are omitted, never filled with zero.</p>',
             '<table><tr><th>Stage</th><th>Seed</th><th>Rows</th><th>Last epoch</th><th>Dev loss logged for every row</th></tr>']
    parts += ['<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in (*row[:4], "yes" if row[4] else "no"))+'</tr>' for row in histories]
    parts.append('</table>')
    parts += [f'<h2>{html.escape(plot["title"])}</h2><img src="{plot["path"]}" alt="{html.escape(plot["title"])}">' for plot in plots]
    parts.append('</html>')
    output.mkdir(parents=True, exist_ok=True)
    (output / "curves.html").write_text("\n".join(parts), encoding="utf-8")
    print(f"Curves: {output / 'curves.html'}", flush=True)
    return plots


def routing_plot(path, title, layers):
    """Plot the last router of each stage; values are selection probabilities."""
    chosen = {}
    for name, values in layers.items():
        if name.startswith("layers.") and "spatial_selection_probability" in values:
            stage, block = int(name.split(".")[1]), int(name.split(".")[3])
            if stage not in chosen or block > chosen[stage][0]:
                chosen[stage] = (block, values)
    if not chosen:
        return False
    height = 85+len(chosen)*220
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" viewBox="0 0 760 {height}" role="img"><title>{html.escape(title)}</title>',
                f'<rect width="760" height="{height}" fill="white"/>',
                f'<text x="20" y="25" font-family="sans-serif" font-size="18">{html.escape(title)}</text>',
                '<text x="20" y="46" font-family="sans-serif" font-size="12">Selection probability: white = 0, dark blue = 1. Two experts are selected per token.</text>']
    for row, (stage, (block, values)) in enumerate(sorted(chosen.items())):
        probability = np.asarray(values["spatial_selection_probability"])
        grid = int(np.sqrt(len(probability)))
        if grid*grid != len(probability) or probability.shape[1] != 3:
            raise ValueError("Routing maps require square token grids and three experts")
        top, cell = 78+row*220, 170/grid
        elements.append(f'<text x="20" y="{top-10}" font-family="sans-serif" font-size="12">Stage {stage+1}, block {block+1}, {grid} by {grid} tokens</text>')
        for expert in range(3):
            left = 25+expert*245
            for token, value in enumerate(probability[:, expert]):
                color = tuple(round(255*(1-value)+c*value) for c in (22, 61, 96))
                fill = '#%02x%02x%02x' % color
                elements.append(f'<rect x="{left+(token%grid)*cell:.2f}" y="{top+(token//grid)*cell:.2f}" width="{cell:.2f}" height="{cell:.2f}" fill="{fill}"/>')
            elements.append(f'<text x="{left}" y="{top+188}" font-family="sans-serif" font-size="12">Expert {expert+1}</text>')
    elements.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements), encoding="utf-8")
    return True


def generate_report(results, split=None):
    results = Path(results)
    suite = read_json(results / "experiment.json")
    if not suite.get("ready_for_test") or not suite.get("models"):
        raise ValueError("Complete the Development sequence before generating a suite report")
    split = split or ("test" if all((results / "test" / s["name"] / "metrics.json").is_file() for s in suite["models"]) else "dev")
    records = [(s, read_json(results / split / s["name"] / "metrics.json")) for s in suite["models"]]
    for spec, report in records:
        require_same(report["identity"]["checkpoint_sha256"], spec["sha256"], "Report checkpoint identity")
        require_same(report["identity"]["dataset_id"], suite["dataset_id"], "Report data identity")
        require_same(report["split"], split, "Report split")
    lines = [f"# FaceMoE on SCface\n\n{split.upper()} results", "",
             "World 001–043 trains the model; Development 044–087 selects checkpoints; Test 088–130 supplies the final comparison.", "",
             "Four-landmark similarity alignment, one Pillow warp to 120 × 120, RGB normalization to [-1,1]. Training uses horizontal flips; inference does not.", "",
             "Exact input and checkpoint identities are recorded in [experiment.json](experiment.json).", "",
             "## Recognition", "", "Accuracies are percentages. Across-seed SD and changes are percentage points.", ""]
    grouped = {}
    for _, report in records:
        grouped.setdefault(report["experiment"], []).append(report)
    table, summaries = [], {}
    for kind, reports in grouped.items():
        if kind in ("partial", "full"):
            require_same(sorted(r["seed"] for r in reports), sorted(suite["configuration"]["seeds"]), "Report seed set")
            summary = seed_summary(reports)
            summaries[kind] = summary
        for group in ("overall", "distance_1", "distance_2", "distance_3"):
            label = "overall" if group == "overall" else f"{DISTANCES[int(group[-1])]} m"
            for report in reports:
                m = report["metrics"][group]
                table.append([kind, "fixed" if report["seed"] is None else report["seed"], label, m["probes"], f"{m['rank1_percent']:.3f}", f"{m['rank5_percent']:.3f}"])
            if kind in summaries:
                m = summaries[kind][group]
                fmt = lambda metric: f"{m[metric]['mean']:.3f} ± {m[metric]['sample_std']:.3f}" if m[metric]["sample_std"] is not None else f"{m[metric]['mean']:.3f} (one seed)"
                table.append([kind, "mean ± sample SD", label, m["probes"], fmt("rank1_percent"), fmt("rank5_percent")])
    lines += [markdown_table(["Model", "Seed", "Distance", "Probes", "Rank-1", "Rank-5"], table), ""]
    if "partial" in summaries:
        baseline = grouped["zero_shot"][0]["metrics"]["overall"]["rank1_percent"]
        change = summaries["partial"]["overall"]["rank1_percent"]["mean"] - baseline
        lines += [f"Partial adaptation changes overall Rank-1 by {change:+.3f} percentage points relative to the fixed TinyFace baseline.", ""]
    selection, efficiency, failures = [], [], []
    for spec, report in records:
        selection.append([spec["name"], spec.get("selected_epoch", "—"), f"{read_json(results / 'dev' / spec['name'] / 'metrics.json')['metrics']['overall']['rank1_percent']:.3f}"])
        timing = read_json(results / "benchmarks" / f"{spec['name']}.json")
        require_same(timing["identity"]["checkpoint_sha256"], spec["sha256"], "Report benchmark checkpoint")
        trainable = (report.get("training_parameters") or {}).get("trainable_backbone_parameters", 0)
        efficiency.append([spec["name"], timing["parameters"]["total_parameters"], trainable, timing["parameters"]["effective_active_parameters_per_token"],
                           timing["image_active_parameter_union"]["mean"], f"{timing['latency_ms_mean']:.3f}"])
        with (results / split / spec["name"] / "predictions.csv").open(newline="", encoding="utf-8") as handle:
            errors = [r for r in csv.DictReader(handle) if r["correct_rank1"] == "0"]
        failures.append([spec["name"], len(errors), *[sum(int(r["distance"]) == d for r in errors) for d in DISTANCES]])
    lines += ["## Development selection", "", markdown_table(["Model", "Selected epoch", "Dev Rank-1"], selection), "",
              "Selection uses overall Dev Rank-1, earliest exact tie. Stage 1 is a classifier handoff, not a standalone recognition model.", "",
              "## Efficiency", "", markdown_table(["Model", "Total parameters", "Training backbone parameters", "Effective active per token", "Mean image union", "Mean ms/image"], efficiency), "",
              "Latency is batch-1 FP32 device-resident forward plus embedding normalization, with CUDA synchronization. I/O, alignment, transfer, gallery search and routing hooks are excluded. Exact inputs and timing samples are saved.", "",
              "## Failure cases", "", markdown_table(["Model", "Rank-1 errors", "4.2 m", "2.6 m", "1.0 m"], failures), "",
              "Each evaluation saves the first three errors per distance as labeled probe / true gallery / predicted gallery panels.", ""]
    for spec, _ in records:
        index = results / split / spec["name"] / "failure_cases/index.csv"
        if index.is_file():
            with index.open(newline="", encoding="utf-8") as handle:
                cases = list(csv.DictReader(handle))
            if cases:
                panel = index.parent / cases[0]["panel"]
                if panel.is_file():
                    lines += [f"![{spec['name']} failure]({panel.relative_to(results).as_posix()})", ""]
                else:
                    lines += [f"[{spec['name']} representative errors]({index.relative_to(results).as_posix()})", ""]
    routing = []
    reference = read_json(results / split / "zero_shot" / "routing.json")
    for spec, report in records:
        if spec["kind"] not in ("partial", "full"):
            continue
        actual = read_json(results / split / spec["name"] / "routing.json")
        for group in ("gallery", "distance_1", "distance_2", "distance_3"):
            names = sorted(set(reference.get(group, {})) & set(actual.get(group, {})))
            if names:
                tv = [np.abs(np.asarray(reference[group][name]["assignment_fraction"]) - np.asarray(actual[group][name]["assignment_fraction"])).sum()/2 for name in names]
                routing.append([spec["name"], group, len(names), f"{np.mean(tv):.6f}"])
    lines += ["## Routing", "", markdown_table(["Model", "Group", "Router layers", "Mean total variation from baseline"], routing), "",
              "Counts describe redistribution of selected token assignments. They do not establish expert semantics or a causal explanation for recognition gains. Spatial maps show selection probabilities at the last router of each stage.", ""]
    for spec, _ in records:
        values = read_json(results / split / spec["name"] / "routing.json")
        for group, layers in values.items():
            path = results / "plots" / f"routing_{split}_{spec['name']}_{group}.svg"
            if routing_plot(path, f"{spec['name']}: {group}", layers):
                lines += [f"![{spec['name']} {group} routing](plots/{path.name})", ""]
    lines += ["## Training curves", ""]
    lines += ["World CosFace losses and Dev gallery-retrieval loss have different definitions and scales; compare their trends separately. Validation loss uses the recorded fixed temperature, without a CosFace margin. Rank-1 remains the selection metric.", ""]
    for plot in generate_curves(results):
        lines += [f"![{plot['title']}]({plot['path']})", ""]
    lines += ["## Configuration and environment", "", "```json", json.dumps(suite["configuration"], indent=2), "```", "",
              "```json", json.dumps(records[0][1]["environment"], indent=2), "```", "",
              "## Limits", "", "The default partial mask trains about 89.26% of backbone parameters. Frozen BatchNorm statistics and trainable normalization affine weights are separate choices. Seed SD describes optimization variation on the same subjects. SCface gains alone do not measure retained source-domain accuracy.", "",
              "Use a fresh holdout for settings chosen after inspecting Test.", ""]
    output = results / ("report.md" if split == "test" else "report_dev.md")
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--final", action="store_true", help="Evaluate the frozen experiment suite once per model")
    actions.add_argument("--report", action="store_true", help="Read saved results; no model inference")
    actions.add_argument("--curves", action="store_true", help="Plot saved epoch logs, even while training is unfinished; no Torch required")
    actions.add_argument("--benchmark", action="store_true", help="Benchmark one checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/tinyface/model.pt"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results/primary"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--experiment")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    def run():
        if args.curves:
            generate_curves(args.results, args.output)
            return
        if args.report:
            generate_report(args.results)
            return
        device, config = device_from(args.device), config_read(args.config)
        if args.final:
            final_suite(args.results, args.prepared, device)
        elif args.benchmark:
            benchmark(args.checkpoint, args.prepared, args.output or args.results / "benchmarks/manual.json", device, config, args.resume)
        else:
            evaluate(args.checkpoint, args.prepared, args.output or args.results / args.split / "manual", device, args.split,
                     args.batch_size if args.batch_size is not None else config["evaluation"]["batch_size"], args.experiment, args.seed, args.resume,
                     temperature=config["validation"]["retrieval_temperature"])
    cli_error(parser, run)


if __name__ == "__main__":
    main()

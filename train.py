"""Classifier warm-up, partial/full adaptation, or the complete experiment."""

import argparse
import csv
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from backbones import ARCHITECTURE
from backbones.swin_moe import MoEMlp
from common import (checkpoint_state, cli_error, config_read, cuda_memory, device_from, digest,
                    execution_identity, file_hash, load_model, parameter_counts,
                    memory_capacity, memory_floor, preparation_identity, read_json,
                    release_device_memory, require_same, run_script, save_checkpoint,
                    seed_everything, source_identity, state_fingerprint,
                    world_imagefolder, write_csv, write_json)
from evaluate import final_suite, generate_report, measure

NORMALIZATIONS = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)
TRAIN_FIELDS = ["epoch", "loss", "identity_loss", "aux_loss", "world_accuracy_percent", "lr_first", "lr_last",
                "dev_rank1_percent", "dev_rank5_percent", "dev_retrieval_loss", "successful_updates", "skipped_updates"]
LEGACY_WARMUP_SOURCES = {
    "f339742dba16da2061e0b36ff737b3bc6ad28723cfa62b24ac085f1102d565dd",
    "270f3dbfe57146c2ccbf44c8dcf3f4043d5e143b16467d886f5a1672306bd047",
}


class CosFace(nn.Module):
    def __init__(self, classes, scale=64., margin=.4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(classes, 512))
        nn.init.normal_(self.weight, std=.01)
        self.scale, self.margin = scale, margin

    def forward(self, features, labels):
        with torch.autocast(device_type=features.device.type, enabled=False):
            cosine = F.linear(F.normalize(features.float(), dim=1), F.normalize(self.weight.float(), dim=1)).clamp(-1, 1)
            target = F.one_hot(labels, num_classes=len(self.weight)).to(cosine.dtype)
            loss = F.cross_entropy((cosine-target*self.margin)*self.scale, labels)
        return loss, cosine.detach().argmax(dim=1)


def apply_policy(model, stage, scope="all_moe"):
    model.requires_grad_(False)
    if stage == "warmup":
        return
    if stage == "full":
        model.requires_grad_(True)
    elif stage == "partial":
        model.layers[-1].requires_grad_(True)
        model.norm.requires_grad_(True)
        model.feature_layer.requires_grad_(True)
        if scope == "all_moe":
            for module in model.modules():
                if isinstance(module, (MoEMlp,) + NORMALIZATIONS):
                    module.requires_grad_(True)
    else:
        raise ValueError(f"Unknown stage: {stage}")


def training_modes(model, stage, freeze_statistics=True):
    model.eval()
    if stage == "warmup":
        return
    if stage == "full":
        model.train()
    else:
        model.layers[-1].train()
        model.feature_layer.train()
        for module in model.modules():
            if isinstance(module, MoEMlp) and any(p.requires_grad for p in module.parameters()):
                module.train()
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.train(not freeze_statistics)


def activation_policy(model, stage, enabled):
    for layer in model.layers:
        layer.use_checkpoint = enabled and stage != "warmup"


def optimizer_groups(model, classifier, config):
    decay, no_decay = [], []
    for name, parameter in list(model.named_parameters()) + list(classifier.named_parameters(prefix="classifier")):
        if parameter.requires_grad:
            excluded = parameter.ndim < 2 or name.endswith("bias") or "absolute_pos_embed" in name or "relative_position_bias_table" in name
            (no_decay if excluded else decay).append(parameter)
    return [{"params": decay, "weight_decay": config["weight_decay"]}, {"params": no_decay, "weight_decay": 0.}]


def lr_factor(attempt, warmup_steps, total_steps, power=1.):
    if not 0 <= attempt < total_steps or not 0 <= warmup_steps < total_steps or power <= 0:
        raise ValueError("Invalid learning-rate schedule")
    if attempt < warmup_steps:
        return (attempt+1)/warmup_steps
    denominator = total_steps-warmup_steps-1
    return 1. if denominator == 0 else max(0., (total_steps-1-attempt)/denominator)**power


def rng_state(generator):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": generator.get_state(), "numpy": [name, keys.tolist(), pos, has_gauss, cached]}


def restore_rng(state, generator):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))


def train_epoch(model, classifier, loader, optimizer, scaler, config, stage, epoch, device):
    training_modes(model, stage, config["freeze_batchnorm_statistics"])
    classifier.train()
    sums, correct, count, successful, skipped, first_lr = [0., 0., 0.], 0, 0, 0, 0, None
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    for batch, (images, labels) in enumerate(loader):
        attempt = epoch*len(loader)+batch
        lr = config["lr"]*lr_factor(attempt, config["warmup_epochs"]*len(loader), config["epochs"]*len(loader), config["poly_power"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        first_lr = lr if first_lr is None else first_lr
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(stage != "warmup"), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=config["amp"]):
            features = model(images)
        identity_loss, predictions = classifier(features, labels)
        aux_loss = model.aux_loss.float() if stage != "warmup" else identity_loss.new_zeros(())
        loss = identity_loss + config["aux_multiplier"]*aux_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss: epoch {epoch+1}, batch {batch+1}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, config["clip_grad_norm"])
        if not config["amp"] and not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite FP32 gradient norm")
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            skipped += 1
        else:
            successful += 1
        for i, value in enumerate((loss, identity_loss, aux_loss)):
            sums[i] += float(value.detach())*len(labels)
        correct += int((predictions == labels).sum())
        count += len(labels)
    optimizer.zero_grad(set_to_none=True)
    return {"epoch": epoch+1, "loss": sums[0]/count, "identity_loss": sums[1]/count, "aux_loss": sums[2]/count,
            "world_accuracy_percent": 100*correct/count, "lr_first": first_lr, "lr_last": lr,
            "successful_updates": successful, "skipped_updates": skipped}


def probe_memory(stage, configuration, prepared, checkpoint, device):
    """Discarded LR-zero job with all AdamW moments already resident."""
    seed_everything(0)
    config = dict(configuration["training"], **configuration["stages"][stage])
    config["lr"] = 0.
    model, payload = load_model(checkpoint, device)
    del payload
    classifier = CosFace(43, config["cosface_scale"], config["cosface_margin"]).to(device)
    apply_policy(model, stage, config["partial_scope"])
    activation_policy(model, stage, config["activation_checkpointing"])
    optimizer = torch.optim.AdamW(optimizer_groups(model, classifier, config), lr=0.,
                                 betas=tuple(config["betas"]), eps=config["eps"], foreach=config["adamw_foreach"])
    # A first backward pass alone misses the subsequent peak with Adam state.
    # Allocate state for every trainable expert, even if this probe routes none
    # of its tokens there. LR zero leaves the profiling clone's weights fixed.
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    dataset = world_imagefolder(prepared, config["horizontal_flip_probability"])
    count = config["batch_size"]*configuration["memory"]["probe_batches"]
    validation_count = min(configuration["evaluation"]["batch_size"], 660)
    if max(count, validation_count) > len(dataset):
        raise ValueError("Memory probe configuration exceeds the World dataset size")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:max(count, validation_count)].tolist()
    loader = DataLoader(torch.utils.data.Subset(dataset, indices[:count]), batch_size=config["batch_size"], num_workers=0)
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"], **config["grad_scaler"])
    row = train_epoch(model, classifier, loader, optimizer, scaler, config, stage, 0, device)
    # Also exercise the FP32 validation batch with the optimizer still alive.
    model.eval()
    validation_images = torch.stack([dataset[i][0] for i in indices[:validation_count]]).to(device)
    with torch.inference_mode():
        model(validation_images)
    torch.cuda.synchronize(device)
    return {"memory": cuda_memory(device), "world_indices": indices,
            "optimizer_state_parameters": len(optimizer.state), "amp_skipped_updates": row["skipped_updates"]}


def preflight(configuration, prepared, checkpoint, output, device, stages, estimate_only=False, budget_gib=None):
    from backbones import get_model
    data_id = preparation_identity(prepared, configuration) if not estimate_only else None
    report = {"configuration": configuration, "source_id": source_identity(), "dataset_id": data_id,
              "checkpoint_sha256": file_hash(checkpoint) if not estimate_only else None,
              "environment": execution_identity(device)[1], "estimate_only": estimate_only,
              "scope": "FP32 weights/gradients/AdamW moments; probe includes zero-LR state initialization, World backward passes and FP32 validation-batch forward",
              "stages": {}, "passed": False}
    for stage in stages:
        with torch.device("meta"):
            model = get_model()
        apply_policy(model, stage, configuration["training"]["partial_scope"])
        counts = parameter_counts(model)
        floor = memory_floor(counts["total_parameters"], counts["trainable_backbone_parameters"])
        del model
        release_device_memory()
        before = cuda_memory(device)
        available = budget_gib if budget_gib is not None else before["free_gib"] if before else None
        status = memory_capacity(floor["persistent_floor_gib"], available, configuration["memory"]["headroom_gib"]) if available is not None else "unknown_capacity"
        row = {"parameters": counts, **floor, "before": before, "available_gib": available, "capacity": status}
        report["stages"][stage] = row
        print(f"Memory {stage}: persistent floor {floor['persistent_floor_gib']:.2f} GiB; available {available}; {status}", flush=True)
        write_json(output, report)
        if estimate_only:
            continue
        if device.type != "cuda":
            raise ValueError("Measured preflight requires CUDA; use --estimate-only for static estimates")
        if status == "insufficient":
            raise RuntimeError(f"{stage}: weights, gradients and AdamW moments plus reserved headroom exceed free VRAM before activations. See {output} and README.md; a smaller batch cannot remove this floor.")
        torch.cuda.reset_peak_memory_stats(device)
        try:
            row["probe"] = probe_memory(stage, configuration, prepared, checkpoint, device)
        except RuntimeError as exc:
            row.update(error=str(exc), failure_memory=cuda_memory(device))
            write_json(output, report)
            raise
        release_device_memory()
        row["after_cleanup"] = cuda_memory(device)
        # Peak reserve includes fragmentation; leave a declared safety margin.
        peak_extra = row["probe"]["memory"]["peak_reserved_gib"]-before["reserved_gib"]
        row["remaining_headroom_gib"] = before["free_gib"]-peak_extra
        print(f"Memory {stage}: peak allocated {row['probe']['memory']['peak_allocated_gib']:.2f} GiB, remaining headroom {row['remaining_headroom_gib']:.2f} GiB", flush=True)
        if row["remaining_headroom_gib"] < configuration["memory"]["headroom_gib"]:
            write_json(output, report)
            raise RuntimeError(f"{stage}: probe completed with less than the configured VRAM headroom. See {output}; close other GPU jobs or use a larger GPU.")
    report["passed"] = not estimate_only
    report["note"] = "A short measured probe reduces late failures but cannot guarantee the peak for every routed batch. Static estimates are never a fit guarantee."
    write_json(output, report)
    return output


def train(stage, configuration, prepared, initialization, results, weights, seed, device, resume=False):
    config = dict(configuration["training"], **configuration["stages"][stage])
    if config["amp"] and device.type != "cuda":
        raise ValueError("The specified AMP stage requires CUDA. Use a separate config with amp=false for CPU diagnostics.")
    release_device_memory()
    memory_before = cuda_memory(device)
    seed_everything(seed)
    data_id = preparation_identity(prepared, configuration)
    dataset = world_imagefolder(prepared, config["horizontal_flip_probability"])
    if stage != "warmup" and not config["freeze_batchnorm_statistics"] and len(dataset) % config["batch_size"] == 1:
        raise ValueError("Updating BatchNorm statistics requires a final batch larger than one")
    initialization, results, weights = Path(initialization).resolve(), Path(results), Path(weights)
    execution_id, runtime = execution_identity(device)
    context = {"stage": stage, "seed": seed, "dataset_id": data_id, "source_id": source_identity(),
               "execution_id": execution_id, "configuration_sha256": digest(configuration),
               "source_checkpoint_sha256": file_hash(initialization), "class_to_idx": dataset.class_to_idx}
    config_path, last = results / "config.json", weights / "last.pt"
    target = weights / ("warmup.pt" if stage == "warmup" else "best.pt")
    previous_run = {}
    if config_path.exists():
        if not resume:
            raise FileExistsError(f"Training results exist: {results}; use --resume or another output")
        previous_run = read_json(config_path)
        require_same(previous_run["context"], context, "Training context")
        if previous_run.get("complete"):
            require_same(file_hash(target), previous_run["selected_checkpoint_sha256"], "Completed training checkpoint")
            print(f"Reusing completed {stage}, seed {seed}", flush=True)
            return target
        if previous_run.get("completed_epoch", 0) > 0 and not last.exists():
            raise FileNotFoundError(f"Cannot resume without {last}")
    elif (results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir())):
        raise FileExistsError("Choose empty results and weights directories for a new training run")
    continuing = resume and last.is_file()
    model, payload = load_model(last if continuing else initialization, device)
    classifier = CosFace(len(dataset.classes), config["cosface_scale"], config["cosface_margin"]).to(device)
    previous = payload.get("metadata", {})
    if continuing:
        require_same(previous.get("context"), context, "Resumed checkpoint context")
    elif stage != "warmup":
        required = {"stage": "warmup", "epoch": configuration["stages"]["warmup"]["epochs"], "seed": seed,
                    "dataset_id": data_id, "class_to_idx": dataset.class_to_idx, "backbone_unchanged": True}
        for key, value in required.items():
            require_same(previous.get(key), value, f"Stage 1 handoff {key}")
        require_same(previous["context"]["configuration_sha256"], digest(configuration), "Stage 1 configuration")
        require_same(previous["context"]["source_id"], context["source_id"], "Stage 1 code")
        require_same(previous["backbone_fingerprint"], state_fingerprint(model), "Frozen Stage 1 backbone")
    if continuing or stage != "warmup":
        classifier.load_state_dict(payload["state_dict_softmax_fc"], strict=True)
    apply_policy(model, stage, config["partial_scope"])
    activation_policy(model, stage, config["activation_checkpointing"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, generator=generator,
                        num_workers=0, drop_last=False, pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(optimizer_groups(model, classifier, config), lr=config["lr"],
                                 betas=tuple(config["betas"]), eps=config["eps"], foreach=config["adamw_foreach"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"], **config["grad_scaler"])
    start_epoch, successful, skipped, best, best_epoch = 0, 0, 0, -1., None
    backbone_source = initialization
    original_fingerprint = state_fingerprint(model) if stage == "warmup" else None
    last_row = None
    if continuing:
        optimizer.load_state_dict(payload["state_optimizer"])
        scaler.load_state_dict(payload["state_amp"])
        start_epoch, best, best_epoch = previous["epoch"], payload["best_dev_rank1"], payload["best_epoch"]
        successful, skipped, last_row = payload["successful_updates"], payload["skipped_updates"], payload["log_row"]
        if stage == "warmup":
            backbone_source = (last.parent / payload["backbone_reference"]["path"]).resolve()
            original_fingerprint = previous["backbone_fingerprint"]
        restore_rng(payload["rng"], generator)
    del payload
    # Stage 1 leaves the embedding model unchanged: measure once and reuse.
    # Preserve training/augmentation RNG around this extra diagnostic pass.
    fixed_validation = None
    if stage == "warmup":
        diagnostic_rng = rng_state(generator)
        try:
            fixed_validation = measure(model, prepared, "dev", device, configuration["evaluation"]["batch_size"],
                                       temperature=configuration["validation"]["retrieval_temperature"])[0]["overall"]
        finally:
            restore_rng(diagnostic_rng, generator)
    results.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    parameters = parameter_counts(model)
    parameters["trainable_classifier_parameters"] = sum(p.numel() for p in classifier.parameters())
    run_info = {"context": context, "stage": stage, "seed": seed, "config": config, "architecture": ARCHITECTURE,
                "parameters": parameters, "environment": runtime, "memory_before_model": memory_before,
                "completed_epoch": start_epoch, "complete": False}
    if "peak_gpu_memory_gib" in previous_run:
        run_info["peak_gpu_memory_gib"] = previous_run["peak_gpu_memory_gib"]
    write_json(config_path, run_info)
    (results / "trainable_parameters.txt").write_text("\n".join([n for n, p in model.named_parameters() if p.requires_grad] + ["classifier."+n for n, p in classifier.named_parameters()]) + "\n")
    fields = TRAIN_FIELDS
    log = results / "training.csv"
    if continuing:
        existing = []
        if log.exists():
            with log.open(newline="", encoding="utf-8") as handle:
                existing = [r for r in csv.DictReader(handle) if int(r["epoch"]) <= start_epoch]
        if last_row and not any(int(r["epoch"]) == start_epoch for r in existing):
            existing.append(last_row)
        write_csv(log, existing, fields)
    with log.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        if handle.tell() == 0:
            writer.writeheader()
        for epoch in range(start_epoch, config["epochs"]):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            row = train_epoch(model, classifier, loader, optimizer, scaler, config, stage, epoch, device)
            successful += row["successful_updates"]
            skipped += row["skipped_updates"]
            validation = fixed_validation
            if validation is None:
                metrics, *_ = measure(model, prepared, "dev", device, configuration["evaluation"]["batch_size"],
                                      temperature=configuration["validation"]["retrieval_temperature"])
                validation = metrics["overall"]
            dev1, dev5 = validation["rank1_percent"], validation["rank5_percent"]
            row.update(dev_rank1_percent=dev1, dev_rank5_percent=dev5, dev_retrieval_loss=validation["retrieval_loss"],
                       successful_updates=successful, skipped_updates=skipped)
            improved = stage != "warmup" and dev1 > best
            if improved:
                best, best_epoch = dev1, epoch+1
            metadata = {"context": context, "stage": stage, "epoch": epoch+1, "seed": seed, "dataset_id": data_id,
                        "class_to_idx": dataset.class_to_idx, "config": config, "parameters": parameters,
                        "dev_rank1_percent": dev1, "dev_rank5_percent": dev5, "dev_retrieval_loss": validation["retrieval_loss"],
                        "validation": configuration["validation"], "best_epoch": best_epoch}
            compact = {"state_dict_softmax_fc": classifier.state_dict(), "metadata": metadata}
            if stage == "warmup":
                if epoch+1 == config["epochs"]:
                    require_same(state_fingerprint(model), original_fingerprint, "Stage 1 backbone parameters/buffers")
                metadata.update(backbone_fingerprint=original_fingerprint, backbone_unchanged=epoch+1 == config["epochs"])
                compact["backbone_reference"] = {"path": Path(os.path.relpath(backbone_source, weights)).as_posix(), "sha256": file_hash(backbone_source)}
            else:
                compact["state_dict_backbone"] = model.state_dict()
            if improved or (stage == "warmup" and epoch+1 == config["epochs"]):
                save_checkpoint(target, compact)
            resumable = dict(compact, state_optimizer=optimizer.state_dict(), state_amp=scaler.state_dict(), rng=rng_state(generator),
                             best_dev_rank1=best, best_epoch=best_epoch, successful_updates=successful, skipped_updates=skipped, log_row=row)
            save_checkpoint(last, resumable)
            writer.writerow(row)
            handle.flush()
            run_info.update(completed_epoch=epoch+1, best_epoch=best_epoch)
            if device.type == "cuda":
                run_info["peak_gpu_memory_gib"] = max(run_info.get("peak_gpu_memory_gib", 0), torch.cuda.max_memory_allocated(device)/2**30)
            write_json(config_path, run_info)
            print(f"{stage} seed {seed} epoch {epoch+1}/{config['epochs']}: identity={row['identity_loss']:.4f}, aux={row['aux_loss']:.4f}, "
                  f"Dev loss={validation['retrieval_loss']:.4f}, Rank-1={dev1:.3f}%, Rank-5={dev5:.3f}%", flush=True)
    run_info.update(complete=True, selected_checkpoint_sha256=file_hash(target))
    write_json(config_path, run_info)
    return target


def import_warmup(configuration, prepared, initialization, old_weights, old_results, results, weights, seed, device, baseline):
    """Reuse only a verified completed warm-up from the two prior releases."""
    old_checkpoint = Path(old_weights) / "warmup" / f"seed_{seed}" / "warmup.pt"
    old_folder = Path(old_results) / "runs/warmup" / f"seed_{seed}"
    destination = Path(weights) / "warmup" / f"seed_{seed}"
    folder = Path(results) / "runs/warmup" / f"seed_{seed}"
    if (folder / "config.json").exists() or not old_checkpoint.exists():
        return None
    old_run = read_json(old_folder / "config.json")
    if not old_run.get("complete"):
        print(f"Legacy warm-up seed {seed} is unfinished; training a fresh warm-up", flush=True)
        return None
    require_same(file_hash(old_checkpoint), old_run["selected_checkpoint_sha256"], "Legacy warm-up file")
    require_same(old_run["architecture"], ARCHITECTURE, "Legacy backbone architecture")
    context = old_run["context"]
    if context["source_id"] not in LEGACY_WARMUP_SOURCES:
        raise ValueError("Warm-up import accepts only the two supplied combined-repository releases; train a fresh warm-up for other source code")
    config = dict(configuration["training"], **configuration["stages"]["warmup"])
    for key, value in config.items():
        if key != "activation_checkpointing":  # Always disabled for frozen Stage 1.
            require_same(old_run["config"].get(key), value, f"Legacy warm-up setting {key}")
    dataset = world_imagefolder(prepared, config["horizontal_flip_probability"])
    data_id = preparation_identity(prepared, configuration)
    require_same(context["dataset_id"], data_id, "Legacy warm-up data")
    require_same(context["class_to_idx"], dataset.class_to_idx, "Legacy World labels")
    require_same(context["source_checkpoint_sha256"], file_hash(initialization), "Legacy TinyFace initialization")
    payload, state = checkpoint_state(old_checkpoint)
    metadata = payload["metadata"]
    for key, value in {"stage": "warmup", "epoch": config["epochs"], "seed": seed, "backbone_unchanged": True,
                       "context": context, "dataset_id": data_id, "class_to_idx": dataset.class_to_idx}.items():
        require_same(metadata.get(key), value, f"Legacy handoff {key}")
    _, source_state = checkpoint_state(initialization)
    fingerprint = state_fingerprint(source_state)
    require_same(state_fingerprint(state), fingerprint, "Legacy frozen backbone tensors")
    require_same(metadata["backbone_fingerprint"], fingerprint, "Legacy backbone fingerprint")
    classifier = payload["state_dict_softmax_fc"]
    if set(classifier) != {"weight"} or classifier["weight"].shape != (43, 512) or classifier["weight"].dtype != torch.float32 or not torch.isfinite(classifier["weight"]).all():
        raise ValueError("Imported warm-up needs a finite FP32 43-by-512 CosFace classifier")
    from evaluate import history_snapshot
    rows = history_snapshot(old_folder / "training.csv")
    names = (old_folder / "trainable_parameters.txt").read_text()
    require_same([int(r["epoch"]) for r in rows], list(range(1, config["epochs"]+1)), "Legacy warm-up epoch log")
    for row in rows:
        row.update(dev_rank1_percent=baseline["rank1_percent"], dev_rank5_percent=baseline["rank5_percent"], dev_retrieval_loss=baseline["retrieval_loss"])
    execution_id, runtime = execution_identity(device)
    new_context = {"stage": "warmup", "seed": seed, "dataset_id": data_id, "source_id": source_identity(),
                   "execution_id": execution_id, "configuration_sha256": digest(configuration),
                   "source_checkpoint_sha256": file_hash(initialization), "class_to_idx": dataset.class_to_idx}
    provenance = {"checkpoint": str(old_checkpoint.resolve()), "sha256": file_hash(old_checkpoint),
                  "context": context, "environment": old_run["environment"],
                  "validation": "Flat Dev metrics reuse this suite's measured zero-shot baseline after verifying identical frozen backbone tensors"}
    new_metadata = dict(metadata, context=new_context, config=config, parameters=old_run["parameters"], imported_warmup=provenance,
                        dev_rank1_percent=baseline["rank1_percent"], dev_rank5_percent=baseline["rank5_percent"],
                        dev_retrieval_loss=baseline["retrieval_loss"], validation=configuration["validation"])
    target = destination / "warmup.pt"
    save_checkpoint(target, {"state_dict_softmax_fc": classifier, "metadata": new_metadata,
                            "backbone_reference": {"path": Path(os.path.relpath(Path(initialization).resolve(), destination.resolve())).as_posix(), "sha256": file_hash(initialization)}})
    write_csv(folder / "training.csv", rows, TRAIN_FIELDS)
    (folder / "trainable_parameters.txt").write_text(names)
    write_json(folder / "config.json", {"context": new_context, "stage": "warmup", "seed": seed, "config": config,
               "architecture": ARCHITECTURE, "parameters": old_run["parameters"], "environment": runtime,
               "completed_epoch": config["epochs"], "complete": True, "selected_checkpoint_sha256": file_hash(target),
               "imported_warmup": provenance})
    print(f"Imported verified completed warm-up, seed {seed}: {target}", flush=True)
    return target


def run(configuration, prepared, checkpoint, results, weights, device, include_full=False, briar_checkpoint=None, resume=False, raw=None, evaluate_test=False, reuse_warmups=None, warmup_history=None):
    prepared, checkpoint, results, weights = Path(prepared), Path(checkpoint).resolve(), Path(results), Path(weights)
    if bool(reuse_warmups) != bool(warmup_history):
        raise ValueError("Use --reuse-warmups and --warmup-history together")
    if not prepared.exists():
        if raw is None:
            raise FileNotFoundError("Run preprocess.py first, or pass --raw to prepare the dataset")
        from preprocess import prepare
        prepare(raw, prepared, configuration)
    data_id = preparation_identity(prepared, configuration)
    if len(configuration["seeds"]) != 3:
        raise ValueError("The complete task requires exactly three adaptation seeds")
    if device.type != "cuda" and any(configuration["stages"][s]["amp"] for s in (["partial", "full"] if include_full else ["partial"])):
        raise ValueError("The configured experiment requires CUDA for AMP adaptation")
    execution_id, runtime = execution_identity(device)
    identity = {"configuration": configuration, "dataset_id": data_id, "source_id": source_identity(), "execution_id": execution_id,
                "include_full": include_full, "tinyface_sha256": file_hash(checkpoint),
                "briar_sha256": file_hash(briar_checkpoint) if briar_checkpoint else None,
                "reuse_warmups": str(Path(reuse_warmups).resolve()) if reuse_warmups else None,
                "warmup_history": str(Path(warmup_history).resolve()) if warmup_history else None}
    suite_path = results / "experiment.json"
    if suite_path.exists():
        if not resume:
            raise FileExistsError(f"Experiment exists: {results}; use --resume or a new directory")
        require_same(read_json(suite_path)["identity"], identity, "Complete experiment identity")
    elif (results.exists() and any(results.iterdir())) or (weights.exists() and any(weights.iterdir())):
        raise FileExistsError("A new experiment needs empty results and weights directories")
    results.mkdir(parents=True, exist_ok=True)
    suite = dict(identity, identity=identity, environment=runtime, models=[], ready_for_test=False)
    write_json(suite_path, suite)
    configuration_path = results / "configuration.json"
    write_json(configuration_path, configuration)
    # Each job owns its CUDA tensors. A completed child cannot retain a model,
    # optimizer cycle or allocator cache into the next seed/stage.
    process_args = ["--prepared", prepared, "--config", configuration_path, "--device", str(device)]
    check_args = ["--preflight", "--checkpoint", checkpoint, "--output", results / "memory_preflight.json", *process_args]
    if include_full:
        check_args.append("--include-full")
    run_script("train.py", check_args)
    require_same(read_json(results / "memory_preflight.json")["passed"], True, "Measured memory preflight")
    specs = []

    def add_model(kind, seed, selected):
        name = kind if seed is None else f"{kind}_seed_{seed}"
        spec = {"name": name, "kind": kind, "seed": seed, "checkpoint": Path(os.path.relpath(Path(selected).resolve(), results.resolve())).as_posix(), "sha256": file_hash(selected)}
        if kind in ("partial", "full"):
            payload, _ = checkpoint_state(selected)
            spec["selected_epoch"] = payload["metadata"]["epoch"]
            del payload
        evaluation_args = ["--checkpoint", selected, "--split", "dev", "--output", results / "dev" / name, "--experiment", kind, *process_args]
        if seed is not None:
            evaluation_args += ["--seed", seed]
        if resume:
            evaluation_args.append("--resume")
        run_script("evaluate.py", evaluation_args)
        specs.append(spec)
        suite["models"] = specs
        write_json(suite_path, suite)

    add_model("zero_shot", None, checkpoint)
    baseline = read_json(results / "dev/zero_shot/metrics.json")["metrics"]["overall"]

    def fit(stage, seed, initialization):
        if stage == "warmup" and reuse_warmups:
            imported = import_warmup(configuration, prepared, checkpoint, reuse_warmups, warmup_history, results, weights, seed, device, baseline)
            if imported is not None:
                return imported
        args = ["--stage", stage, "--seed", seed, "--checkpoint", initialization, "--results", results, "--weights", weights, *process_args]
        if resume:
            args.append("--resume")
        run_script("train.py", args)
        return weights / stage / f"seed_{seed}" / ("warmup.pt" if stage == "warmup" else "best.pt")

    for seed in configuration["seeds"]:
        warmup = fit("warmup", seed, checkpoint)
        partial = fit("partial", seed, warmup)
        add_model("partial", seed, partial)
        if include_full:
            full = fit("full", seed, warmup)
            add_model("full", seed, full)
    if briar_checkpoint:
        add_model("briar_zero_shot", None, briar_checkpoint)
    for spec in specs:
        args = ["--benchmark", "--checkpoint", (results / spec["checkpoint"]).resolve(), "--output", results / "benchmarks" / f"{spec['name']}.json", *process_args]
        if resume:
            args.append("--resume")
        run_script("evaluate.py", args)
    suite["ready_for_test"] = True
    write_json(suite_path, suite)
    generate_report(results, "dev")
    if evaluate_test:
        return final_suite(results, prepared, device)
    print(f"All Development selections are complete. Final action: python evaluate.py --final --results {results} --prepared {prepared}", flush=True)
    return suite_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["warmup", "partial", "full", "all"], default="all")
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--checkpoint", type=Path, help="TinyFace initialization or this seed's Stage 1 checkpoint")
    parser.add_argument("--results", type=Path, default=Path("results/primary"))
    parser.add_argument("--weights", type=Path, default=Path("weights/primary"))
    parser.add_argument("--seed", type=int, default=0, help="Individual stage only; all uses the configuration's seed list")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--raw", type=Path, help="Prepare missing data before the full process")
    parser.add_argument("--include-full", action="store_true")
    parser.add_argument("--briar-checkpoint", type=Path)
    parser.add_argument("--final-test", action="store_true", help="After all Dev choices, run the fixed final suite")
    parser.add_argument("--preflight", action="store_true", help="Check training memory without saving trained weights")
    parser.add_argument("--estimate-only", action="store_true", help="With --preflight, print parameter-memory floors without a GPU probe")
    parser.add_argument("--memory-budget-gib", type=float, help="Hypothetical available capacity; --preflight --estimate-only only")
    parser.add_argument("--output", type=Path, help="Preflight report, default results/memory_preflight.json")
    parser.add_argument("--reuse-warmups", type=Path, help="Previous combined repo's weights root, e.g. weights/primary")
    parser.add_argument("--warmup-history", type=Path, help="Matching previous results root, e.g. results/primary")
    args = parser.parse_args()

    def command():
        config, device = config_read(args.config), device_from(args.device)
        if (args.estimate_only or args.memory_budget_gib is not None or args.output) and not args.preflight:
            raise ValueError("--estimate-only, --memory-budget-gib and --output require --preflight")
        if args.memory_budget_gib is not None and (not args.estimate_only or not np.isfinite(args.memory_budget_gib) or args.memory_budget_gib <= 0):
            raise ValueError("A positive --memory-budget-gib is only for --preflight --estimate-only")
        if args.preflight:
            if args.resume or args.reuse_warmups or args.warmup_history or args.raw or args.final_test or args.briar_checkpoint:
                raise ValueError("Preflight does not resume/import experiments or evaluate Test")
            stages = ["warmup", "partial"] + (["full"] if args.include_full else []) if args.stage == "all" else [args.stage]
            preflight(config, args.prepared, args.checkpoint or Path("weights/tinyface/model.pt"),
                      args.output or Path("results/memory_preflight.json"), device, stages, args.estimate_only, args.memory_budget_gib)
            return
        if args.stage == "all":
            run(config, args.prepared, args.checkpoint or Path("weights/tinyface/model.pt"), args.results, args.weights,
                device, args.include_full, args.briar_checkpoint, args.resume, args.raw, args.final_test, args.reuse_warmups, args.warmup_history)
        else:
            if args.include_full or args.briar_checkpoint or args.final_test or args.raw or args.reuse_warmups or args.warmup_history:
                raise ValueError("Suite options require --stage all")
            checkpoint = args.checkpoint or (Path("weights/tinyface/model.pt") if args.stage == "warmup" else args.weights / "warmup" / f"seed_{args.seed}" / "warmup.pt")
            train(args.stage, config, args.prepared, checkpoint, args.results / "runs" / args.stage / f"seed_{args.seed}",
                  args.weights / args.stage / f"seed_{args.seed}", args.seed, device, args.resume)
    cli_error(parser, command)


if __name__ == "__main__":
    main()

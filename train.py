"""Train a World classifier, then partially fine-tune FaceMoE using Dev selection."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from configs import finetune, warmup
from evaluate import embed, load_model, rank_metrics
from preprocess import image_tensor, split_paths


def lr_factor(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return max(0.0, (total_steps - step) / (total_steps - warmup_steps))


def train_epoch(model, classifier, loader, optimizer, scheduler, config, stage, device):
    model.eval()
    classifier.train()
    if stage == "finetune":
        model.layers[-1].train()
        model.feature_layer.train()
        # Preserve pretrained BatchNorm statistics on this small dataset.
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm1d):
                layer.eval()
    loss_sum = correct = count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(stage == "finetune"):
            features = model(images)
        cosine = F.linear(F.normalize(features, dim=1), F.normalize(classifier.weight, dim=1))
        logits = cosine.clamp(-1, 1)
        logits[torch.arange(len(labels), device=device), labels] -= config["cosface_margin"]
        loss = F.cross_entropy(logits * config["cosface_scale"], labels)
        if stage == "finetune":
            loss = loss + model.aux_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_sum += loss.item() * len(labels)
        correct += (cosine.detach().argmax(dim=1) == labels).sum().item()
        count += len(labels)
    return loss_sum / count, correct / count * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["warmup", "finetune"], default="warmup")
    parser.add_argument("--data", type=Path, default=Path("data/aligned"))
    parser.add_argument("--checkpoint", type=Path, help="Defaults to TinyFace or this seed's warm-up checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = dict(warmup.config if args.stage == "warmup" else finetune.config)
    device = torch.device(args.device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    dataset = ImageFolder(args.data / "world", loader=image_tensor)
    if dataset.classes != [f"{s:03d}" for s in range(1, 44)] or len(dataset) != 688:
        raise ValueError("World must contain identities 001-043 with 16 prepared images each; run preprocess.py.")
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    checkpoint = args.checkpoint or (
        args.weights / "model.pt" if args.stage == "warmup"
        else args.weights / "warmup" / f"seed_{args.seed}" / "checkpoint.pt"
    )
    model, state = load_model(checkpoint, device)
    model.requires_grad_(False)
    classifier = torch.nn.Linear(512, len(dataset.classes), bias=False).to(device)
    if args.stage == "finetune":
        previous = state.get("config", {})
        if previous.get("seed") != args.seed or previous.get("class_to_idx") != dataset.class_to_idx:
            raise ValueError("Fine-tuning requires this seed's World classifier warm-up checkpoint.")
        classifier.load_state_dict(state["state_dict_softmax_fc"])
        model.layers[-1].requires_grad_(True)
        model.norm.requires_grad_(True)
        model.feature_layer.requires_grad_(True)
    else:
        torch.nn.init.normal_(classifier.weight, mean=0, std=0.01)
    del state
    groups = [{"params": classifier.parameters(), "lr": config["classifier_lr"]}]
    if args.stage == "finetune":
        groups.append({"params": [p for p in model.parameters() if p.requires_grad], "lr": config["backbone_lr"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    total_steps = config["epochs"] * len(loader)
    warmup_steps = config["warmup_epochs"] * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, warmup_steps, total_steps)
    )

    output = args.output / args.stage / f"seed_{args.seed}"
    weights = args.weights / args.stage / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    config.update(
        stage=args.stage, seed=args.seed, data=str(args.data), checkpoint=str(checkpoint),
        class_to_idx=dataset.class_to_idx, training_images=len(dataset), precision="float32",
        trainable_backbone_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        torch_version=str(torch.__version__),
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if args.stage == "finetune":
        gallery, probes, subjects = split_paths(args.data, "dev")
    best_rank1 = -1.0
    print(f"{args.stage}, seed {args.seed}: {len(dataset)} World images; {config['trainable_backbone_parameters']} trainable backbone parameters.", flush=True)
    with (output / "training.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "classifier_lr", "backbone_lr", "loss", "train_accuracy_percent", "dev_rank1_percent"])
        for epoch in range(config["epochs"]):
            classifier_lr = optimizer.param_groups[0]["lr"]
            backbone_lr = optimizer.param_groups[1]["lr"] if args.stage == "finetune" else 0.0
            loss, accuracy = train_epoch(model, classifier, loader, optimizer, scheduler, config, args.stage, device)
            dev_rank1 = None
            if args.stage == "finetune":
                model.eval()
                gallery_features = embed(model, gallery, config["batch_size"], device)
                probe_features = embed(model, probes, config["batch_size"], device)
                metrics, _, _ = rank_metrics((probe_features @ gallery_features.T).numpy(), subjects, probes)
                dev_rank1 = metrics["overall"]["rank1_percent"]
            writer.writerow([epoch + 1, classifier_lr, backbone_lr, loss, accuracy, dev_rank1])
            f.flush()
            message = f"Epoch {epoch + 1}/{config['epochs']}: loss={loss:.4f}, World accuracy={accuracy:.2f}%"
            if dev_rank1 is not None:
                message += f", Dev Rank-1={dev_rank1:.2f}%"
            print(message, flush=True)

            save = epoch + 1 == config["epochs"] if args.stage == "warmup" else dev_rank1 > best_rank1
            if save:
                if dev_rank1 is not None:
                    best_rank1 = dev_rank1
                destination = weights / ("checkpoint.pt" if args.stage == "warmup" else "best.pt")
                torch.save({
                    "epoch": epoch + 1, "state_dict_backbone": model.state_dict(),
                    "state_dict_softmax_fc": classifier.state_dict(),
                    "config": config, "dev_rank1_percent": dev_rank1,
                }, destination)
                print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()

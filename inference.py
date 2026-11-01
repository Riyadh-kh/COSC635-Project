"""Rank prepared gallery faces by cosine similarity to a prepared probe face."""

import argparse
from pathlib import Path

import torch

from evaluate import embed, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True, help="Aligned 120x120 face")
    parser.add_argument("--gallery", type=Path, required=True, help="Folder of aligned 120x120 faces")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/model.pt"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    gallery = sorted(
        p for p in args.gallery.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and p.is_file()
    )
    if not gallery:
        parser.error("The gallery folder contains no images")
    device = torch.device(args.device)
    model, state = load_model(args.checkpoint, device)
    del state
    model.requires_grad_(False)
    probe = embed(model, [args.probe], 1, device)
    features = embed(model, gallery, args.batch_size, device)
    scores = (probe @ features.T)[0]
    ranked = torch.argsort(scores, descending=True, stable=True)[:args.top_k]
    for rank, index in enumerate(ranked.tolist(), start=1):
        print(f"{rank}. {gallery[index]}  cosine={scores[index].item():.4f}")


if __name__ == "__main__":
    main()

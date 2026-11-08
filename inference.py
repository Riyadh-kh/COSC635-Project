"""Rank one aligned probe against a prepared split or a gallery directory."""

import argparse
from pathlib import Path

import numpy as np

from common import (cli_error, device_from, image_path, load_model, read_records,
                    seed_everything, write_json)
from evaluate import extract, normalize_embeddings


def infer(checkpoint, probe, prepared, device, output, gallery_split="dev", gallery_directory=None, top_k=5):
    if top_k < 1:
        raise ValueError("top-k must be positive")
    seed_everything(0)
    model, payload = load_model(checkpoint, device)
    del payload
    model.requires_grad_(False)
    if gallery_directory is not None:
        root = Path(gallery_directory).resolve()
        paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if not paths:
            raise FileNotFoundError("No aligned gallery images found")
        gallery = [{"path": p.relative_to(root).as_posix(), "subject_id": p.stem.split("_")[0]} for p in paths]
        if len({r["subject_id"] for r in gallery}) != len(gallery):
            raise ValueError("Use one gallery image per identity; filenames begin with subjectID_")
        gallery.sort(key=lambda r: (r["subject_id"], r["path"]))
    else:
        root, gallery = Path(prepared), read_records(prepared, gallery_split, "gallery")
    probe = Path(probe).expanduser()
    probe = probe.resolve() if probe.is_file() else image_path(prepared, probe)
    gf = normalize_embeddings(extract(model, root, gallery, device))
    pf = normalize_embeddings(extract(model, probe.parent, [{"path": probe.name}], device))
    scores = (pf @ gf.T)[0]
    order = np.argsort(-scores, kind="stable")[:top_k]
    result = {"probe": str(probe), "matches": [{"subject_id": gallery[i]["subject_id"], "cosine": float(scores[i]), "gallery": gallery[i]["path"]} for i in order]}
    write_json(output, result)
    for match in result["matches"]:
        print(f"{match['subject_id']}  cosine={match['cosine']:.6f}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/tinyface/model.pt"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    gallery = parser.add_mutually_exclusive_group()
    gallery.add_argument("--gallery-split", choices=["dev", "test"], default="dev")
    gallery.add_argument("--gallery", type=Path, help="Directory of aligned images, one per identity")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/inference.json"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cli_error(parser, lambda: infer(args.checkpoint, args.probe, args.prepared, device_from(args.device), args.output,
                                   args.gallery_split, args.gallery, args.top_k))


if __name__ == "__main__":
    main()

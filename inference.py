"""Rank aligned 120 × 120 faces or open the browser app."""

import argparse
from pathlib import Path
import pickle
import sys

import numpy as np
from PIL import Image

from common import (cli_error, device_backend, device_from, environment, image_path,
                    load_model, read_records, read_rgb, release_device_memory,
                    seed_everything, synchronize_device, system_memory, write_json)
from evaluate import extract, normalize_embeddings


def application_directory():
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def default_output():
    return (Path.home() / "FaceMoE" / "inference.json") if getattr(sys, "frozen", False) else Path("results/inference.json")


def notify(message):
    if sys.stdout is not None:
        print(message, flush=True)


def validate_inputs(checkpoint, probe, prepared, gallery_split, gallery_directory):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Select a complete backbone checkpoint.")
    if gallery_directory is not None:
        root = Path(gallery_directory).expanduser().resolve()
        paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if not paths:
            raise FileNotFoundError("No aligned gallery images found")
        gallery = [{"path": p.relative_to(root).as_posix(), "subject_id": p.stem.split("_")[0]} for p in paths]
        if any(not r["subject_id"] for r in gallery) or len({r["subject_id"] for r in gallery}) != len(gallery):
            raise ValueError("Use one gallery image per identity; filenames begin with subjectID_")
        gallery.sort(key=lambda r: (r["subject_id"], r["path"]))
    else:
        root, gallery = Path(prepared).expanduser(), read_records(Path(prepared).expanduser(), gallery_split, "gallery")
    probe = Path(probe).expanduser()
    probe = probe.resolve() if probe.is_file() else image_path(Path(prepared).expanduser(), probe)
    for path in [probe, *(image_path(root, r["path"]) for r in gallery)]:
        with Image.open(path) as image:
            if image.size != (120, 120):
                raise ValueError(f"Expected an aligned 120x120 face: {path}. Resizing alone does not align a face.")
        read_rgb(path)
    return checkpoint, probe, root, gallery


def model_weight_gib():
    """FP32 parameter/buffer lower bound without allocating the full weights."""
    import torch
    from backbones import get_model
    with torch.device("meta"):
        model = get_model()
    return sum(t.numel() * (4 if t.is_floating_point() else t.element_size())
               for t in (*model.parameters(), *model.buffers())) / 2**30


def check_resources(device, headroom_gib, weights_gib=0.):
    import torch
    memory = system_memory()
    required = weights_gib + headroom_gib
    if memory["available_gib"] < required:
        raise MemoryError(f"Insufficient RAM: {memory['available_gib']:.2f} GiB available; "
                          f"at least {required:.2f} GiB needed for this check. Close other applications. "
                          "This is a lower bound, not a measured total requirement.")
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if free / 2**30 < required:
            raise RuntimeError(f"Insufficient GPU memory: {free/2**30:.2f} GiB free; "
                               f"at least {required:.2f} GiB needed for this check. Select cpu or close other GPU applications.")
    # MPS uses shared system RAM; no separate nominal-VRAM threshold is used.
    return memory


def infer(checkpoint, probe, prepared, device, output, gallery_split="dev", gallery_directory=None,
          top_k=5, batch_size=1, headroom_gib=.5, status=notify):
    if top_k < 1 or batch_size < 1:
        raise ValueError("top-k and batch-size must be positive")
    if not np.isfinite(headroom_gib) or headroom_gib < 0:
        raise ValueError("headroom-gib must be finite and nonnegative")
    checkpoint, probe, root, gallery = validate_inputs(checkpoint, probe, prepared, gallery_split, gallery_directory)
    output = Path(output).expanduser().resolve()
    input_paths = {checkpoint, probe, *(image_path(root, r["path"]) for r in gallery)}
    if output in input_paths:
        raise ValueError("Output must not overwrite a checkpoint or input image")
    status("Checking RAM and device memory...")
    weights_gib = model_weight_gib()
    before = check_resources(device, headroom_gib, weights_gib)
    seed_everything(0)
    model = payload = None
    try:
        status(f"Loading model on {device_backend(device)}...")
        try:
            model, payload = load_model(checkpoint, device)
        except (pickle.UnpicklingError, EOFError) as exc:
            raise ValueError(f"Unreadable checkpoint: {checkpoint}. Select a complete compatible backbone checkpoint.") from exc
        except RuntimeError as exc:
            if "state_dict" in str(exc) or "size mismatch" in str(exc):
                raise ValueError(f"Checkpoint does not match the FaceMoE architecture: {exc}") from exc
            raise
        del payload
        model.requires_grad_(False)
        guard = lambda: check_resources(device, headroom_gib)
        status("Running a trial image...")
        extract(model, probe.parent, [{"path": probe.name}], device, batch_size=1, before_batch=guard)
        synchronize_device(device)
        status(f"Processing {len(gallery)} gallery images (batch size {batch_size})...")
        gf = normalize_embeddings(extract(model, root, gallery, device, batch_size=batch_size, before_batch=guard))
        pf = normalize_embeddings(extract(model, probe.parent, [{"path": probe.name}], device, batch_size=1, before_batch=guard))
        synchronize_device(device)
        scores = (pf @ gf.T)[0]
        order = np.argsort(-scores, kind="stable")[:top_k]
        result = {"probe": str(probe), "matches": [{"subject_id": gallery[i]["subject_id"], "cosine": float(scores[i]),
                   "gallery": gallery[i]["path"]} for i in order],
                  "runtime": {"device": str(device), "backend": device_backend(device), "batch_size": batch_size,
                              "precision": "fp32", "headroom_gib": headroom_gib,
                              "weight_floor_gib": weights_gib, "ram_before_load": before,
                              "environment": environment(device)}}
        write_json(Path(output).expanduser(), result)
        for match in result["matches"]:
            status(f"{match['subject_id']}  cosine={match['cosine']:.6f}")
        return result
    finally:
        model = None
        release_device_memory(device)


def run_inference(checkpoint, probe, prepared, device, output, gallery_split="dev", gallery_directory=None,
                  top_k=5, batch_size=1, headroom_gib=.5, status=notify):
    """Only automatic device selection retries a GPU failure on CPU."""
    import torch
    automatic = str(device) == "auto"
    selected = None
    warning = None
    try:
        selected = device_from(str(device), allow_mps=True)
        return infer(checkpoint, probe, prepared, selected, output, gallery_split, gallery_directory,
                     top_k, batch_size, headroom_gib, status)
    except RuntimeError as exc:
        if not automatic or (selected is not None and selected.type == "cpu"):
            raise
        warning = f"GPU attempt failed: {exc}. Retrying on CPU after checking RAM."
        # A failed forward's traceback can retain the whole GPU model.
        exc.__traceback__ = None
    release_device_memory(selected)
    status(warning)
    result = infer(checkpoint, probe, prepared, torch.device("cpu"), output, gallery_split, gallery_directory,
                   top_k, batch_size, headroom_gib, status)
    result["runtime"]["fallback_warning"] = warning
    write_json(Path(output).expanduser(), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true", help="Open the browser app")
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=application_directory() / "weights/tinyface/model.pt")
    parser.add_argument("--prepared", type=Path, default=application_directory() / "data/prepared")
    gallery = parser.add_mutually_exclusive_group()
    gallery.add_argument("--gallery-split", choices=["dev", "test"], default="dev")
    gallery.add_argument("--gallery", type=Path, help="Directory of aligned images, one per identity")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=default_output())
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:N (CUDA or ROCm edition), mps")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--headroom-gib", type=float, default=.5, help="Free-memory reserve, not a total-RAM guarantee")
    args = parser.parse_args()
    if args.gui or len(sys.argv) == 1:
        from app.server import main as browser_main

        browser_main(["--device", args.device])
    else:
        if args.probe is None:
            parser.error("--probe is required for command-line inference; use --gui to open the browser app")
        cli_error(parser, lambda: run_inference(args.checkpoint, args.probe, args.prepared, args.device, args.output,
                  args.gallery_split, args.gallery, args.top_k, args.batch_size, args.headroom_gib), inference=True)


if __name__ == "__main__":
    main()

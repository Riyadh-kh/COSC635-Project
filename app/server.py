"""Cross-platform local web GUI and inference server for FaceMoE on SCface.

Uses only Python's standard library plus the repository's locked dependencies
(numpy, pillow, and optionally torch/torchvision for live inference), leaving
the experiment protocol and lockfile completely untouched.
"""

from __future__ import annotations

import argparse
import base64
import csv
import gc
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import mimetypes
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from pathlib import Path
import platform
import re
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser

import numpy as np
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common  # noqa: E402
import evaluate  # noqa: E402
import preprocess  # noqa: E402

GITHUB_REPO = "Riyadh-kh/COSC635-Project"
RELEASE_BASE_URL = f"https://github.com/{GITHUB_REPO}/releases/latest/download"
HF_BASE_URL = f"https://huggingface.co/kartiknarayan/FaceMoE/resolve/{preprocess.WEIGHT_REVISION}"

MODEL_CATALOG = [
    {
        "id": "partial_seed_2",
        "name": "Adapted Partial — Seed 2 (Best)",
        "tag": "Recommended",
        "relative_path": "all/partial/seed_2/best.pt",
        "url": f"{RELEASE_BASE_URL}/partial_seed_2_best.pt",
        "source_label": "GitHub Latest Release",
        "sha256": "59478861ab2f3ca5503d24e599eef773599d229ab44bdf2278110c58334eeae2",
        "size_bytes": 1856780995,
        "summary": "Subject-disjoint partial MoE fine-tune on SCface (99.845% Test Rank-1, 99.535% at 4.2 m).",
    },
    {
        "id": "tinyface",
        "name": "TinyFace Zero-Shot (Baseline)",
        "tag": "Baseline",
        "relative_path": "tinyface/model.pt",
        "url": f"{HF_BASE_URL}/{preprocess.WEIGHT_FILES['tinyface']}",
        "source_label": "Hugging Face (Pinned)",
        "sha256": preprocess.TINYFACE_SHA256,
        "size_bytes": 1856658185,
        "summary": "Pretrained FaceMoE TinyFace zero-shot baseline (98.760% Test Rank-1, 96.279% at 4.2 m).",
    },
    {
        "id": "briar",
        "name": "BRIAR Zero-Shot (Optional Baseline)",
        "tag": "Optional",
        "relative_path": "briar/model.pt",
        "url": f"{HF_BASE_URL}/{preprocess.WEIGHT_FILES['briar']}",
        "source_label": "Hugging Face (Pinned)",
        "sha256": "57087ca1e108ff5e6f59e13295e76e65f6d96e35111690d2c88fc9a474d6363c",
        "size_bytes": 1856658185,
        "summary": "Pretrained FaceMoE BRIAR zero-shot baseline (97.054% Test Rank-1, 91.628% at 4.2 m).",
    },
]

MAX_JSON_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB for uploaded face photos


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def detect_devices() -> dict:
    info = {
        "os": platform.system(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch_available": torch_available(),
        "torch_version": None,
        "available_devices": ["cpu"],
        "recommended_device": "cpu",
        "gpu_name": None,
    }
    if not info["torch_available"]:
        return info
    import torch

    info["torch_version"] = torch.__version__
    if torch.cuda.is_available():
        info["available_devices"].insert(0, "cuda")
        info["recommended_device"] = "cuda"
        try:
            info["gpu_name"] = torch.cuda.get_device_properties(0).name
        except Exception:
            info["gpu_name"] = "CUDA GPU"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        info["available_devices"].insert(0, "mps")
        info["recommended_device"] = "mps"
        info["gpu_name"] = "Apple Silicon (MPS)"
    return info


def resolve_torch_device(requested: str = "auto"):
    import torch

    req = (requested or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req in ("cuda", "cuda:0"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable on this machine; switch device to auto or cpu.")
        return torch.device("cuda:0")
    if req == "mps":
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is unavailable on this machine; switch device to auto or cpu.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {requested}. Choose auto, cuda, mps, or cpu.")


def safe_subpath(root: Path, relative: str) -> Path:
    root_resolved = root.resolve()
    rel = (relative or "").replace("\\", "/").lstrip("/")
    candidate = (root_resolved / rel).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes allowed root: {relative}")
    return candidate


def decode_data_url_image(data_url: str) -> Image.Image:
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError("Missing image data.")
    raw = data_url.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        content = base64.b64decode(raw, validate=False)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    with Image.open(io.BytesIO(content)) as opened:
        oriented = ImageOps.exif_transpose(opened)
        return oriented.convert("RGB")


def encode_png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def align_pil_image(image: Image.Image, landmarks=None, mode: str = "auto") -> tuple[Image.Image, dict]:
    """Align a PIL RGB image to 120x120 using either 4 landmarks or passthrough/resize."""
    orig_w, orig_h = image.size
    if landmarks is not None and len(landmarks) == 4:
        config = common.config_read()
        target = np.asarray(config["alignment"]["template_112"], dtype=np.float64) * (120.0 / 112.0)
        pts = np.asarray(landmarks, dtype=np.float64)
        matrix = preprocess.similarity(pts, target)
        aligned = preprocess.warp(image, matrix, config["alignment"]["interpolation"])
        return aligned, {
            "alignment": "four_landmark_similarity",
            "original_size": [orig_w, orig_h],
            "output_size": [120, 120],
        }
    if image.size == (120, 120):
        return image.copy(), {
            "alignment": "native_120x120",
            "original_size": [orig_w, orig_h],
            "output_size": [120, 120],
        }
    if mode == "strict_aligned":
        raise ValueError(f"Expected a 120x120 aligned face image, got {orig_w}x{orig_h}. Place 4 landmarks to align it.")
    # Center-crop to square then resize to 120x120 as a convenient fallback when landmarks aren't provided.
    side = min(orig_w, orig_h)
    left = (orig_w - side) // 2
    top = (orig_h - side) // 2
    cropped = image.crop((left, top, left + side, top + side))
    resized = cropped.resize((120, 120), Image.Resampling.BILINEAR)
    return resized, {
        "alignment": "center_crop_resize_120x120",
        "original_size": [orig_w, orig_h],
        "output_size": [120, 120],
    }


def pil_to_tensor(image: Image.Image):
    import torch

    if image.size != (120, 120):
        raise ValueError(f"Model expects 120x120 RGB input, got {image.size}")
    pixels = np.array(image.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).div_(127.5).sub_(1.0)


def sync_device(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def clear_device_cache(device_type: str | None) -> None:
    gc.collect()
    if not torch_available() or "torch" not in sys.modules:
        return
    import torch

    if device_type == "cuda" and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    elif device_type == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


class JobManager:
    """Runs resumable downloads and dataset preparation in background threads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def start(self, kind: str, target: str, runner) -> dict:
        with self._lock:
            # Avoid duplicate concurrent jobs for the same target.
            for job in self._jobs.values():
                if job["kind"] == kind and job["target"] == target and job["status"] in ("queued", "running"):
                    return dict(job)
            job_id = uuid.uuid4().hex[:12]
            record = {
                "id": job_id,
                "kind": kind,
                "target": target,
                "status": "running",
                "stage": "starting",
                "message": "Starting...",
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "percent": 0.0,
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
            }
            self._jobs[job_id] = record

        def update(**kwargs):
            with self._lock:
                record.update(kwargs)

        def worker():
            try:
                runner(update)
                update(status="done", stage="done", percent=100.0, finished_at=time.time())
            except Exception as exc:
                update(status="error", stage="error", error=str(exc), message=str(exc), finished_at=time.time())

        threading.Thread(target=worker, daemon=True).start()
        return dict(record)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list_all(self) -> list[dict]:
        with self._lock:
            return [dict(j) for j in self._jobs.values()]


def download_with_progress(url: str, destination: Path, expected_hash: str | None, expected_size: int | None, update) -> Path:
    destination = Path(destination)
    if destination.is_file():
        update(stage="verifying", message=f"Verifying existing {destination.name}...")
        checksum = common.file_hash(destination)
        if expected_hash and checksum != expected_hash:
            raise ValueError(f"Existing file has wrong SHA-256 ({checksum[:12]}...): {destination}")
        size = destination.stat().st_size
        update(downloaded_bytes=size, total_bytes=size, percent=100.0, message=f"Ready ({checksum[:12]}...)")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    attempts = 5
    last_error = None

    for attempt in range(attempts):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {
            "Accept-Encoding": "identity",
            "User-Agent": "FaceMoE-SCface-GUI/1.0",
        }
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as response:
                if response.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or not offset <= int(match[2]) < int(match[3]):
                        raise OSError("Invalid resumed download range")
                    total = int(match[3])
                elif response.status == 200:
                    offset = 0
                    cl = response.headers.get("Content-Length")
                    total = int(cl) if cl else (expected_size or 0)
                else:
                    raise OSError(f"Unexpected HTTP status {response.status}")

                downloaded = offset
                update(
                    stage="downloading",
                    downloaded_bytes=downloaded,
                    total_bytes=total,
                    percent=round(100.0 * downloaded / total, 2) if total else 0.0,
                    message=f"Downloading {destination.name}...",
                )
                with partial.open("ab" if offset else "wb") as handle:
                    while True:
                        chunk = response.read(2 * 1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        pct = round(100.0 * downloaded / total, 2) if total else 0.0
                        update(
                            stage="downloading",
                            downloaded_bytes=downloaded,
                            total_bytes=total,
                            percent=min(pct, 99.9),
                            message=f"Downloading {destination.name} ({downloaded / 1048576:.1f} / {total / 1048576:.1f} MiB)"
                            if total
                            else f"Downloading {destination.name} ({downloaded / 1048576:.1f} MiB)",
                        )
                if total and partial.stat().st_size != total:
                    raise OSError("Incomplete download")
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset and exc.headers.get("Content-Range") == f"bytes */{offset}":
                break
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            last_error = exc
        except (OSError, http.client.IncompleteRead) as exc:
            last_error = exc
        if attempt + 1 == attempts:
            raise RuntimeError(f"Download interrupted after {attempts} attempts; retry to resume {partial.name}.") from last_error
        update(message=f"Connection interrupted; retrying ({attempt + 2}/{attempts})...")
        time.sleep(min(2**attempt, 8))

    update(stage="verifying", percent=99.9, message="Verifying SHA-256 checksum...")
    checksum = common.file_hash(partial)
    if expected_hash and checksum != expected_hash:
        raise ValueError(
            f"SHA-256 mismatch for {partial.name}: expected {expected_hash[:12]}..., got {checksum[:12]}.... "
            "Delete the .part file and retry."
        )
    partial.replace(destination)
    size = destination.stat().st_size
    update(downloaded_bytes=size, total_bytes=size, percent=100.0, message=f"Verified and saved ({checksum[:12]}...)")
    return destination


class AppState:
    """Holds workspace paths, model/gallery caches, and inference engine."""

    def __init__(self, weights_root: Path, prepared_root: Path, results_root: Path, raw_root: Path, default_device: str = "auto"):
        self.weights_root = Path(weights_root).resolve()
        self.prepared_root = Path(prepared_root).resolve()
        self.results_root = Path(results_root).resolve()
        self.raw_root = Path(raw_root).resolve()
        self.default_device = default_device
        self.jobs = JobManager()

        self._infer_lock = threading.Lock()
        self._loaded_key: tuple[str, str] | None = None
        self._loaded_model = None
        self._loaded_device = None
        self._gallery_cache: dict[tuple[str, str, str], dict] = {}
        self._cache_dir = self.weights_root / ".app_cache"

    # -- Checkpoint discovery -------------------------------------------------

    def list_checkpoints(self) -> list[dict]:
        items: list[dict] = []
        known_paths: set[Path] = set()
        for entry in MODEL_CATALOG:
            path = (self.weights_root / entry["relative_path"]).resolve()
            known_paths.add(path)
            present = path.is_file()
            part_path = path.with_name(path.name + ".part")
            items.append({
                "id": entry["id"],
                "name": entry["name"],
                "tag": entry["tag"],
                "relative_path": entry["relative_path"],
                "path": str(path),
                "present": present,
                "size_bytes": path.stat().st_size if present else entry["size_bytes"],
                "partial_bytes": part_path.stat().st_size if part_path.is_file() else 0,
                "url": entry["url"],
                "source_label": entry["source_label"],
                "expected_sha256": entry["sha256"],
                "summary": entry["summary"],
                "downloadable": True,
            })

        # Discover any other user-trained checkpoints under weights/
        if self.weights_root.is_dir():
            for path in sorted(self.weights_root.rglob("*.pt")):
                resolved = path.resolve()
                if resolved in known_paths or ".app_cache" in resolved.parts:
                    continue
                rel = resolved.relative_to(self.weights_root).as_posix()
                items.append({
                    "id": f"local:{rel}",
                    "name": f"Local Checkpoint ({rel})",
                    "tag": "Local",
                    "relative_path": rel,
                    "path": str(resolved),
                    "present": True,
                    "size_bytes": resolved.stat().st_size,
                    "partial_bytes": 0,
                    "url": None,
                    "source_label": "Local Disk",
                    "expected_sha256": None,
                    "summary": f"Discovered local checkpoint at weights/{rel}",
                    "downloadable": False,
                })
        return items

    def resolve_checkpoint(self, model_id: str) -> tuple[dict, Path]:
        for item in self.list_checkpoints():
            if item["id"] == model_id or item["relative_path"] == model_id:
                path = Path(item["path"])
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Checkpoint '{item['name']}' is not downloaded yet. Open the Models & Setup tab to download it."
                    )
                return item, path
        raise ValueError(f"Unknown checkpoint: {model_id}")

    # -- Dataset & results status ---------------------------------------------

    def dataset_status(self) -> dict:
        prepared_ok = (self.prepared_root / "manifest.csv").is_file() and (self.prepared_root / "preparation.json").is_file()
        raw_ok = (self.raw_root / "mugshot_frontal_cropped_all").is_dir()
        splits = {}
        if prepared_ok:
            for split in ("dev", "test"):
                try:
                    g = common.read_records(self.prepared_root, split, "gallery")
                    p = common.read_records(self.prepared_root, split, "probe")
                    splits[split] = {"gallery": len(g), "probes": len(p)}
                except Exception:
                    prepared_ok = False
                    splits = {}
                    break
        return {
            "prepared_ready": prepared_ok,
            "prepared_path": str(self.prepared_root),
            "raw_ready": raw_ok,
            "raw_path": str(self.raw_root),
            "splits": splits,
        }

    def list_suites(self) -> list[str]:
        if not self.results_root.is_dir():
            return []
        suites = []
        for child in sorted(self.results_root.iterdir()):
            if child.is_dir() and ((child / "experiment.json").is_file() or (child / "test").is_dir() or (child / "dev").is_dir()):
                suites.append(child.name)
        return suites

    def load_results_suite(self, suite_name: str = "all", split: str = "test") -> dict:
        if split not in ("dev", "test"):
            raise ValueError("Split must be dev or test")
        suite_dir = safe_subpath(self.results_root, suite_name)
        if not suite_dir.is_dir():
            raise FileNotFoundError(f"Results suite not found: {suite_name}")

        experiment = common.read_json(suite_dir / "experiment.json") if (suite_dir / "experiment.json").is_file() else {}
        split_dir = suite_dir / split
        models_out = []
        grouped_reports: dict[str, list[dict]] = {}

        spec_order = [m["name"] for m in experiment.get("models", [])]
        discovered = sorted(p.name for p in split_dir.iterdir() if p.is_dir() and (p / "metrics.json").is_file()) if split_dir.is_dir() else []
        model_names = [m for m in spec_order if m in discovered] + [m for m in discovered if m not in spec_order]

        for name in model_names:
            mdir = split_dir / name
            mjson = common.read_json(mdir / "metrics.json")
            bench_path = suite_dir / "benchmarks" / f"{name}.json"
            bench = common.read_json(bench_path) if bench_path.is_file() else None

            failures = []
            fail_index = mdir / "failure_cases" / "index.csv"
            if fail_index.is_file():
                with fail_index.open(newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        panel = row.get("panel", "")
                        rel_panel = f"{split}/{name}/failure_cases/{panel}"
                        failures.append({
                            "probe": row["probe"],
                            "true_id": row["true_id"],
                            "predicted_id": row["predicted_id"],
                            "distance": int(row["distance"]),
                            "distance_m": common.DISTANCES.get(int(row["distance"]), row["distance"]),
                            "true_cosine": float(row["true_cosine"]),
                            "predicted_cosine": float(row["predicted_cosine"]),
                            "panel_path": rel_panel,
                        })

            pred_errors = []
            pred_csv = mdir / "predictions.csv"
            if pred_csv.is_file():
                with pred_csv.open(newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if row.get("correct_rank1") == "0":
                            pred_errors.append({
                                "path": row["path"],
                                "subject_id": row["subject_id"],
                                "camera": int(row["camera"]),
                                "distance": int(row["distance"]),
                                "distance_m": common.DISTANCES.get(int(row["distance"]), row["distance"]),
                                "predicted_id": row["predicted_id"],
                                "top1_cosine": float(row["top1_cosine"]),
                                "true_cosine": float(row["true_cosine"]),
                            })

            # Routing summary (aggregate expert fraction per group across layers)
            routing_summary = {}
            routing_path = mdir / "routing.json"
            if routing_path.is_file():
                rdata = common.read_json(routing_path)
                for group, layers in rdata.items():
                    if not layers:
                        continue
                    fracs = np.array([v["assignment_fraction"] for v in layers.values()], dtype=np.float64)
                    routing_summary[group] = {
                        "mean_fraction": [round(float(x), 4) for x in fracs.mean(axis=0)],
                        "num_layers": len(layers),
                    }

            kind = mjson.get("experiment", name)
            if kind in ("partial", "full") and mjson.get("seed") is not None:
                grouped_reports.setdefault(kind, []).append(mjson)

            models_out.append({
                "name": name,
                "experiment": kind,
                "seed": mjson.get("seed"),
                "selected_epoch": mjson.get("selected_epoch"),
                "metrics": mjson.get("metrics", {}),
                "gallery_images": mjson.get("gallery_images"),
                "parameters": mjson.get("parameters"),
                "training_parameters": mjson.get("training_parameters"),
                "latency_ms_mean": bench.get("latency_ms_mean") if bench else None,
                "latency_ms_median": bench.get("latency_ms_median") if bench else None,
                "error_count": len(pred_errors),
                "errors": pred_errors,
                "failure_panels": failures,
                "routing_summary": routing_summary,
            })

        seed_summaries = {}
        for kind, reports in grouped_reports.items():
            try:
                seed_summaries[kind] = evaluate.seed_summary(reports)
            except Exception:
                pass

        # Discover plots
        plots_dir = suite_dir / "plots"
        training_plots = []
        routing_plots = []
        if plots_dir.is_dir():
            for svg in sorted(plots_dir.glob("*.svg")):
                rel = f"plots/{svg.name}"
                if svg.name.startswith("routing_"):
                    routing_plots.append({"name": svg.name, "path": rel})
                else:
                    training_plots.append({"name": svg.name, "path": rel})

        return {
            "suite": suite_name,
            "split": split,
            "available_splits": [s for s in ("test", "dev") if (suite_dir / s).is_dir()],
            "environment": experiment.get("environment", {}),
            "dataset_id": experiment.get("dataset_id"),
            "source_id": experiment.get("source_id"),
            "models": models_out,
            "seed_summaries": seed_summaries,
            "training_plots": training_plots,
            "routing_plots": routing_plots,
        }

    def list_dataset_split(self, split: str = "test") -> dict:
        if split not in ("dev", "test"):
            raise ValueError("Split must be dev or test")
        if not (self.prepared_root / "manifest.csv").is_file():
            raise FileNotFoundError("Prepared SCface dataset not found at data/prepared.")
        gallery = common.read_records(self.prepared_root, split, "gallery")
        probes = common.read_records(self.prepared_root, split, "probe")
        return {
            "split": split,
            "gallery": [{"subject_id": r["subject_id"], "path": r["path"]} for r in gallery],
            "probes": [
                {
                    "subject_id": r["subject_id"],
                    "path": r["path"],
                    "camera": int(r["camera"]),
                    "distance": int(r["distance"]),
                    "distance_m": common.DISTANCES[int(r["distance"])],
                }
                for r in probes
            ],
        }

    # -- Live Inference Engine ------------------------------------------------

    def _ensure_model_locked(self, checkpoint_path: Path, device_name: str):
        device = resolve_torch_device(device_name)
        key = (str(checkpoint_path.resolve()), str(device))
        if self._loaded_key == key and self._loaded_model is not None:
            return self._loaded_model, self._loaded_device

        # Release previously loaded model before allocating the new one.
        old_type = self._loaded_device.type if self._loaded_device is not None else None
        self._loaded_model = None
        self._loaded_key = None
        self._loaded_device = None
        clear_device_cache(old_type)

        model, _ = common.load_model(checkpoint_path, device)
        model.requires_grad_(False)
        model.eval()
        self._loaded_model = model
        self._loaded_device = device
        self._loaded_key = key
        return model, device

    def _get_prepared_gallery_embeddings_locked(self, model, device, checkpoint_path: Path, split: str) -> dict:
        ckpt_hash = common.file_hash(checkpoint_path)
        manifest_hash = common.file_hash(self.prepared_root / "manifest.csv")
        cache_key = (ckpt_hash, split, manifest_hash)
        if cache_key in self._gallery_cache:
            return self._gallery_cache[cache_key]

        gallery = common.read_records(self.prepared_root, split, "gallery")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        disk_cache = self._cache_dir / f"gallery_{ckpt_hash[:16]}_{split}_{manifest_hash[:16]}.npz"
        if disk_cache.is_file():
            data = np.load(disk_cache)
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            subject_ids = [str(x) for x in data["subject_ids"].tolist()]
            paths = [str(x) for x in data["paths"].tolist()]
            if len(subject_ids) == len(gallery) and subject_ids == [r["subject_id"] for r in gallery]:
                entry = {"embeddings": embeddings, "subject_ids": subject_ids, "paths": paths, "cached": True}
                self._gallery_cache[cache_key] = entry
                return entry

        batch_size = 8 if device.type in ("cuda", "mps") else 4
        raw = evaluate.extract(model, self.prepared_root, gallery, device, batch_size=batch_size)
        embeddings = evaluate.normalize_embeddings(raw)
        subject_ids = [r["subject_id"] for r in gallery]
        paths = [r["path"] for r in gallery]
        tmp_path = disk_cache.with_name(disk_cache.name + ".tmp.npz")
        np.savez_compressed(tmp_path, embeddings=embeddings, subject_ids=np.array(subject_ids), paths=np.array(paths))
        tmp_path.replace(disk_cache)
        entry = {"embeddings": embeddings, "subject_ids": subject_ids, "paths": paths, "cached": False}
        self._gallery_cache[cache_key] = entry
        return entry

    def _embed_single_pil_locked(self, model, device, image: Image.Image, capture_routing: bool = True) -> tuple[np.ndarray, float, dict]:
        import torch

        tensor = pil_to_tensor(image).unsqueeze(0).to(device)
        observer = evaluate.RoutingObserver(model) if capture_routing else None
        try:
            if observer is not None:
                observer.groups = ["probe"]
            sync_device(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                features = model(tensor).float()
            sync_device(device)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            emb = evaluate.normalize_embeddings(features.cpu().numpy())[0]
            routing_out = {}
            if observer is not None:
                report = observer.report().get("probe", {})
                if report:
                    layers = []
                    for lname, lval in report.items():
                        layers.append({
                            "layer": lname.replace(".mlp.router", ""),
                            "fractions": [round(float(x), 4) for x in lval["assignment_fraction"]],
                        })
                    mean_frac = np.mean([l["fractions"] for l in layers], axis=0)
                    routing_out = {
                        "mean_fractions": [round(float(x), 4) for x in mean_frac],
                        "layers": layers,
                    }
            return emb, latency_ms, routing_out
        finally:
            if observer is not None:
                observer.close()

    def infer_scface_probe(self, model_id: str, split: str, probe_relpath: str, top_k: int = 5, device_name: str = "auto") -> dict:
        if not torch_available():
            raise RuntimeError("PyTorch is not installed in this environment. Launch via app/run.sh (macOS/Ubuntu) or app/run.bat (Windows), or run 'uv sync --locked --extra cpu'.")
        if split not in ("dev", "test"):
            raise ValueError("Split must be dev or test")
        if not (self.prepared_root / "manifest.csv").is_file():
            raise FileNotFoundError("Prepared SCface dataset not found at data/prepared.")
        top_k = max(1, min(int(top_k), 20))
        spec, ckpt_path = self.resolve_checkpoint(model_id)
        probe_path = common.image_path(self.prepared_root, probe_relpath)
        if not probe_path.is_file():
            raise FileNotFoundError(f"Probe image not found: {probe_relpath}")

        probe_img = common.read_rgb(probe_path)
        stem = probe_path.stem
        parts = stem.split("_")
        true_sid = parts[0]
        camera = int(parts[1][3:]) if len(parts) >= 3 and parts[1].startswith("cam") else None
        distance = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None

        with self._infer_lock:
            model, device = self._ensure_model_locked(ckpt_path, device_name)
            gallery_data = self._get_prepared_gallery_embeddings_locked(model, device, ckpt_path, split)
            probe_emb, latency_ms, routing = self._embed_single_pil_locked(model, device, probe_img, capture_routing=True)

        scores = gallery_data["embeddings"] @ probe_emb
        # Tie-breaking matches common/evaluate protocol: ascending subject_id
        order = np.argsort(-scores, kind="stable")
        matches = []
        true_rank = None
        true_cosine = None
        for rank_idx, idx in enumerate(order, 1):
            sid = gallery_data["subject_ids"][int(idx)]
            score = float(scores[int(idx)])
            if sid == true_sid:
                true_rank = rank_idx
                true_cosine = score
            if rank_idx <= top_k:
                matches.append({
                    "rank": rank_idx,
                    "subject_id": sid,
                    "cosine": score,
                    "gallery_path": gallery_data["paths"][int(idx)],
                    "is_true": sid == true_sid,
                })

        return {
            "model_id": spec["id"],
            "model_name": spec["name"],
            "device": str(device),
            "split": split,
            "probe_path": probe_relpath,
            "true_subject_id": true_sid,
            "camera": camera,
            "distance": distance,
            "distance_m": common.DISTANCES.get(distance) if distance else None,
            "latency_ms": round(latency_ms, 2),
            "gallery_cached": gallery_data["cached"],
            "gallery_size": len(gallery_data["subject_ids"]),
            "true_rank": true_rank,
            "true_cosine": true_cosine,
            "correct_rank1": true_rank == 1,
            "matches": matches,
            "routing": routing,
        }

    def infer_custom(
        self,
        model_id: str,
        probe_data_url: str,
        probe_landmarks=None,
        probe_mode: str = "auto",
        target_mode: str = "verify",
        gallery_items: list[dict] | None = None,
        scface_split: str = "test",
        top_k: int = 5,
        device_name: str = "auto",
    ) -> dict:
        if not torch_available():
            raise RuntimeError("PyTorch is not installed in this environment. Install with '--extra cpu' or '--extra cu128'.")
        spec, ckpt_path = self.resolve_checkpoint(model_id)
        probe_raw = decode_data_url_image(probe_data_url)
        probe_aligned, probe_meta = align_pil_image(probe_raw, probe_landmarks, mode=probe_mode)

        with self._infer_lock:
            model, device = self._ensure_model_locked(ckpt_path, device_name)
            probe_emb, latency_ms, routing = self._embed_single_pil_locked(model, device, probe_aligned, capture_routing=True)

            if target_mode == "scface":
                if scface_split not in ("dev", "test"):
                    raise ValueError("SCface split must be dev or test")
                if not (self.prepared_root / "manifest.csv").is_file():
                    raise FileNotFoundError("Prepared SCface dataset not found at data/prepared.")
                gallery_data = self._get_prepared_gallery_embeddings_locked(model, device, ckpt_path, scface_split)
                scores = gallery_data["embeddings"] @ probe_emb
                order = np.argsort(-scores, kind="stable")[: max(1, min(int(top_k), 20))]
                matches = [
                    {
                        "rank": rank_idx,
                        "label": f"Subject {gallery_data['subject_ids'][int(idx)]}",
                        "subject_id": gallery_data["subject_ids"][int(idx)],
                        "cosine": float(scores[int(idx)]),
                        "gallery_path": gallery_data["paths"][int(idx)],
                        "source": "scface",
                    }
                    for rank_idx, idx in enumerate(order, 1)
                ]
            else:
                if not gallery_items:
                    raise ValueError("Upload at least one comparison / gallery face image.")
                aligned_gallery = []
                g_embs = []
                for idx, item in enumerate(gallery_items):
                    raw_img = decode_data_url_image(item["image"])
                    aligned_img, g_meta = align_pil_image(raw_img, item.get("landmarks"), mode=item.get("mode", "auto"))
                    g_emb, _, _ = self._embed_single_pil_locked(model, device, aligned_img, capture_routing=False)
                    g_embs.append(g_emb)
                    aligned_gallery.append({
                        "label": str(item.get("label") or f"Gallery #{idx + 1}"),
                        "preview": encode_png_data_url(aligned_img),
                        "alignment": g_meta["alignment"],
                    })
                matrix = np.stack(g_embs, axis=0)
                scores = matrix @ probe_emb
                order = np.argsort(-scores, kind="stable")[: max(1, min(int(top_k), len(aligned_gallery)))]
                matches = [
                    {
                        "rank": rank_idx,
                        "label": aligned_gallery[int(idx)]["label"],
                        "cosine": float(scores[int(idx)]),
                        "preview": aligned_gallery[int(idx)]["preview"],
                        "alignment": aligned_gallery[int(idx)]["alignment"],
                        "source": "custom",
                    }
                    for rank_idx, idx in enumerate(order, 1)
                ]

        return {
            "model_id": spec["id"],
            "model_name": spec["name"],
            "device": str(device),
            "target_mode": target_mode,
            "latency_ms": round(latency_ms, 2),
            "probe_preview": encode_png_data_url(probe_aligned),
            "probe_alignment": probe_meta,
            "matches": matches,
            "routing": routing,
        }


def _json_response(status: int, data: dict) -> tuple[int, str, bytes]:
    raw = json.dumps(data, allow_nan=False).encode("utf-8")
    return status, "application/json; charset=utf-8", raw


def _file_response(path: Path) -> tuple[int, str, bytes]:
    if not path.is_file():
        return _json_response(404, {"error": f"File not found: {path.name}"})
    mime, _ = mimetypes.guess_type(path.name)
    if path.suffix.lower() == ".svg":
        mime = "image/svg+xml"
    elif path.suffix.lower() == ".png":
        mime = "image/png"
    elif path.suffix.lower() in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    return 200, mime or "application/octet-stream", path.read_bytes()


def dispatch_request(state: AppState, method: str, raw_path: str, body_bytes: bytes = b"") -> tuple[int, str, bytes]:
    """Pure HTTP router shared by the ThreadingHTTPServer handler and in-process tests."""
    index_path = APP_DIR / "index.html"
    parsed = urllib.parse.urlsplit(raw_path)
    route = parsed.path
    query = urllib.parse.parse_qs(parsed.query)

    def q(name: str, default: str = "") -> str:
        values = query.get(name)
        return values[0] if values else default

    try:
        if method == "GET":
            if route in ("/", "/index.html"):
                return 200, "text/html; charset=utf-8", index_path.read_bytes()

            if route == "/api/status":
                return _json_response(200, {
                    "system": detect_devices(),
                    "default_device": state.default_device,
                    "checkpoints": state.list_checkpoints(),
                    "dataset": state.dataset_status(),
                    "suites": state.list_suites(),
                    "jobs": state.jobs.list_all(),
                    "github_repo": GITHUB_REPO,
                })

            if route == "/api/results":
                return _json_response(200, state.load_results_suite(q("suite", "all"), q("split", "test")))

            if route == "/api/results/file":
                suite_dir = safe_subpath(state.results_root, q("suite", "all"))
                target = safe_subpath(suite_dir, q("path", ""))
                if target.suffix.lower() not in (".svg", ".png", ".jpg", ".jpeg", ".json", ".csv", ".md", ".html"):
                    raise ValueError("Unsupported file type.")
                return _file_response(target)

            if route == "/api/dataset/list":
                return _json_response(200, state.list_dataset_split(q("split", "test")))

            if route == "/api/dataset/image":
                target = common.image_path(state.prepared_root, q("path", ""))
                if target.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    raise ValueError("Unsupported image format.")
                return _file_response(target)

            if route.startswith("/api/jobs/"):
                job_id = route.removeprefix("/api/jobs/").strip("/")
                job = state.jobs.get(job_id)
                if job is None:
                    return _json_response(404, {"error": f"Unknown job: {job_id}"})
                return _json_response(200, job)

            return _json_response(404, {"error": f"Unknown endpoint: {route}"})

        if method == "POST":
            if len(body_bytes) > MAX_JSON_BODY_BYTES:
                raise ValueError("Request body is too large (max 32 MiB).")
            try:
                body = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            except json.JSONDecodeError as exc:
                raise ValueError("Invalid JSON request body.") from exc
            if not isinstance(body, dict):
                raise ValueError("Expected JSON object.")

            if route == "/api/align":
                img = decode_data_url_image(body.get("image", ""))
                aligned, meta = align_pil_image(img, landmarks=body.get("landmarks"), mode=body.get("mode", "auto"))
                return _json_response(200, {"preview": encode_png_data_url(aligned), "meta": meta})

            if route == "/api/weights/download":
                model_id = body.get("model_id", "")
                match = next((m for m in MODEL_CATALOG if m["id"] == model_id), None)
                if match is None:
                    raise ValueError(f"Unknown downloadable model: {model_id}")
                dest = state.weights_root / match["relative_path"]

                def run_dl(update):
                    download_with_progress(match["url"], dest, match["sha256"], match["size_bytes"], update)

                return _json_response(202, state.jobs.start("download_weight", model_id, run_dl))

            if route == "/api/dataset/prepare":
                if (state.prepared_root / "manifest.csv").is_file():
                    return _json_response(200, {"status": "done", "message": "Prepared dataset already exists."})
                if not (state.raw_root / "mugshot_frontal_cropped_all").is_dir():
                    raise FileNotFoundError(
                        f"Raw SCface dataset not found at {state.raw_root}. Place SCface_database there first."
                    )

                def run_prep(update):
                    update(stage="preparing", percent=10.0, message="Aligning 2,080 visible SCface images...")
                    preprocess.prepare(state.raw_root, state.prepared_root, common.config_read())
                    update(stage="done", percent=100.0, message="Prepared data/prepared successfully.")

                return _json_response(202, state.jobs.start("prepare_dataset", "scface", run_prep))

            if route == "/api/infer/scface":
                return _json_response(200, state.infer_scface_probe(
                    model_id=body.get("model_id", "partial_seed_2"),
                    split=body.get("split", "test"),
                    probe_relpath=body.get("probe_path", ""),
                    top_k=body.get("top_k", 5),
                    device_name=body.get("device", state.default_device),
                ))

            if route == "/api/infer/custom":
                return _json_response(200, state.infer_custom(
                    model_id=body.get("model_id", "partial_seed_2"),
                    probe_data_url=body.get("probe_image", ""),
                    probe_landmarks=body.get("probe_landmarks"),
                    probe_mode=body.get("probe_mode", "auto"),
                    target_mode=body.get("target_mode", "verify"),
                    gallery_items=body.get("gallery_items"),
                    scface_split=body.get("scface_split", "test"),
                    top_k=body.get("top_k", 5),
                    device_name=body.get("device", state.default_device),
                ))

            return _json_response(404, {"error": f"Unknown endpoint: {route}"})

        return _json_response(405, {"error": f"Method not allowed: {method}"})
    except FileNotFoundError as exc:
        return _json_response(404, {"error": str(exc)})
    except (ValueError, RuntimeError) as exc:
        return _json_response(400, {"error": str(exc)})
    except Exception as exc:
        if os.environ.get("FACEMOE_GUI_DEBUG"):
            traceback.print_exc()
        return _json_response(500, {"error": str(exc)})


def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if os.environ.get("FACEMOE_GUI_DEBUG"):
                super().log_message(fmt, *args)

        def _send(self, status: int, content_type: str, payload: bytes):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self._send(*dispatch_request(state, "GET", self.path))

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            if length < 0 or length > MAX_JSON_BODY_BYTES:
                self._send(*_json_response(400, {"error": "Request body is too large (max 32 MiB)."}))
                return
            body = self.rfile.read(length) if length else b""
            self._send(*dispatch_request(state, "POST", self.path, body))

    return Handler


def find_open_port(host: str, preferred: int, span: int = 20) -> int:
    for port in range(preferred, preferred + span):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise OSError(f"No free port found in range {preferred}..{preferred + span - 1}")


def create_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    weights_root: Path = ROOT / "weights",
    prepared_root: Path = ROOT / "data/prepared",
    results_root: Path = ROOT / "results",
    raw_root: Path = ROOT / "data/SCface_database",
    device: str = "auto",
) -> tuple[ThreadingHTTPServer, AppState]:
    state = AppState(weights_root, prepared_root, results_root, raw_root, default_device=device)
    actual_port = find_open_port(host, port) if port != 0 else 0
    server = ThreadingHTTPServer((host, actual_port), make_handler(state))
    return server, state


def main():
    parser = argparse.ArgumentParser(description="Launch the cross-platform FaceMoE SCface GUI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Preferred port (default: 7860)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Inference device")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/SCface_database")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--download-default", action="store_true", help="Download the best adapted weights before starting if missing")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the web browser")
    args = parser.parse_args()

    if args.download_default:
        default_model = MODEL_CATALOG[0]
        dest = args.weights / default_model["relative_path"]
        if not dest.is_file():
            print(f"Downloading {default_model['name']} from {default_model['url']}...", flush=True)
            download_with_progress(
                default_model["url"],
                dest,
                default_model["sha256"],
                default_model["size_bytes"],
                lambda **kw: print(f"\r  {kw.get('message', '')}", end="", flush=True) if kw.get("message") else None,
            )
            print("", flush=True)

    server, _ = create_server(
        host=args.host,
        port=args.port,
        weights_root=args.weights,
        prepared_root=args.prepared,
        results_root=args.results,
        raw_root=args.raw,
        device=args.device,
    )
    bound_host, bound_port = server.server_address
    url = f"http://{bound_host}:{bound_port}"
    dev = detect_devices()
    hw = dev["gpu_name"] or ("CPU" if dev["torch_available"] else "Results-Only (PyTorch not installed)")
    print("=" * 64, flush=True)
    print("  FaceMoE on SCface — Cross-Platform GUI", flush=True)
    print(f"  URL:      {url}", flush=True)
    print(f"  OS:       {dev['os']} ({dev['machine']}) | Python {dev['python']}", flush=True)
    print(f"  Compute:  {hw} (device={args.device})", flush=True)
    print("  Press Ctrl+C to stop.", flush=True)
    print("=" * 64, flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down FaceMoE GUI...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

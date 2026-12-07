"""Shared protocol, I/O and checkpoint rules."""

import csv
import gc
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import traceback

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SPLITS = {"world": range(1, 44), "dev": range(44, 88), "test": range(88, 131)}
DISTANCES = {1: 4.2, 2: 2.6, 3: 1.0}
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows, fields=None):
    path, rows = Path(path), list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=8192)
def _file_hash(path, size, modified):
    checksum = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def file_hash(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _file_hash(str(path), stat.st_size, stat.st_mtime_ns)


def source_identity():
    paths = sorted(list(ROOT.glob("*.py")) + list((ROOT / "backbones").glob("*.py")))
    paths += [ROOT / p for p in ("pyproject.toml", "uv.lock") if (ROOT / p).is_file()]
    return digest({p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths})


def config_read(path=None):
    config = read_json(path or ROOT / "configs/experiment.json")
    seeds, alignment, training = config["seeds"], config["alignment"], config["training"]
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Configure distinct nonnegative integer seeds")
    target = np.asarray(alignment["template_112"], dtype=float)
    if target.shape != (4, 2) or not np.isfinite(target).all() or alignment["image_size"] != 120:
        raise ValueError("Use a finite four-point template and 120-pixel output")
    if alignment["coordinate_origin"] not in (0, 1) or alignment["interpolation"] not in ("bilinear", "bicubic") or alignment["border"] != "black":
        raise ValueError("Unsupported alignment settings")
    if training["optimizer"] != "AdamW" or training["partial_scope"] not in ("all_moe", "final_stage"):
        raise ValueError("Use AdamW and an explicit partial_scope: all_moe or final_stage")
    if training["num_workers"] != 0 or training["drop_last"]:
        raise ValueError("This resumable protocol uses num_workers=0 and drop_last=false")
    training.setdefault("activation_checkpointing", True)
    if type(training["activation_checkpointing"]) is not bool:
        raise ValueError("activation_checkpointing must be true or false")
    if not 0 <= training["horizontal_flip_probability"] <= 1 or training["weight_decay"] < 0:
        raise ValueError("Invalid augmentation probability or weight decay")
    if training["poly_power"] <= 0 or training["clip_grad_norm"] <= 0 or training["eps"] <= 0:
        raise ValueError("Decay power, clipping threshold and epsilon must be positive")
    if len(training["betas"]) != 2 or not all(0 <= x < 1 for x in training["betas"]):
        raise ValueError("AdamW betas must be in [0,1)")
    if not 0 <= training["cosface_margin"] < 1 or training["cosface_scale"] <= 0:
        raise ValueError("Invalid CosFace margin or scale")
    for name in ("warmup", "partial", "full"):
        stage = config["stages"][name]
        if type(stage["epochs"]) is not int or type(stage["batch_size"]) is not int or stage["epochs"] < 1 or stage["batch_size"] < 2 or stage["lr"] <= 0:
            raise ValueError(f"Invalid epochs, batch size or LR in {name}")
        if type(stage["warmup_epochs"]) is not int or not 0 <= stage["warmup_epochs"] < stage["epochs"] or stage["aux_multiplier"] < 0:
            raise ValueError(f"Invalid warm-up or auxiliary weight in {name}")
    if config["stages"]["warmup"]["aux_multiplier"] != 0:
        raise ValueError("Classifier-only warm-up uses no router auxiliary loss")
    if config["evaluation"] != {"batch_size": config["evaluation"]["batch_size"], "precision": "fp32", "flip_test": False, "tie_rule": "ascending_subject_id"}:
        raise ValueError("Evaluation is FP32, without flips, with the documented identity tie rule")
    if config["evaluation"]["batch_size"] < 1 or config["selection"] != {"metric": "dev_overall_rank1", "ties": "earliest_epoch"}:
        raise ValueError("Use a positive evaluation batch and the Dev Rank-1 selection rule")
    validation = config.setdefault("validation", {"retrieval_temperature": .1})
    temperature = validation["retrieval_temperature"]
    if set(validation) != {"retrieval_temperature"} or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Validation retrieval temperature must be finite and positive")
    if config["execution"] != {"deterministic": True, "tf32": False}:
        raise ValueError("This protocol uses deterministic execution with TF32 disabled")
    memory = config.setdefault("memory", {"headroom_gib": .5, "probe_batches": 2})
    if set(memory) != {"headroom_gib", "probe_batches"} or not np.isfinite(memory["headroom_gib"]) or memory["headroom_gib"] < 0 or type(memory["probe_batches"]) is not int or memory["probe_batches"] < 2:
        raise ValueError("Memory check requires nonnegative headroom and at least two probe batches")
    benchmark = config["benchmark"]
    if benchmark["warmup"] < 1 or benchmark["iterations"] < 2 or not benchmark["subjects"] or not set(benchmark["subjects"]).issubset(SPLITS["dev"]):
        raise ValueError("Benchmark inputs must be declared Development subjects")
    scaler = training["grad_scaler"]
    if scaler["init_scale"] <= 0 or scaler["growth_factor"] <= 1 or not 0 < scaler["backoff_factor"] < 1 or scaler["growth_interval"] < 1:
        raise ValueError("Invalid GradScaler settings")
    return config


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def device_from(value="auto", *, allow_mps=False):
    import torch
    # Training/evaluation keep their existing auto policy; inference can opt in.
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "mps" if allow_mps and torch.backends.mps.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in (("cpu", "cuda", "mps") if allow_mps else ("cpu", "cuda")):
        raise ValueError("Use cpu, cuda:N, auto" + (" or mps" if allow_mps else ""))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Check the installed runtime and driver, or use cpu.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable on this system; select cpu.")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"GPU index {device.index} does not exist")
    return device


def system_memory():
    """Current physical RAM; psutil is a runtime dependency on all OSes."""
    import psutil
    memory = psutil.virtual_memory()
    return {"total_gib": memory.total / 2**30, "available_gib": memory.available / 2**30}


def device_backend(device):
    import torch
    return ("rocm" if torch.version.hip else "cuda") if device.type == "cuda" else device.type


def synchronize_device(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def environment(device=None):
    import importlib.metadata
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
    if sys.platform.startswith("linux") and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                result["cpu"] = line.split(":", 1)[1].strip()
                break
    try:
        result["ram_gib"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 2)
    except (AttributeError, ValueError, OSError):
        try:
            result["ram_gib"] = round(system_memory()["total_gib"], 2)
        except ImportError:
            pass
    for package in ("torch", "torchvision", "numpy", "pillow"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    if "torch" in sys.modules:
        import torch
        result["cuda_build"] = torch.version.cuda
        if torch.version.hip:
            result["rocm_build"] = torch.version.hip
        result["torch_threads"] = torch.get_num_threads()
        result["torch_interop_threads"] = torch.get_num_interop_threads()
        result["cuda_allocator_config"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default")
        if device is not None and device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            result.update(gpu=props.name, gpu_memory_gib=round(props.total_memory / 2**30, 2), compute_capability=[props.major, props.minor])
            try:
                if torch.version.hip:
                    raise OSError("ROCm runtime")
                info = subprocess.run(["nvidia-smi", "--id=" + str(device.index or 0), "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=3, check=True)
                result["driver"] = info.stdout.strip().splitlines()[0]
            except (OSError, subprocess.SubprocessError, IndexError):
                pass
    return result


def execution_identity(device):
    info = environment(device)
    return digest({"device_type": device.type, "environment": info}), info


def run_script(script, arguments):
    """A fresh interpreter releases all CUDA allocations when a GPU job exits."""
    command = [sys.executable, str(ROOT / script), *map(str, arguments)]
    print("Starting " + script + ": " + " ".join(map(str, arguments)), flush=True)
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise RuntimeError(f"{script} exited with status {result.returncode}")


def release_device_memory(device=None):
    """Collect dead Python cycles before returning unused CUDA cache blocks."""
    gc.collect()
    if "torch" in sys.modules:
        import torch
        try:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            if device is not None and device.type == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except RuntimeError:
            if device is None:
                raise
            # A failed accelerator must not prevent an inference CPU retry.


def cuda_memory(device):
    import torch
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    return {"pid": os.getpid(), "total_gib": total/2**30, "free_gib": free/2**30,
            "allocated_gib": torch.cuda.memory_allocated(device)/2**30,
            "reserved_gib": torch.cuda.memory_reserved(device)/2**30,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device)/2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device)/2**30}


def memory_floor(total_parameters, trainable_parameters, classifier_parameters=43*512):
    """FP32 weights + gradients + two AdamW moments, excluding activations."""
    if not 0 <= trainable_parameters <= total_parameters or classifier_parameters < 0:
        raise ValueError("Invalid parameter counts for memory estimate")
    weights = 4*(total_parameters+classifier_parameters)
    gradients_and_moments = 12*(trainable_parameters+classifier_parameters)
    return {"weights_gib": weights/2**30, "gradients_and_moments_gib": gradients_and_moments/2**30,
            "persistent_floor_gib": (weights+gradients_and_moments)/2**30}


def memory_capacity(floor_gib, available_gib, headroom_gib=.5):
    if not all(np.isfinite(x) and x >= 0 for x in (floor_gib, available_gib, headroom_gib)):
        raise ValueError("Memory capacities must be finite and nonnegative")
    if floor_gib+headroom_gib > available_gib:
        return "insufficient"
    return "tight" if available_gib-floor_gib < 2 else "probe_required"


def expected_keys(split, role):
    for sid in SPLITS[split]:
        if role in ("gallery", "train"):
            yield f"{sid:03d}_frontal"
        if role in ("probe", "train"):
            for distance in (1, 2, 3):
                for camera in range(1, 6):
                    yield f"{sid:03d}_cam{camera}_{distance}"


def image_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image path escapes prepared root: {relative}")
    return path


def all_records(root):
    with (Path(root) / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_records(root, split, role):
    if split not in SPLITS or role not in ("gallery", "probe", "train") or (role == "train" and split != "world"):
        raise ValueError("Training uses World only; evaluation uses gallery/probe roles")
    rows = [r for r in all_records(root) if r["split"] == split and (role == "train" or r["role"] == role)]
    keys = [Path(r["path"]).stem for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != set(expected_keys(split, role)):
        raise ValueError(f"Incomplete or duplicate {split}/{role} observations")
    for row, key in zip(rows, keys):
        sid = key.split("_")[0]
        is_gallery = key.endswith("_frontal")
        camera, distance = (0, 0) if is_gallery else (int(key.split("_")[1][3:]), int(key.split("_")[2]))
        if int(sid) not in SPLITS[split] or row["subject_id"] != sid or row["role"] != ("gallery" if is_gallery else "probe") or int(row["camera"]) != camera or int(row["distance"]) != distance:
            raise ValueError(f"Filename and manifest disagree: {row['path']}")
        if not image_path(root, row["path"]).is_file():
            raise FileNotFoundError(image_path(root, row["path"]))
    return sorted(rows, key=lambda r: (r["subject_id"], r["path"]))


def preparation_identity(root, configuration=None):
    root = Path(root)
    metadata = read_json(root / "preparation.json")
    if metadata.get("format_version") != 1:
        raise ValueError("Prepare a fresh dataset with this repository's preprocess.py")
    if configuration is not None and metadata["alignment"] != configuration["alignment"]:
        raise ValueError("Preparation and requested alignment configuration differ")
    rows = []
    for split in SPLITS:
        for role in (("train",) if split == "world" else ("gallery", "probe")):
            rows.extend(read_records(root, split, role))
    if len(all_records(root)) != 2080 or len(rows) != 2080:
        raise ValueError("Manifest must contain exactly the 2,080 protocol images")
    for row in rows:
        if file_hash(image_path(root, row["path"])) != row["sha256"]:
            raise ValueError(f"Prepared image content changed: {row['path']}")
    actual = digest({"alignment": metadata["alignment"], "manifest_sha256": file_hash(root / "manifest.csv")})
    if actual != metadata["dataset_id"]:
        raise ValueError("Preparation metadata or manifest changed")
    return actual


def read_rgb(path):
    with Image.open(path) as image:
        if image.getexif().get(274, 1) != 1:
            raise ValueError(f"Resolve EXIF rotation and landmark coordinates together: {path}")
        return image.convert("RGB")


def image_tensor(path):
    import torch
    image = read_rgb(path)
    if image.size != (120, 120):
        raise ValueError(f"Expected an aligned 120x120 image: {path}")
    pixels = np.array(image, dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).div_(127.5).sub_(1.)


class Faces:
    def __init__(self, root, rows):
        self.root, self.rows = Path(root), rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return image_tensor(image_path(self.root, self.rows[index]["path"]))


def world_imagefolder(root, flip_probability=.5):
    from torchvision.datasets import ImageFolder
    from torchvision.transforms import RandomHorizontalFlip
    rows = read_records(root, "world", "train")
    dataset = ImageFolder(Path(root) / "world", loader=image_tensor, transform=RandomHorizontalFlip(flip_probability))
    expected = {image_path(root, r["path"]) for r in rows}
    if dataset.classes != [f"{sid:03d}" for sid in SPLITS["world"]] or {Path(p).resolve() for p, _ in dataset.samples} != expected:
        raise ValueError("World ImageFolder must contain exactly its 688 manifest images")
    if not np.all(np.bincount(dataset.targets, minlength=43) == 16):
        raise ValueError("Each World identity must have exactly 16 selected images")
    return dataset


def checkpoint_state(path, _seen=None):
    import torch
    path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen or len(seen) >= 4:
        raise ValueError("Cyclic or excessively nested backbone references")
    seen.add(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc):
            raise
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Expected a checkpoint dictionary")
    if "backbone_reference" in payload:
        reference = payload["backbone_reference"]
        source = (path.parent / reference["path"]).resolve()
        if file_hash(source) != reference["sha256"]:
            raise ValueError("Referenced backbone file changed; restore its recorded bytes")
        _, state = checkpoint_state(source, seen)
        return payload, state
    state = payload.get("state_dict_backbone", payload.get("state_dict", payload))
    if not state or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError("Backbone state dictionary must contain named tensors")
    prefixed = [k.startswith("module.") for k in state]
    if any(prefixed) and not all(prefixed):
        raise ValueError("Mixed DataParallel prefixes in backbone state dictionary")
    if all(prefixed):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    return payload, state


def load_model(path, device):
    import torch
    from backbones import get_model
    payload, state = checkpoint_state(path)
    with torch.device("meta"):
        model = get_model()
    model.load_state_dict(state, strict=True, assign=True)
    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise ValueError("Checkpoint left uninitialized backbone tensors")
    return model.to(device).float().eval(), payload


def state_fingerprint(model_or_state):
    import torch
    state = model_or_state.state_dict() if hasattr(model_or_state, "state_dict") else model_or_state
    checksum = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        checksum.update(name.encode())
        checksum.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        checksum.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return checksum.hexdigest()


def save_checkpoint(path, payload):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def convert_checkpoint(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise FileExistsError("Choose a new conversion output, distinct from the source")
    _, state = checkpoint_state(source)
    before = state_fingerprint(state)
    save_checkpoint(destination, {"state_dict_backbone": state, "conversion": {"source_sha256": file_hash(source), "tensor_sha256": before}})
    _, converted = checkpoint_state(destination)
    if state_fingerprint(converted) != before:
        raise RuntimeError("Checkpoint conversion changed tensor content")
    print(f"Converted with identical backbone tensors: {destination}")
    return destination


def parameter_counts(model):
    from backbones.swin_moe import MoEMlp
    total = sum(p.numel() for p in model.parameters())
    experts = inactive = 0
    for module in model.modules():
        if isinstance(module, MoEMlp):
            sizes = [sum(p.numel() for p in expert.parameters()) for expert in module.experts]
            if len(set(sizes)) != 1:
                raise ValueError("Effective active count assumes equally sized experts")
            experts += sum(sizes)
            inactive += (module.num_experts - module.k) * sizes[0]
    return {"total_parameters": total, "expert_parameters": experts,
            "effective_active_parameters_per_token": total - inactive,
            "trainable_backbone_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def require_same(actual, expected, description):
    if actual != expected:
        raise ValueError(f"{description} differs; use the original inputs/settings or a fresh output directory")


def cli_error(parser, callback, *, inference=False):
    try:
        callback()
    except (OSError, ValueError, RuntimeError, MemoryError, FloatingPointError, KeyError) as exc:
        if isinstance(exc, MemoryError) or exc.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower():
            traceback.print_exc()
            print("Inference ran out of RAM or GPU memory. Close other applications, use --batch-size 1, or select --device cpu if sufficient RAM is available." if inference else "CUDA memory exhausted. Close other GPU jobs and run train.py --preflight before resuming.", file=sys.stderr)
        parser.exit(1, f"Error: {exc}\n")
    except ImportError as exc:
        hint = "Install the CPU/CUDA runtime from README.md (including psutil)." if inference else "Install the documented uv cpu/cu128 environment."
        parser.exit(1, f"Missing dependency: {exc}. {hint}\n")

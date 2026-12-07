"""Download inputs, align SCface using four landmarks, or wrap a checkpoint."""

import argparse
from collections import Counter
import http.client
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from common import (SPLITS, cli_error, config_read, convert_checkpoint, digest,
                    environment, expected_keys, file_hash, read_rgb, write_csv,
                    write_json)

WEIGHT_REVISION = "17296be68de1cba76da667cb3a158494c780edb8"
WEIGHT_FILES = {"tinyface": "swin4m_exp_3_k_2_tinyface_full/model.pt", "briar": "swin4m_exp_3_k_2_briar_full/model.pt"}
TINYFACE_SHA256 = "af218f8c5fe78f5c884a4c2ef22276261303797b6aea6f518d83f5e8f5dd6014"
BRIAR_SHA256 = "57087ca1e108ff5e6f59e13295e76e65f6d96e35111690d2c88fc9a474d6363c"
DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/yazkarajih/scface?datasetVersionNumber=1"


def download_file(url, destination, expected_hash=None, attempts=5, *, expected_size=None, progress=None):
    destination = Path(destination)

    def update(**status):
        if progress is not None:
            progress(**status)
        elif status.get("message"):
            print(status["message"], flush=True)

    if destination.is_file():
        checksum = file_hash(destination)
        if expected_hash and checksum != expected_hash:
            raise ValueError(f"SHA-256 mismatch: {destination}. Move it aside and retry.")
        size = destination.stat().st_size
        update(downloaded_bytes=size, total_bytes=size, percent=100., message=f"Using {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(attempts):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
                if response.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or not offset <= int(match[2]) < int(match[3]):
                        raise OSError("Invalid resumed download range")
                    total = int(match[3])
                elif response.status == 200:
                    offset = 0
                    total = int(response.headers.get("Content-Length") or expected_size or 0)
                else:
                    raise OSError(f"Unexpected HTTP status {response.status}")
                update(stage="downloading", downloaded_bytes=offset, total_bytes=total, percent=0.,
                       message=f"Downloading {destination.name}")
                downloaded = offset
                with partial.open("ab" if offset else "wb") as handle:
                    while chunk := response.read(4 * 1024 * 1024):
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if progress is not None:
                            progress(downloaded_bytes=downloaded, total_bytes=total,
                                     percent=min(99.9, 100 * downloaded / total) if total else 0.)
                if total and partial.stat().st_size != total:
                    raise OSError("Incomplete download")
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset and exc.headers.get("Content-Range") == f"bytes */{offset}":
                break
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            error = exc
        except (OSError, http.client.IncompleteRead) as exc:
            error = exc
        if attempt + 1 == attempts:
            raise RuntimeError(f"Download interrupted. Retry to resume {partial}.") from error
        update(message=f"Retrying download ({attempt+2}/{attempts})")
        time.sleep(min(2 ** attempt, 8))
    update(stage="verifying", message=f"Verifying {destination.name}")
    checksum = file_hash(partial)
    if expected_hash and checksum != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {partial}. Remove it and retry.")
    partial.replace(destination)
    size = destination.stat().st_size
    update(downloaded_bytes=size, total_bytes=size, percent=100., message=f"Saved {destination}")
    return destination


def download_weights(kind, weights):
    url = f"https://huggingface.co/kartiknarayan/FaceMoE/resolve/{WEIGHT_REVISION}/{WEIGHT_FILES[kind]}"
    output = Path(weights) / kind / "model.pt"
    download_file(url, output, TINYFACE_SHA256 if kind == "tinyface" else BRIAR_SHA256)
    write_json(output.parent / "download.json", {"kind": kind, "url": url, "revision": WEIGHT_REVISION, "sha256": file_hash(output)})
    return output


def download_data(data):
    data = Path(data)
    target = data / "SCface_database"
    if target.exists():
        print(f"Using {target}")
        return target
    archive = download_file(DATA_URL, data / "scface.zip")
    temporary = Path(tempfile.mkdtemp(prefix=".extracting-", dir=data))
    try:
        with zipfile.ZipFile(archive) as source:
            for entry in source.infolist():
                if not (temporary / entry.filename).resolve().is_relative_to(temporary.resolve()):
                    raise ValueError("Dataset ZIP contains an invalid path")
                if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Dataset ZIP must not contain symlinks")
            source.extractall(temporary)
        candidates = [p for p in [temporary] + list(temporary.rglob("*")) if p.is_dir() and (p / "mugshot_frontal_cropped_all").is_dir()]
        if len(candidates) != 1:
            raise ValueError("Expected one SCface root containing mugshot_frontal_cropped_all")
        shutil.move(str(candidates[0]), target)
        write_json(data / "dataset_download.json", {"url": DATA_URL, "sha256": file_hash(archive), "version": 1})
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f"Extracted {target}", flush=True)
    return target


def read_annotations(path):
    result = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 9:
            raise ValueError(f"{path}:{number}: expected name and eight x/y coordinates")
        key = Path(fields[0].replace("\\", "/")).stem.lower()
        points = np.asarray(fields[1:], dtype=np.float64).reshape(4, 2)
        if key in result or not np.isfinite(points).all():
            raise ValueError(f"{path}:{number}: duplicate name or nonfinite landmarks")
        result[key] = points
    return result


def similarity(points, target):
    points, target = np.asarray(points, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if points.shape != (4, 2) or target.shape != (4, 2) or not np.isfinite(points).all() or not np.isfinite(target).all():
        raise ValueError("Four finite landmark pairs are required")
    points = points.copy()
    points[:2] = points[:2][np.argsort(points[:2, 0])]
    if np.linalg.norm(points[0] - points[1]) < 1 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("Degenerate face landmarks")
    source_mean, target_mean = points.mean(axis=0), target.mean(axis=0)
    u, v = points - source_mean, target - target_mean
    denominator = float(np.sum(u*u))
    a = float(np.sum(u*v)) / denominator
    b = float(np.sum(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0])) / denominator
    linear = np.array([[a, -b], [b, a]])
    matrix = np.column_stack([linear, target_mean - linear @ source_mean])
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:, :2]) <= 0:
        raise ValueError("Alignment must have positive scale and no reflection")
    return matrix


def project(points, matrix):
    return np.column_stack([points, np.ones(len(points))]) @ matrix.T


def warp(image, matrix, interpolation="bilinear"):
    inverse = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))[:2]
    # Landmarks use integer pixel centres; Pillow samples with corner coordinates.
    inverse[:, 2] += .5 - inverse[:, :2] @ np.array([.5, .5])
    resample = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC}[interpolation]
    return image.transform((120, 120), Image.Transform.AFFINE, tuple(inverse.ravel()), resample=resample, fillcolor=(0, 0, 0))


def image_index(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    images = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            key = path.stem.lower()
            if key in images:
                raise ValueError(f"Duplicate source image: {key}")
            images[key] = path
    return images


def source_index(raw):
    result = image_index(raw / "mugshot_frontal_cropped_all")
    if (raw / "surveillance_cameras_all").is_dir():
        result.update(image_index(raw / "surveillance_cameras_all"))
    else:
        for distance in (1, 2, 3):
            for camera in range(1, 6):
                part = image_index(raw / f"surveillance_cameras_distance_{distance}" / f"cam_{camera}")
                if result.keys() & part.keys():
                    raise ValueError("Duplicate source images across camera/distance folders")
                result.update(part)
    return result


def landmark_sources(raw):
    all_path = raw / "all.txt"
    combined = read_annotations(all_path) if all_path.is_file() else {}
    sources = {"all": (all_path, combined)}
    for name in ["mugshot_frontal_cropped"] + [f"distance{d}_cam{c}" for d in (1, 2, 3) for c in range(1, 6)]:
        path = raw / f"{name}.txt"
        if path.is_file():
            sources[name] = (path, read_annotations(path))
    if not any(values for _, values in sources.values()):
        raise FileNotFoundError("No SCface landmark annotations found")
    return sources


def qa_panel(image, aligned, points, matrix, key):
    canvas = Image.new("RGB", (480, 270), "white")
    scale = min(240 / image.width, 240 / image.height)
    original = image.resize((round(image.width * scale), round(image.height * scale)))
    cropped = aligned.resize((240, 240), Image.Resampling.NEAREST)
    for view, ps in ((original, points * scale), (cropped, project(points, matrix) * 2)):
        draw = ImageDraw.Draw(view)
        for point, color in zip(ps, ("red", "lime", "cyan", "yellow")):
            x, y = point
            draw.ellipse((x-3, y-3, x+3, y+3), outline=color, width=2)
    canvas.paste(original, (0, 30))
    canvas.paste(cropped, (240, 30))
    ImageDraw.Draw(canvas).text((6, 5), key, fill="black")
    return canvas


def prepare(raw, output, configuration):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    if raw == output or raw in output.parents or output in raw.parents:
        raise ValueError("Raw and prepared directories must be separate")
    if output.exists():
        raise FileExistsError(f"Prepared output exists; reuse it or choose another path: {output}")
    settings = configuration["alignment"]
    target = np.asarray(settings["template_112"], dtype=np.float64) * (120 / 112)
    images, annotations = source_index(raw), landmark_sources(raw)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".preparing-", dir=output.parent))
    rows, outside, panels, residuals = [], [], [], []
    try:
        for split in SPLITS:
            for key in expected_keys(split, "train"):
                if key not in images:
                    raise FileNotFoundError(f"Missing selected source: {key}")
                sid = key.split("_")[0]
                gallery = key.endswith("_frontal")
                camera, distance = (0, 0) if gallery else (int(key.split("_")[1][3:]), int(key.split("_")[2]))
                group = "mugshot_frontal_cropped" if gallery else f"distance{distance}_cam{camera}"
                annotation_path, selected = annotations.get(group, annotations["all"])
                if key not in selected:
                    raise ValueError(f"Missing selected landmarks: {key} in {annotation_path}")
                if key in annotations["all"][1] and not np.allclose(selected[key], annotations["all"][1][key], rtol=0, atol=1e-6):
                    raise ValueError(f"Subset and all.txt landmarks disagree: {key}; resolve source coordinate frames")
                points = selected[key].copy() - settings["coordinate_origin"]
                points[:2] = points[:2][np.argsort(points[:2, 0])]
                image = read_rgb(images[key])
                if (points < 0).any() or (points[:, 0] >= image.width).any() or (points[:, 1] >= image.height).any():
                    raise ValueError(f"Landmarks outside source image: {key}; check annotation pairing and origin")
                matrix = similarity(points, target)
                aligned = warp(image, matrix, settings["interpolation"])
                relative = Path("world") / sid / f"{key}.png" if split == "world" else Path(split) / ("gallery" if gallery else "probe") / f"{key}.png"
                destination = temporary / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                aligned.save(destination)
                mapped = project(points, matrix)
                residual = float(np.sqrt(np.mean(np.sum((mapped-target)**2, axis=1))))
                residuals.append(residual)
                rows.append({"path": relative.as_posix(), "subject_id": sid, "split": split,
                             "role": "gallery" if gallery else "probe", "camera": camera, "distance": distance,
                             "sha256": file_hash(destination), "source": images[key].relative_to(raw).as_posix(),
                             "source_sha256": file_hash(images[key]), "annotation": annotation_path.relative_to(raw).as_posix(),
                             "landmark_rms_pixels": residual})
                for name, point in zip(("left_eye", "right_eye", "nose", "mouth"), mapped):
                    if (point < 0).any() or (point >= 120).any():
                        outside.append({"image": key, "landmark": name, "xy": point.tolist()})
                if sid in {"001", "022", "043", "044", "066", "087"}:
                    panels.append(qa_panel(image, aligned, points, matrix, key))
        write_csv(temporary / "manifest.csv", rows)
        for start in range(0, len(panels), 8):
            selected = panels[start:start+8]
            sheet = Image.new("RGB", (960, 270*((len(selected)+1)//2)), "white")
            for i, panel in enumerate(selected):
                sheet.paste(panel, ((i % 2)*480, (i//2)*270))
            (temporary / "preview").mkdir(exist_ok=True)
            sheet.save(temporary / "preview" / f"world_dev_{start//8+1:02d}.jpg")
        metadata = {"format_version": 1, "images": len(rows), "partition_images": dict(Counter(r["split"] for r in rows)),
                    "alignment": settings, "target_120": target.tolist(), "outside_landmarks": outside,
                    "landmark_rms_pixels": {"mean": float(np.mean(residuals)), "max": float(np.max(residuals))},
                    "annotation_sha256": {p.name: file_hash(p) for p, values in annotations.values() if values},
                    "environment": environment()}
        metadata["dataset_id"] = digest({"alignment": settings, "manifest_sha256": file_hash(temporary / "manifest.csv")})
        write_json(temporary / "preparation.json", metadata)
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(f"Prepared {len(rows)} images at {output}; {len(outside)} transformed landmarks outside the canvas", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--download", choices=["data", "tinyface", "briar", "all"])
    action.add_argument("--convert-checkpoint", type=Path, metavar="SOURCE")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Download directory")
    parser.add_argument("--weights", type=Path, default=Path("weights"), help="Download directory")
    parser.add_argument("--raw", type=Path, default=Path("data/SCface_database"))
    parser.add_argument("--output", type=Path, help="Prepared directory or converted .pt file")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()

    def run():
        if args.download:
            if args.download in ("data", "all"):
                download_data(args.data)
            for kind in ("tinyface", "briar") if args.download == "all" else [args.download]:
                if kind in WEIGHT_FILES:
                    download_weights(kind, args.weights)
        elif args.convert_checkpoint:
            if not args.output:
                raise ValueError("Conversion requires --output weights/.../checkpoint_gpu_0.pt")
            convert_checkpoint(args.convert_checkpoint, args.output)
        else:
            prepare(args.raw, args.output or Path("data/prepared"), config_read(args.config))
    cli_error(parser, run)


if __name__ == "__main__":
    main()

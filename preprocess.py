"""Download SCface/weights, or align and split SCface into World, Dev, and Test."""

import argparse
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import cv2
import numpy as np
import torch


SPLITS = {"world": range(1, 44), "dev": range(44, 88), "test": range(88, 131)}
WEIGHTS_URL = (
    "https://huggingface.co/kartiknarayan/FaceMoE/resolve/"
    "17296be68de1cba76da667cb3a158494c780edb8/"
    "swin4m_exp_3_k_2_tinyface_full/model.pt"
)
DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/yazkarajih/scface?datasetVersionNumber=1"


def align_image(path, landmarks):
    """Align the two annotated eyes to the ArcFace eye positions at 120px."""
    source = np.array(landmarks[:4], dtype=np.float32).reshape(2, 2)
    target = np.array([[38.2946, 51.6963], [73.5318, 51.5014]]) * (120 / 112)
    u = source[1] - source[0]
    v = target[1] - target[0]
    a = np.dot(u, v) / np.dot(u, u)
    b = (u[0] * v[1] - u[1] * v[0]) / np.dot(u, u)
    matrix = np.array([[a, -b, 0], [b, a, 0]], dtype=np.float32)
    matrix[:, 2] = target[0] - matrix[:, :2] @ source[0]
    return cv2.warpAffine(cv2.imread(str(path)), matrix, (120, 120), flags=cv2.INTER_CUBIC)


def image_tensor(path):
    """Read a prepared face as RGB CHW, normalized to [-1, 1]."""
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (120, 120):
        raise ValueError(f"Expected a prepared 120x120 face: {path}")
    return torch.from_numpy(image).permute(2, 0, 1).float() / 127.5 - 1


def split_paths(data, split):
    """One frontal gallery image and 15 visible-light probes per identity."""
    subjects = list(SPLITS[split])
    gallery = [data / split / f"{s:03d}" / f"{s:03d}_frontal.png" for s in subjects]
    probes = [
        data / split / f"{s:03d}" / f"{s:03d}_cam{camera}_{distance}.png"
        for distance in (1, 2, 3)
        for s in subjects
        for camera in range(1, 6)
    ]
    return gallery, probes, subjects


def download(target):
    if target in ("weights", "all"):
        Path("weights").mkdir(exist_ok=True)
        print("Downloading TinyFace weights (1.86 GB)...", flush=True)
        urlretrieve(WEIGHTS_URL, "weights/model.pt")
        print("Saved weights/model.pt")
    if target in ("data", "all"):
        Path("data").mkdir(exist_ok=True)
        print("Downloading SCface (1.55 GB)...", flush=True)
        urlretrieve(DATA_URL, "data/scface.zip")
        with ZipFile("data/scface.zip") as archive:
            archive.extractall("data")
        Path("data/scface.zip").unlink()
        print("Extracted data/SCface_database")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", choices=["data", "weights", "all"], help="Download and exit")
    parser.add_argument("--data", type=Path, default=Path("data/SCface_database"))
    parser.add_argument("--output", type=Path, default=Path("data/aligned"))
    parser.add_argument("--split", choices=["all", *SPLITS], default="all")
    parser.add_argument("--unaligned", action="store_true", help="Direct resize for the ablation")
    args = parser.parse_args()
    if args.download:
        download(args.download)
        return
    if args.unaligned and args.output == Path("data/aligned"):
        parser.error("Use --output data/unaligned with --unaligned to keep aligned inputs separate.")

    # Coordinates in all.txt correspond to the cropped frontal mugshots.
    images = {
        p.stem: p
        for folder in ("mugshot_frontal_cropped_all", "surveillance_cameras_all")
        for p in (args.data / folder).iterdir() if p.is_file()
    }
    annotations = {}
    if not args.unaligned:
        rows = np.loadtxt(args.data / "all.txt", dtype=str)
        annotations = {row[0]: row[1:].astype(float) for row in rows}

    splits = SPLITS if args.split == "all" else [args.split]
    for split in splits:
        gallery, probes, _ = split_paths(args.output, split)
        for destination in gallery + probes:
            source = images[destination.stem]
            image = (
                cv2.resize(cv2.imread(str(source)), (120, 120), interpolation=cv2.INTER_CUBIC)
                if args.unaligned else align_image(source, annotations[source.stem])
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), image):
                raise OSError(f"Could not save {destination}")
        print(f"Saved {len(gallery) + len(probes)} {split} images to {args.output / split}")


if __name__ == "__main__":
    main()

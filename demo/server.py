"""Serve DistanceID locally and run FaceMoE on uploaded photos or camera frames."""

import argparse
import base64
import hashlib
import io
import json
import mimetypes
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

# Reuse the course code without creating __pycache__ outside demo/.
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO.parent))
DETECTOR = DEMO / "models/face_detection_yunet_2023mar.onnx"
DETECTOR_REVISION = "d4938dfc9d4ec5d098bfa33e98b3f3345a236586"
DETECTOR_BASE = f"https://huggingface.co/opencv/opencv_zoo/resolve/{DETECTOR_REVISION}/models/face_detection_yunet/"
DETECTOR_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def download_detector():
    print("Downloading the YuNet detector (about 233 KB)...", flush=True)
    data = urllib.request.urlopen(DETECTOR_BASE + DETECTOR.name, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != DETECTOR_SHA256:
        raise ValueError("YuNet download did not match its expected SHA-256")
    license_text = urllib.request.urlopen(DETECTOR_BASE + "LICENSE", timeout=30).read()
    DETECTOR.parent.mkdir(parents=True, exist_ok=True)
    temporary = DETECTOR.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(DETECTOR)
    (DETECTOR.parent / "YUNET_LICENSE.txt").write_bytes(license_text)
    print(f"Saved {DETECTOR}", flush=True)


def image_data(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()


class FaceEngine:
    def __init__(self, checkpoint, device):
        self.checkpoint = checkpoint.resolve()
        self.device_name = device
        self.model = None
        self.detector = None
        self.model_id = None
        self.info = {}
        self.attempted = None
        self.message = "Waiting for a checkpoint."
        # OpenCV's detector and the GPU model are shared by all request threads.
        self.lock = threading.Lock()

    def status(self):
        with self.lock:
            if self.model is None:
                if not self.checkpoint.is_file():
                    self.message = f"Checkpoint missing. Place best.pt at {self.checkpoint}"
                elif not DETECTOR.is_file():
                    self.message = "Detector missing. Run: python demo/server.py --download-detector"
                else:
                    signature = (self.checkpoint.stat().st_size, self.checkpoint.stat().st_mtime_ns,
                                 DETECTOR.stat().st_mtime_ns)
                    # Retry when a missing/replaced checkpoint appears, not on every poll after a load error.
                    if signature != self.attempted:
                        self.attempted = signature
                        try:
                            self.load()
                        except Exception as error:
                            self.message = f"Could not load model: {error}. Restart after fixing the setup."
                            traceback.print_exc()
            return {"ready": self.model is not None, "message": self.message,
                    "model_id": self.model_id, "checkpoint": self.checkpoint.name, **self.info}

    def load(self):
        import cv2
        import torch
        from common import config_read, device_from, file_hash, load_model, seed_everything

        if tuple(map(int, cv2.__version__.split(".")[:2])) < (4, 8):
            raise RuntimeError("YuNet needs OpenCV 4.8 or newer; install demo/requirements.txt")
        self.settings = config_read()["alignment"]
        self.device = device_from(self.device_name)
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        seed_everything(0)
        detector = cv2.FaceDetectorYN.create(str(DETECTOR), "", (320, 320), 0.8, 0.3, 5000)
        print(f"Loading FaceMoE from {self.checkpoint} on {self.device}...", flush=True)
        model, payload = load_model(self.checkpoint, self.device)
        metadata = payload.get("metadata", {})
        if metadata.get("stage") == "warmup":
            raise ValueError("Use an adapted best.pt or a pretrained model.pt, not a classifier warm-up")
        self.info = {"device": str(self.device), "stage": metadata.get("stage", "pretrained"),
                     "seed": metadata.get("seed"), "epoch": metadata.get("epoch")}
        del payload
        self.model_id = file_hash(self.checkpoint)
        self.detector = detector
        self.model = model.requires_grad_(False).eval()
        self.message = f"FaceMoE ready on {self.device}."
        print(self.message, flush=True)

    def prepare_faces(self, encoded, aligned=False):
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
        from preprocess import similarity, warp

        # Browser uploads are data URLs. EXIF orientation is applied before detection.
        raw = base64.b64decode(encoded.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if aligned:
            if image.size != (120, 120):
                raise ValueError("Already-aligned images must be exactly 120 × 120 pixels")
            return [image], [[0., 0., 1., 1.]]

        pixels = np.asarray(image)
        scale = min(1., 960 / max(width, height))
        bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        if scale < 1:
            bgr = cv2.resize(bgr, (round(width * scale), round(height * scale)))
        self.detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, detected = self.detector.detect(bgr)
        if detected is None:
            return [], []
        target = np.asarray(self.settings["template_112"], dtype=np.float64) * (120 / 112)
        crops, boxes = [], []
        # YuNet: bbox, two eyes, nose, two mouth corners, detection score.
        # Process up to eight faces, starting with the largest; keep one request bounded.
        for face in sorted(detected, key=lambda row: -float(row[2] * row[3]))[:8]:
            landmarks = face[4:14].reshape(5, 2).astype(np.float64) / scale
            points = np.vstack([landmarks[:3], landmarks[3:].mean(axis=0)])
            matrix = similarity(points, target)
            crops.append(warp(image, matrix, self.settings["interpolation"]))
            x, y, w, h = face[:4].astype(float) / scale
            left, top = max(0., x / width), max(0., y / height)
            right, bottom = min(1., (x + w) / width), min(1., (y + h) / height)
            boxes.append([left, top, right - left, bottom - top])
        return crops, boxes

    def embed(self, crops):
        import numpy as np
        import torch
        from torch.nn import functional as F

        if not crops:
            return np.empty((0, 512), dtype=np.float32), 0.
        values = np.stack([np.asarray(crop, dtype=np.float32) for crop in crops])
        inputs = torch.from_numpy(values).permute(0, 3, 1, 2).div_(127.5).sub_(1.).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            features = self.model(inputs).float()
            if features.shape != (len(crops), 512) or not torch.isfinite(features).all() or (features.norm(dim=1) <= 1e-12).any():
                raise ValueError("Model returned invalid face embeddings")
            features = F.normalize(features, dim=1)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        model_ms = (time.perf_counter() - start) * 1000
        return features.cpu().numpy(), model_ms

    def enroll(self, request):
        start = time.perf_counter()
        crops, boxes = self.prepare_faces(request["image"], request.get("aligned", False))
        if len(crops) != 1:
            raise ValueError("Use a reference photo with exactly one clearly visible face")
        embeddings, model_ms = self.embed(crops)
        return {"embedding": embeddings[0].tolist(), "thumbnail": image_data(crops[0]),
                "box": boxes[0], "model_id": self.model_id, "model_ms": model_ms,
                "processing_ms": (time.perf_counter() - start) * 1000}

    def match(self, request):
        import numpy as np

        start = time.perf_counter()
        gallery = request["gallery"]
        if not gallery:
            raise ValueError("Add at least one gallery identity first")
        if any(person["model_id"] != self.model_id for person in gallery):
            raise ValueError("The model changed. Re-enroll your gallery before matching")
        vectors = np.asarray([person["embedding"] for person in gallery], dtype=np.float32)
        if vectors.shape != (len(gallery), 512) or not np.isfinite(vectors).all():
            raise ValueError("Gallery embeddings must contain 512 finite values per identity")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms <= 1e-12).any():
            raise ValueError("A gallery embedding is empty; re-enroll that identity")
        vectors /= norms
        threshold = request.get("threshold")
        if threshold is not None and (not isinstance(threshold, (int, float)) or not -1 <= threshold <= 1):
            raise ValueError("Cosine threshold must be between -1 and 1")
        crops, boxes = self.prepare_faces(request["image"], request.get("aligned", False))
        embeddings, model_ms = self.embed(crops)
        scores = np.clip(embeddings @ vectors.T, -1, 1)
        faces = []
        # Stable ties use the gallery's order, which is the enrollment order in this demo.
        for crop, box, row in zip(crops, boxes, scores):
            order = np.argsort(-row, kind="stable")[:5]
            matches = [{"id": gallery[i]["id"], "name": gallery[i]["name"], "cosine": float(row[i])} for i in order]
            state = "candidate" if threshold is None else "recognized" if matches[0]["cosine"] >= threshold else "unknown"
            faces.append({"box": box, "thumbnail": image_data(crop), "matches": matches, "state": state})
        return {"faces": faces, "threshold": threshold, "model_id": self.model_id,
                "model_ms": model_ms, "processing_ms": (time.perf_counter() - start) * 1000}


class Handler(BaseHTTPRequestHandler):
    def send_json(self, value, status=200):
        data = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/status":
            self.send_json(self.server.engine.status())
            return
        # Serve only the website assets. Checkpoints, source, and environments stay private.
        assets = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js",
                  "/style.css": "style.css", "/icon.svg": "icon.svg"}
        if path not in assets:
            self.send_error(404)
            return
        file = DEMO / assets[path]
        data = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(file)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/enroll", "/api/match"):
            self.send_json({"error": "Unknown API route"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 20 * 1024 * 1024:
                self.send_json({"error": "Choose an image under 20 MB"}, 413)
                return
            request = json.loads(self.rfile.read(length))
            engine = self.server.engine
            status = engine.status()
            if not status["ready"]:
                self.send_json({"error": status["message"]}, 503)
                return
            with engine.lock:
                result = engine.enroll(request) if path == "/api/enroll" else engine.match(request)
            self.send_json(result)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, KeyError, TypeError, IndexError, OSError) as error:
            self.send_json({"error": str(error)}, 400)
        except Exception as error:
            traceback.print_exc()
            self.send_json({"error": f"Inference failed: {error}"}, 500)

    def log_message(self, format, *args):
        # Do not flood the terminal with the frontend's readiness polling.
        if urlsplit(self.path).path != "/api/status":
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEMO / "models/best.pt")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--download-detector", action="store_true", help="Download YuNet and exit")
    args = parser.parse_args()
    if args.download_detector:
        download_detector()
        return
    engine = FaceEngine(args.checkpoint, args.device)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as error:
        parser.exit(1, f"Could not start server: {error}. Stop the old preview server or choose --port 8001.\n")
    server.engine = engine
    print(f"DistanceID: http://localhost:{args.port} (Ctrl+C to stop)", flush=True)
    print(f"Checkpoint: {engine.checkpoint}", flush=True)
    print(engine.status()["message"], flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping DistanceID.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

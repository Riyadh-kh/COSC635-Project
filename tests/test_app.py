"""Tests for the cross-platform GUI server, alignment API, and launchers."""

from __future__ import annotations

import base64
import hashlib
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common  # noqa: E402
from app import server as gui_server  # noqa: E402


def _make_png_data_url(width: int, height: int, color=(60, 120, 180)) -> str:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class AppServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmp_root = Path(cls.tmp.name)
        cls.weights_dir = cls.tmp_root / "weights"
        cls.weights_dir.mkdir(parents=True)
        cls.prepared_dir = cls.tmp_root / "prepared"
        cls.raw_dir = cls.tmp_root / "raw"
        cls.state = gui_server.AppState(
            weights_root=cls.weights_dir,
            prepared_root=cls.prepared_dir,
            results_root=ROOT / "results",
            raw_root=cls.raw_dir,
            default_device="cpu",
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _get(self, path: str):
        return gui_server.dispatch_request(self.state, "GET", path)

    def _post_json(self, path: str, payload: dict):
        status, ctype, raw = gui_server.dispatch_request(
            self.state, "POST", path, json.dumps(payload).encode("utf-8")
        )
        self.assertIn("application/json", ctype)
        return status, json.loads(raw.decode("utf-8"))

    def test_app_folder_does_not_alter_pipeline_source_identity(self):
        # common.source_identity() only hashes top-level *.py, backbones/*.py, pyproject.toml, uv.lock.
        top_py = {p.name for p in ROOT.glob("*.py")}
        self.assertEqual(top_py, {"common.py", "evaluate.py", "inference.py", "preprocess.py", "train.py"})
        before = common.source_identity()
        self.assertEqual(len(before), 64)

    def test_shell_launchers_use_lf_line_endings(self):
        for rel in ("app/run.sh", "app/run.command"):
            data = (ROOT / rel).read_bytes()
            self.assertNotIn(b"\r", data, f"{rel} must use Unix LF line endings")
            self.assertTrue(data.startswith(b"#!/usr/bin/env bash\n"))
        self.assertTrue((ROOT / "app/run.bat").is_file())

    def test_index_and_status_endpoints(self):
        status, ctype, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"FaceMoE on SCface", body)

        status, _, raw = self._get("/api/status")
        self.assertEqual(status, 200)
        payload = json.loads(raw.decode("utf-8"))
        self.assertIn("all", payload["suites"])
        ids = [c["id"] for c in payload["checkpoints"]]
        self.assertEqual(ids[:3], ["partial_seed_2", "tinyface", "briar"])
        self.assertIn("/releases/latest/download/partial_seed_2_best.pt", payload["checkpoints"][0]["url"])

    def test_http_can_open_and_stop_the_app(self):
        with gui_server.create_server(port=0, weights_root=self.weights_dir)[0] as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
            try:
                connection.request("GET", "/")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(b"Stop app", response.read())
                headers = {"Content-Type": "application/json", "Origin": "https://example.invalid"}
                connection.request("POST", "/api/stop", "{}", headers)
                response = connection.getresponse()
                self.assertEqual(response.status, 403)
                response.read()
                headers.pop("Origin")
                connection.request("POST", "/api/stop", "{}", headers)
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read()), {"stopped": True})
                worker.join(timeout=4)
                self.assertFalse(worker.is_alive())
            finally:
                connection.close()
                if worker.is_alive():
                    server.shutdown()
                    worker.join()

    def test_browser_retries_automatic_accelerator_failure_on_cpu(self):
        gpu = SimpleNamespace(type="mps")
        cpu = SimpleNamespace(type="cpu")
        with patch.object(gui_server, "resolve_torch_device", return_value=gpu), \
             patch.object(common, "release_device_memory"), \
             patch.object(self.state, "_ensure_model_locked", side_effect=[(None, gpu), (None, cpu)]) as load:
            def calculate(model, device):
                if device is gpu:
                    raise NotImplementedError("unavailable operator")
                return "embedding"

            device, result, warning = self.state._run_inference(Path("fake.pt"), "auto", calculate)
            self.assertIs(device, cpu)
            self.assertEqual(result, "embedding")
            self.assertIn("Retried on CPU", warning)
            self.assertEqual([call.args[1] for call in load.call_args_list], ["auto", "cpu"])

    def test_results_explorer_reads_recorded_suite(self):
        status, _, raw = self._get("/api/results?suite=all&split=test")
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        by_name = {m["name"]: m for m in data["models"]}
        self.assertIn("partial_seed_2", by_name)
        self.assertIn("zero_shot", by_name)
        self.assertAlmostEqual(by_name["partial_seed_2"]["metrics"]["overall"]["rank1_percent"], 99.84496124, places=4)
        self.assertEqual(by_name["partial_seed_2"]["error_count"], 1)
        self.assertGreater(len(data["training_plots"]), 0)
        self.assertGreater(len(data["routing_plots"]), 0)
        self.assertIn("partial", data["seed_summaries"])

    def test_results_file_serves_svg_and_blocks_traversal(self):
        status, ctype, raw = self._get("/api/results/file?suite=all&path=plots/partial_dev_rank1_percent.svg")
        self.assertEqual(status, 200)
        self.assertIn("image/svg+xml", ctype)
        self.assertIn(b"<svg", raw)

        status, _, _ = self._get("/api/results/file?suite=all&path=../../common.py")
        self.assertEqual(status, 400)

    def test_align_endpoint_supports_four_landmarks_and_passthrough(self):
        status, res = self._post_json("/api/align", {
            "image": _make_png_data_url(200, 200),
            "landmarks": [[70, 80], [130, 80], [100, 115], [100, 150]],
        })
        self.assertEqual(status, 200)
        self.assertEqual(res["meta"]["alignment"], "four_landmark_similarity")
        self.assertTrue(res["preview"].startswith("data:image/png;base64,"))
        decoded = gui_server.decode_data_url_image(res["preview"])
        self.assertEqual(decoded.size, (120, 120))

        status, res2 = self._post_json("/api/align", {"image": _make_png_data_url(120, 120)})
        self.assertEqual(status, 200)
        self.assertEqual(res2["meta"]["alignment"], "native_120x120")

    def test_download_with_progress_verifies_sha256(self):
        class FakeResponse(io.BytesIO):
            status = 200
            headers = {"Content-Length": "12"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        payload = b"facemoe-test"
        expected = hashlib.sha256(payload).hexdigest()
        updates = []
        dest = self.tmp_root / "dl" / "model.pt"
        with patch("urllib.request.urlopen", return_value=FakeResponse(payload)):
            gui_server.download_with_progress("https://example.invalid/m.pt", dest, expected, len(payload), lambda **kw: updates.append(kw))
        self.assertEqual(dest.read_bytes(), payload)
        self.assertTrue(any(u.get("stage") == "verifying" for u in updates))

        bad_dest = self.tmp_root / "dl" / "bad.pt"
        with patch("urllib.request.urlopen", return_value=FakeResponse(payload)):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                gui_server.download_with_progress("https://example.invalid/m.pt", bad_dest, "0" * 64, len(payload), lambda **kw: None)

    def test_custom_inference_endpoint_ranks_matches(self):
        fake_ckpt = self.weights_dir / "all/partial/seed_2/best.pt"
        fake_ckpt.parent.mkdir(parents=True, exist_ok=True)
        fake_ckpt.write_bytes(b"stub")
        embs = [
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
        ]

        def fake_embed(model, device, image, capture_routing=True):
            vec = embs.pop(0)
            routing = {
                "mean_fractions": [0.33, 0.34, 0.33],
                "layers": [{"layer": "layers.0.blocks.0", "fractions": [0.33, 0.34, 0.33]}],
            } if capture_routing else {}
            return vec, 12.5, routing

        with patch.object(gui_server, "torch_available", return_value=True), \
             patch.object(self.state, "_ensure_model_locked", return_value=(object(), "cpu")), \
             patch.object(self.state, "_embed_single_pil_locked", side_effect=fake_embed):
            status, res = self._post_json("/api/infer/custom", {
                "model_id": "partial_seed_2",
                "probe_image": _make_png_data_url(120, 120, (200, 50, 50)),
                "target_mode": "verify",
                "gallery_items": [
                    {"label": "Person_A", "image": _make_png_data_url(120, 120, (10, 10, 10))},
                    {"label": "Person_B", "image": _make_png_data_url(120, 120, (200, 50, 50))},
                ],
                "top_k": 2,
            })
        self.assertEqual(status, 200)
        self.assertEqual(res["matches"][0]["label"], "Person_B")
        self.assertAlmostEqual(res["matches"][0]["cosine"], 1.0, places=5)
        self.assertEqual(res["matches"][1]["label"], "Person_A")
        self.assertAlmostEqual(res["matches"][1]["cosine"], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()

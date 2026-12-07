"""Protocol/integrity tests; Torch checks run when the cpu/cu128 extra is installed."""

import contextlib
import copy
import csv
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

import common
import evaluate
import preprocess

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


class PreparedFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.raw, cls.prepared = cls.root / "raw", cls.root / "prepared"
        (cls.raw / "mugshot_frontal_cropped_all").mkdir(parents=True)
        (cls.raw / "surveillance_cameras_all").mkdir()
        cls.config = common.config_read()
        pixels = np.zeros((24, 24, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(24, dtype=np.uint8)[None, :]*10
        pixels[:, :, 1] = np.arange(24, dtype=np.uint8)[:, None]*10
        pixels[7:13, 2:6, 2] = 240
        image, annotations, subsets = Image.fromarray(pixels), [], {}
        for split in common.SPLITS:
            for key in common.expected_keys(split, "train"):
                is_gallery = key.endswith("_frontal")
                folder = "mugshot_frontal_cropped_all" if is_gallery else "surveillance_cameras_all"
                image.save(cls.raw / folder / f"{key}.jpg")
                row = f"{key} 6 8 18 8 12 13 12 18"
                annotations.append(row)
                group = "mugshot_frontal_cropped" if is_gallery else f"distance{key[-1]}_cam{key.split('_')[1][3:]}"
                subsets.setdefault(group, []).append(row)
        (cls.raw / "all.txt").write_text("\n".join(annotations))
        for group, rows in subsets.items():
            (cls.raw / f"{group}.txt").write_text("\n".join(rows))
        with contextlib.redirect_stdout(io.StringIO()):
            preprocess.prepare(cls.raw, cls.prepared, cls.config)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()


class AlignmentTests(unittest.TestCase):
    def test_four_point_fit_recovers_similarity_and_minimizes_residual(self):
        source = np.array([[20, 25], [62, 30], [40, 45], [42, 70]], dtype=float)
        theta, scale = .23, 1.14
        linear = scale*np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        expected = np.column_stack([linear, [5, -3]])
        target = preprocess.project(source, expected)
        np.testing.assert_allclose(preprocess.similarity(source, target), expected, atol=1e-12)
        noisy = target + np.array([[1, -2], [0, 1], [-1, 1], [2, -.5]])
        design = np.array([[x, -y, 1, 0] if i % 2 == 0 else [y, x, 0, 1]
                           for x, y in source for i in (0, 1)])
        a, b, tx, ty = np.linalg.lstsq(design, noisy.reshape(-1), rcond=None)[0]
        np.testing.assert_allclose(preprocess.similarity(source, noisy), [[a, -b, tx], [b, a, ty]], atol=1e-12)

    def test_alignment_rejects_degenerate_or_nonfinite_points(self):
        target = np.asarray(common.config_read()["alignment"]["template_112"])
        for bad in [np.ones((4, 2)), np.full((4, 2), np.nan), np.array([[1, 1], [2, 2], [3, 3], [4, 4]])]:
            with self.assertRaises(ValueError):
                preprocess.similarity(bad, target)

    def test_identity_and_integer_translation_preserve_pixel_centres(self):
        pixels = np.random.default_rng(8).integers(0, 256, (120, 120, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        np.testing.assert_array_equal(np.asarray(preprocess.warp(image, np.eye(2, 3))), pixels)
        moved = np.asarray(preprocess.warp(image, np.array([[1., 0, 7], [0, 1, -3]])))
        np.testing.assert_array_equal(moved[:117, 7:], pixels[3:, :113])
        self.assertTrue((moved[:, :7] == 0).all())


class DataTests(PreparedFixture):
    def test_exact_subject_disjoint_protocol_and_portable_manifest(self):
        groups = [set(ids) for ids in common.SPLITS.values()]
        self.assertEqual(set.union(*groups), set(range(1, 131)))
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual([len(common.read_records(self.prepared, *spec)) for spec in [("world", "train"), ("dev", "gallery"), ("dev", "probe"), ("test", "gallery"), ("test", "probe")]], [688, 44, 660, 43, 645])
        self.assertEqual(len(list((self.prepared / "world").iterdir())), 43)
        self.assertFalse((self.prepared / "dev/044").exists())
        with self.assertRaises(ValueError):
            common.read_records(self.prepared, "test", "train")
        metadata = common.read_json(self.prepared / "preparation.json")
        self.assertEqual(metadata["dataset_id"], common.preparation_identity(self.prepared, self.config))
        row = common.read_records(self.prepared, "dev", "gallery")[0]
        self.assertEqual(row["annotation"], "mugshot_frontal_cropped.txt")
        with Image.open(self.prepared / row["path"]) as image:
            self.assertEqual(image.size, (120, 120))
        self.assertTrue(list((self.prepared / "preview").glob("*.jpg")))

    def test_changed_pixels_or_configuration_are_rejected(self):
        row = common.read_records(self.prepared, "world", "train")[0]
        path = self.prepared / row["path"]
        original = path.read_bytes()
        try:
            Image.new("RGB", (120, 120), "black").save(path)
            with self.assertRaisesRegex(ValueError, "content changed"):
                common.preparation_identity(self.prepared)
        finally:
            path.write_bytes(original)
        changed = copy.deepcopy(self.config)
        changed["alignment"]["coordinate_origin"] = 1
        with self.assertRaisesRegex(ValueError, "alignment configuration"):
            common.preparation_identity(self.prepared, changed)
        common.preparation_identity(self.prepared, self.config)

    def test_disagreement_between_annotation_frames_fails_cleanly(self):
        path = self.raw / "mugshot_frontal_cropped.txt"
        original = path.read_text()
        try:
            path.write_text(original.replace("001_frontal 6 8", "001_frontal 7 8", 1))
            with self.assertRaisesRegex(ValueError, "landmarks disagree"):
                preprocess.prepare(self.raw, self.root / "invalid_prepared", self.config)
            self.assertFalse((self.root / "invalid_prepared").exists())
        finally:
            path.write_text(original)

    def test_evaluation_cache_reuses_only_matching_model_and_artifacts(self):
        class Observer:
            def __init__(self, model):
                pass
            def close(self):
                pass
            def report(self):
                return {}
        gallery = common.read_records(self.prepared, "dev", "gallery")[:2]
        probes = [r for r in common.read_records(self.prepared, "dev", "probe") if r["subject_id"] in {"044", "045"} and r["camera"] == "1" and r["distance"] == "1"]
        features = np.eye(2, 512, dtype=np.float32)
        metrics, order, scores, gf, pf = evaluate.rank_metrics(features, features, [r["subject_id"] for r in gallery], [r["subject_id"] for r in probes], [1, 1])
        model = SimpleNamespace(requires_grad_=lambda flag: None)
        checkpoint, output = self.root / "cache_model.pt", self.root / "cache_result"
        checkpoint.write_bytes(b"checkpoint one")
        with patch.object(evaluate, "seed_everything"), patch.object(evaluate, "execution_identity", return_value=("unit-runtime", {})), patch.object(evaluate, "load_model", return_value=(model, {})) as loader, patch.object(evaluate, "RoutingObserver", Observer), patch.object(evaluate, "parameter_counts", return_value={}), patch.object(evaluate, "measure", return_value=(metrics, gallery, probes, gf, pf, order, scores)), contextlib.redirect_stdout(io.StringIO()):
            evaluate.evaluate(checkpoint, self.prepared, output, SimpleNamespace(type="cpu"))
            evaluate.evaluate(checkpoint, self.prepared, output, SimpleNamespace(type="cpu"), resume=True)
            self.assertEqual(loader.call_count, 1)
            checkpoint.write_bytes(b"checkpoint two")
            with self.assertRaisesRegex(ValueError, "Evaluation identity"):
                evaluate.evaluate(checkpoint, self.prepared, output, SimpleNamespace(type="cpu"), resume=True)


    def test_final_suite_uses_only_completed_dev_selected_models(self):
        import evaluate
        device = SimpleNamespace(type="cpu")
        root = self.root / "final_suite"
        models = []
        for seed in [None, 0, 1, 2]:
            name = "zero_shot" if seed is None else f"partial_seed_{seed}"
            checkpoint = root / f"{name}.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(name.encode())
            models.append({"name": name, "kind": "zero_shot" if seed is None else "partial", "seed": seed, "checkpoint": checkpoint.name,
                           "sha256": common.file_hash(checkpoint), "selected_epoch": 2})
            common.write_json(root / "dev" / name / "metrics.json", {"identity": {"checkpoint_sha256": common.file_hash(checkpoint)}})
        suite = {"configuration": self.config, "dataset_id": common.preparation_identity(self.prepared), "source_id": common.source_identity(), "execution_id": "unit", "models": models, "ready_for_test": False}
        common.write_json(root / "experiment.json", suite)
        with self.assertRaisesRegex(ValueError, "Complete train.py"):
            evaluate.final_suite(root, self.prepared, device)
        suite["ready_for_test"] = True
        common.write_json(root / "experiment.json", suite)
        seen = []
        def state(path):
            seed = int(Path(path).stem.split("_")[-1])
            return {"metadata": {"epoch": 2, "seed": seed}}, {}
        def child(script, args):
            seen.append((script, args[args.index("--split")+1], "--resume" in args))
        with patch.object(evaluate, "execution_identity", return_value=("unit", {})), patch("common.checkpoint_state", side_effect=state), patch.object(evaluate, "generate_report"), patch.object(evaluate, "run_script", side_effect=child):
            evaluate.final_suite(root, self.prepared, device)
        self.assertEqual(seen, [("evaluate.py", "test", True)]*4)


class MemoryTests(unittest.TestCase):
    def test_memory_floor_includes_all_weights_gradients_and_adam_moments(self):
        partial = common.memory_floor(463981776, 414158112)
        full = common.memory_floor(463981776, 463981776)
        self.assertAlmostEqual(partial["persistent_floor_gib"], (4*(463981776+43*512)+12*(414158112+43*512))/2**30)
        self.assertGreater(full["persistent_floor_gib"], partial["persistent_floor_gib"])
        for capacity in (4, 6):
            self.assertEqual(common.memory_capacity(partial["persistent_floor_gib"], capacity), "insufficient")
        self.assertEqual(common.memory_capacity(partial["persistent_floor_gib"], 8), "tight")
        self.assertEqual(common.memory_capacity(partial["persistent_floor_gib"], 12), "probe_required")
        with self.assertRaises(ValueError):
            common.memory_capacity(6, np.nan)
        with self.assertRaises(ValueError):
            common.memory_floor(3, 4)

    def test_gpu_job_uses_fresh_interpreter_and_propagates_failure(self):
        with patch("common.subprocess.run", return_value=SimpleNamespace(returncode=0)) as execute, contextlib.redirect_stdout(io.StringIO()):
            common.run_script("train.py", ["--stage", "warmup", "--seed", 2])
        args = execute.call_args.args[0]
        self.assertEqual(Path(args[1]), common.ROOT / "train.py")
        self.assertEqual(args[-1], "2")
        self.assertNotIn("shell", execute.call_args.kwargs)
        with patch("common.subprocess.run", return_value=SimpleNamespace(returncode=1)), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "exited with status 1"):
                common.run_script("train.py", ["--preflight"])

    def test_oom_keeps_traceback_and_recovery_hint(self):
        import argparse
        parser = argparse.ArgumentParser()
        class OutOfMemoryError(RuntimeError):
            pass
        def fail():
            raise OutOfMemoryError("CUDA out of memory: synthetic test")
        output = io.StringIO()
        with contextlib.redirect_stderr(output), self.assertRaises(SystemExit):
            common.cli_error(parser, fail)
        self.assertIn("Traceback", output.getvalue())
        self.assertIn("--preflight", output.getvalue())


class MetricsTests(unittest.TestCase):
    def test_retrieval_loss_is_stable_and_uses_gallery_identity_labels(self):
        self.assertAlmostEqual(evaluate.retrieval_loss(np.zeros((2, 3)), ["c", "a", "b"], ["a", "c"]), np.log(3))
        correct = evaluate.retrieval_loss([[1., -1.]], ["a", "b"], ["a"], .1)
        wrong = evaluate.retrieval_loss([[1., -1.]], ["a", "b"], ["b"], .1)
        self.assertAlmostEqual(correct, np.log1p(np.exp(-20)))
        self.assertAlmostEqual(wrong-correct, 20)
        self.assertAlmostEqual(wrong, evaluate.retrieval_loss([[1001., 999.]], ["a", "b"], ["b"], .1))
        self.assertTrue(np.isfinite(evaluate.retrieval_loss([[1., -1.]], ["a", "b"], ["b"], 1e-6)))
        for temperature in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                evaluate.retrieval_loss([[1., 0]], ["a", "b"], ["a"], temperature)
        with self.assertRaises(ValueError):
            evaluate.retrieval_loss([[1., 0]], ["a", "b"], ["missing"])
        with self.assertRaises(ValueError):
            evaluate.retrieval_loss([[1., 0]], ["a", "a"], ["a"])

    def test_overall_validation_loss_weights_every_probe_equally(self):
        gallery = np.eye(2, dtype=np.float32)
        probes = np.array([[1., 0.], [0., 1.], [1., 0.], [1., 0.]])
        metrics, *_ = evaluate.rank_metrics(gallery, probes, ["a", "b"], ["a", "b", "b", "b"], [1, 2, 3, 3])
        weighted = sum(metrics[f"distance_{d}"]["retrieval_loss"]*metrics[f"distance_{d}"]["probes"] for d in (1, 2, 3))/4
        self.assertAlmostEqual(metrics["overall"]["retrieval_loss"], weighted)

    def test_ranks_normalization_ties_and_invalid_gallery(self):
        metrics, order, scores, gf, pf = evaluate.rank_metrics([[2, 0], [3, 0], [0, 9]], [[8, 0], [0, 5], [1, 0]], ["003", "001", "002"], ["001", "002", "003"], [1, 2, 3])
        self.assertEqual(order[0].tolist(), [1, 0, 2])
        self.assertAlmostEqual(metrics["overall"]["rank1_percent"], 200/3)
        self.assertEqual(metrics["overall"]["rank5_percent"], 100)
        np.testing.assert_array_equal(scores, pf @ gf.T)
        with self.assertRaises(ValueError):
            evaluate.rank_metrics([[1, 0]], [[1, 0]], ["001"], ["002"], [1])
        with self.assertRaises(ValueError):
            evaluate.rank_metrics([[0, 0]], [[1, 0]], ["001"], ["001"], [1])

    def test_sample_sd_and_single_seed_are_distinct(self):
        reports = [{"seed": s, "identity": {"dataset_id": "same"}, "metrics": {"overall": {"probes": 100, "rank1_percent": 97+s, "rank5_percent": 100}}} for s in range(3)]
        summary = evaluate.seed_summary(reports)["overall"]["rank1_percent"]
        self.assertEqual(summary, {"mean": 98, "sample_std": 1})
        self.assertIsNone(evaluate.seed_summary(reports[:1])["overall"]["rank1_percent"]["sample_std"])
        with self.assertRaises(ValueError):
            evaluate.seed_summary([reports[0], reports[0]])

    def test_task_defaults_and_path_confinement(self):
        config = common.config_read()
        self.assertEqual([config["stages"][s]["epochs"] for s in ("warmup", "partial", "full")], [10, 15, 5])
        self.assertEqual(config["training"]["horizontal_flip_probability"], .5)
        self.assertEqual(config["stages"]["partial"]["warmup_epochs"], 1)
        with self.assertRaises(ValueError):
            common.image_path(Path(tempfile.gettempdir()) / "prepared", "../wrong.png")

    def test_download_range_fallback_and_hash(self):
        class Response(io.BytesIO):
            status, headers = 200, {"Content-Length": "8"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            path.with_name("model.pt.part").write_bytes(b"partial")
            with patch("urllib.request.urlopen", return_value=Response(b"complete")), contextlib.redirect_stdout(io.StringIO()):
                preprocess.download_file("https://example.invalid/model", path, hashlib.sha256(b"complete").hexdigest())
            self.assertEqual(path.read_bytes(), b"complete")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                preprocess.download_file("https://example.invalid/model", path, "wrong")


class CurvesTests(unittest.TestCase):
    def test_unfinished_legacy_logs_plot_without_checkpoint_or_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "runs/partial/seed_0/training.csv"
            common.write_csv(log, [{"epoch": 1, "loss": 8., "identity_loss": 3.6, "world_accuracy_percent": 20., "dev_rank1_percent": 50., "dev_rank5_percent": 75.}])
            with log.open("a") as handle:
                handle.write("2,7.,3.2,")
            source = log.read_bytes()
            with patch.object(evaluate, "load_model", side_effect=AssertionError("No inference")), patch.object(evaluate, "device_from", side_effect=AssertionError("No Torch")), patch("sys.argv", ["evaluate.py", "--curves", "--results", str(root)]), contextlib.redirect_stdout(io.StringIO()):
                evaluate.main()
            self.assertEqual(log.read_bytes(), source)
            self.assertEqual(len(evaluate.history_snapshot(log)), 1)
            self.assertTrue((root / "plots/partial_dev_rank1_percent.svg").is_file())
            self.assertTrue((root / "plots/partial_dev_rank5_percent.svg").is_file())
            self.assertFalse((root / "plots/partial_dev_retrieval_loss.svg").exists())
            self.assertIn("Missing measurements are omitted", (root / "curves.html").read_text())
            self.assertIn("<circle", (root / "plots/partial_dev_rank1_percent.svg").read_text())

    def test_new_validation_curves_and_external_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory) / "run", Path(directory) / "plots_elsewhere"
            for seed in (0, 1):
                common.write_csv(root / f"runs/warmup/seed_{seed}/training.csv", [{"epoch": epoch, "loss": 3./epoch,
                    "identity_loss": 3./epoch, "aux_loss": 0., "world_accuracy_percent": 30.*epoch,
                    "dev_rank1_percent": 50., "dev_rank5_percent": 75., "dev_retrieval_loss": 2.} for epoch in (1, 2)])
            with contextlib.redirect_stdout(io.StringIO()):
                plots = evaluate.generate_curves(root, output)
            self.assertTrue((output / "plots/warmup_dev_retrieval_loss.svg").is_file())
            self.assertFalse((root / "plots").exists())
            self.assertNotIn("aux_loss", {p["field"] for p in plots})
            for plot in plots:
                ET.parse(output / plot["path"])
            with self.assertRaises(FileNotFoundError):
                evaluate.generate_curves(root / "no_epochs_yet")


class ReportTests(unittest.TestCase):
    def test_report_generates_seed_statistics_and_portable_svg_without_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = common.config_read()
            specs = [{"name": "zero_shot", "kind": "zero_shot", "seed": None, "sha256": "baseline"}]
            specs += [{"name": f"partial_seed_{s}", "kind": "partial", "seed": s, "sha256": str(s), "selected_epoch": 2} for s in range(3)]
            common.write_json(root / "experiment.json", {"configuration": config, "models": specs, "dataset_id": "unit-data", "ready_for_test": True})
            for spec in specs:
                errors = 10 if spec["seed"] is None else 3-spec["seed"]
                metrics = {"overall": {"probes": 100, "rank1_percent": 100-errors, "rank5_percent": 100}}
                for d, count in [(1, 30), (2, 30), (3, 40)]:
                    metrics[f"distance_{d}"] = {"probes": count, "rank1_percent": 100*(count-(errors if d == 1 else 0))/count, "rank5_percent": 100}
                report = {"experiment": spec["kind"], "seed": spec["seed"], "split": "dev", "identity": {"dataset_id": "unit-data", "checkpoint_sha256": spec["sha256"]}, "metrics": metrics, "environment": {"test": "synthetic fixture"}}
                folder = root / "dev" / spec["name"]
                common.write_json(folder / "metrics.json", report)
                common.write_json(folder / "routing.json", {"gallery": {"layers.0.blocks.0.mlp.router": {"assignment_fraction": [.3, .3, .4], "spatial_selection_probability": [[1., 1., 0.]]*4}}})
                common.write_csv(folder / "predictions.csv", [{"correct_rank1": int(i >= errors), "distance": 1 if i < 30 else 2 if i < 60 else 3} for i in range(100)])
                common.write_json(root / "benchmarks" / (spec["name"]+".json"), {"identity": {"checkpoint_sha256": spec["sha256"]}, "parameters": {"total_parameters": 30, "effective_active_parameters_per_token": 20}, "image_active_parameter_union": {"mean": 30}, "latency_ms_mean": 1.0})
                if spec["seed"] is not None:
                    for stage in ("warmup", "partial"):
                        common.write_csv(root / "runs" / stage / f"seed_{spec['seed']}" / "training.csv", [{"epoch": e, "identity_loss": 1/e, "aux_loss": .44, "world_accuracy_percent": 90+e, "lr_last": .001/e, "dev_rank1_percent": 95+e if stage == "partial" else ""} for e in (1, 2, 3)])
            with patch.object(evaluate, "load_model", side_effect=AssertionError("Reporting must not load weights")), contextlib.redirect_stdout(io.StringIO()):
                report = evaluate.generate_report(root, "dev")
            self.assertIn("98.000 ± 1.000", report.read_text(encoding="utf-8"))
            for path in (root / "plots").glob("*.svg"):
                ET.parse(path)
            self.assertGreater(len(list((root / "plots").glob("*.svg"))), 3)


@unittest.skipUnless(TORCH_AVAILABLE, "Install the cpu or cu128 extra for Torch checks")
class TorchTests(PreparedFixture):
    def test_complete_runner_isolates_jobs_and_pairs_one_warmup_per_seed(self):
        import torch
        import train
        config = copy.deepcopy(self.config)
        for stage in config["stages"].values():
            stage["amp"] = False
        source = self.root / "runner_source.pt"
        source.write_bytes(b"source fixture")
        results, weights = self.root / "runner_results", self.root / "runner_weights"
        jobs = []
        def child(script, args):
            args = list(map(str, args))
            def value(flag):
                return args[args.index(flag)+1]
            if script == "train.py" and "--preflight" in args:
                jobs.append(("preflight", None))
                common.write_json(value("--output"), {"passed": True})
            elif script == "train.py":
                stage, seed = value("--stage"), int(value("--seed"))
                jobs.append((stage, seed))
                path = weights / stage / f"seed_{seed}" / ("warmup.pt" if stage == "warmup" else "best.pt")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"{stage}/{seed}".encode())
                if stage in ("partial", "full"):
                    self.assertEqual(Path(value("--checkpoint")), weights / "warmup" / f"seed_{seed}" / "warmup.pt")
            elif "--benchmark" in args:
                jobs.append(("benchmark", None))
            else:
                self.assertEqual(value("--split"), "dev")
                common.write_json(Path(value("--output")) / "metrics.json", {"metrics": {"overall": {"rank1_percent": 30., "rank5_percent": 50., "retrieval_loss": 2.}}})
        def state(path):
            return {"metadata": {"epoch": 2, "seed": int(Path(path).parent.name.removeprefix("seed_"))}}, {}
        with patch.object(train, "run_script", side_effect=child), patch.object(train, "checkpoint_state", side_effect=state), patch.object(train, "generate_report"), contextlib.redirect_stdout(io.StringIO()):
            train.run(config, self.prepared, source, results, weights, torch.device("cpu"), include_full=True)
        self.assertEqual(jobs[0], ("preflight", None))
        self.assertEqual([j for j in jobs if j[0] in {"warmup", "partial", "full"}],
                         [(stage, seed) for seed in (0, 1, 2) for stage in ("warmup", "partial", "full")])
        self.assertEqual(sum(j[0] == "benchmark" for j in jobs), 7)
        self.assertTrue(common.read_json(results / "experiment.json")["ready_for_test"])

    def test_checkpointed_blocks_match_outputs_and_parameter_gradients(self):
        import torch
        from backbones.swin_moe import BasicLayer
        common.seed_everything(5)
        direct = BasicLayer(dim=8, input_resolution=(10, 10), depth=2, num_heads=2, window_size=5,
                            use_moe=True, num_experts=3, k=2, drop=.1, drop_path=[.1, .2]).train()
        recompute = copy.deepcopy(direct)
        recompute.use_checkpoint = True
        values = torch.randn(2, 100, 8)  # Frozen inputs still need expert/router gradients.
        def backward(model):
            torch.manual_seed(11)
            output, auxiliary = model(values)
            (output.square().mean()+auxiliary).backward()
            return output.detach(), auxiliary.detach()
        actual, aux_actual = backward(direct)
        expected, aux_expected = backward(recompute)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(aux_actual, aux_expected, rtol=0, atol=0)
        for (name, a), (other_name, b) in zip(direct.named_parameters(), recompute.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertIsNotNone(a.grad, name)
            self.assertIsNotNone(b.grad, name)
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6)

    def test_completed_legacy_warmup_import_preserves_classifier_and_provenance(self):
        import torch
        import train
        source = self.root / "import_source.pt"
        torch.save({"backbone_tensor": torch.arange(4, dtype=torch.float32)}, source)
        _, source_state = common.checkpoint_state(source)
        fingerprint = common.state_fingerprint(source_state)
        old_results, old_weights = self.root / "old_results", self.root / "old_weights"
        folder = old_results / "runs/warmup/seed_0"
        old_checkpoint = old_weights / "warmup/seed_0/warmup.pt"
        classes = {f"{s:03d}": i for i, s in enumerate(common.SPLITS["world"])}
        context = {"source_id": sorted(train.LEGACY_WARMUP_SOURCES)[0], "dataset_id": common.preparation_identity(self.prepared),
                   "class_to_idx": classes, "source_checkpoint_sha256": common.file_hash(source)}
        config = dict(self.config["training"], **self.config["stages"]["warmup"])
        metadata = {"context": context, "stage": "warmup", "epoch": 10, "seed": 0, "backbone_unchanged": True,
                    "backbone_fingerprint": fingerprint, "dataset_id": context["dataset_id"], "class_to_idx": classes}
        classifier = {"weight": torch.randn(43, 512)}
        common.save_checkpoint(old_checkpoint, {"state_dict_softmax_fc": classifier, "metadata": metadata,
                              "backbone_reference": {"path": str(source), "sha256": common.file_hash(source)}})
        common.write_json(folder / "config.json", {"complete": True, "selected_checkpoint_sha256": common.file_hash(old_checkpoint),
                          "context": context, "config": config, "architecture": train.ARCHITECTURE, "parameters": {}, "environment": {"fixture": True}})
        common.write_csv(folder / "training.csv", [{field: epoch if field == "epoch" else "" for field in train.TRAIN_FIELDS} for epoch in range(1, 11)], train.TRAIN_FIELDS)
        (folder / "trainable_parameters.txt").write_text("classifier.weight\n")
        baseline = {"rank1_percent": 40., "rank5_percent": 60., "retrieval_loss": 2.5}
        with contextlib.redirect_stdout(io.StringIO()):
            target = train.import_warmup(self.config, self.prepared, source, old_weights, old_results,
                                         self.root / "import_results", self.root / "import_weights", 0, torch.device("cpu"), baseline)
        imported, state = common.checkpoint_state(target)
        torch.testing.assert_close(imported["state_dict_softmax_fc"]["weight"], classifier["weight"], rtol=0, atol=0)
        self.assertEqual(common.state_fingerprint(state), fingerprint)
        self.assertIn("imported_warmup", imported["metadata"])
        changed = copy.deepcopy(self.config)
        changed["training"]["cosface_margin"] = .3
        with self.assertRaisesRegex(ValueError, "Legacy warm-up setting"):
            train.import_warmup(changed, self.prepared, source, old_weights, old_results,
                                self.root / "reject_results", self.root / "reject_weights", 0, torch.device("cpu"), baseline)

    def test_sparse_experts_match_independent_dense_raw_logit_computation(self):
        import torch
        from backbones.swin_moe import MoEMlp
        common.seed_everything(2)
        module = MoEMlp(4, hidden_features=7, num_experts=3, k=2).eval()
        values = torch.randn(2, 5, 4)
        sparse, _ = module(values)
        flat = values.reshape(-1, 4)
        logits = module.router.gate(flat)
        selected, indices = logits.topk(2, dim=1)
        weights = torch.zeros_like(logits).scatter(1, indices, selected)
        dense = sum(expert(flat)*weights[:, i:i+1] for i, expert in enumerate(module.experts)).reshape_as(sparse)
        torch.testing.assert_close(sparse, dense)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed, auxiliary = module(values.to(torch.bfloat16))
            loss = mixed.float().square().mean() + auxiliary
        loss.backward()
        self.assertTrue(torch.isfinite(module.router.gate.weight.grad).all())

    def test_meta_backbone_load_and_checkpoint_conversion_preserve_tensors(self):
        import torch
        from backbones.swin_moe import SwinTransformer
        settings = dict(img_size=120, patch_size=6, embed_dim=8, depths=[1, 1, 1], num_heads=[2, 2, 4], window_size=5, use_moe=True, num_experts=3, k=2, reso=120)
        original = SwinTransformer(**settings).eval()
        raw, converted = self.root / "raw_weights.pt", self.root / "converted.pt"
        torch.save(original.state_dict(), raw)
        with contextlib.redirect_stdout(io.StringIO()):
            common.convert_checkpoint(raw, converted)
        with patch("backbones.get_model", side_effect=lambda: SwinTransformer(**settings)):
            loaded, _ = common.load_model(converted, torch.device("cpu"))
        common.require_same(common.state_fingerprint(original), common.state_fingerprint(loaded), "Converted state")
        x = torch.randn(2, 3, 120, 120)
        with torch.inference_mode():
            torch.testing.assert_close(original(x), loaded(x), rtol=0, atol=0)

    def test_warmup_freezes_buffers_and_resumes_horizontal_flip_rng(self):
        import torch
        import train

        class TinyBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Linear(3, 3)])
                self.norm = torch.nn.LayerNorm(3)
                self.feature_layer = torch.nn.Sequential(torch.nn.Linear(3, 512), torch.nn.BatchNorm1d(512))
            def forward(self, x):
                pooled = x[:, :, :, :60].mean(dim=(2, 3))
                self.aux_loss = x.new_zeros(())
                return self.feature_layer(self.norm(self.layers[0](pooled)))

        source = self.root / "tiny_init.pt"
        common.seed_everything(4)
        original = TinyBackbone()
        torch.save(original.state_dict(), source)

        def load(path, device):
            payload, state = common.checkpoint_state(path)
            model = TinyBackbone()
            model.load_state_dict(state, strict=True)
            return model.to(device).eval(), payload

        def interrupted(path, payload):
            common.save_checkpoint(path, payload)
            if Path(path).name == "last.pt" and payload["metadata"]["epoch"] == 1:
                raise RuntimeError("interrupted")

        config = copy.deepcopy(self.config)
        config["stages"]["warmup"].update(epochs=3, warmup_epochs=1, batch_size=344)
        config["stages"]["partial"].update(epochs=2, warmup_epochs=1, batch_size=344, amp=False)
        with patch.object(train, "load_model", side_effect=load), contextlib.redirect_stdout(io.StringIO()):
            a = train.train("warmup", config, self.prepared, source, self.root / "continuous", self.root / "continuous_weights", 0, torch.device("cpu"))
            with patch.object(train, "save_checkpoint", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    train.train("warmup", config, self.prepared, source, self.root / "interrupted", self.root / "interrupted_weights", 0, torch.device("cpu"))
            b = train.train("warmup", config, self.prepared, source, self.root / "interrupted", self.root / "interrupted_weights", 0, torch.device("cpu"), resume=True)
            partial = train.train("partial", config, self.prepared, b, self.root / "partial", self.root / "partial_weights", 0, torch.device("cpu"))
        pa, sa = common.checkpoint_state(a)
        pb, sb = common.checkpoint_state(b)
        self.assertNotIn("state_dict_backbone", pa)
        self.assertTrue(pa["metadata"]["backbone_unchanged"])
        self.assertEqual(common.state_fingerprint(sa), common.state_fingerprint(original))
        self.assertEqual(common.state_fingerprint(sa), common.state_fingerprint(sb))
        torch.testing.assert_close(pa["state_dict_softmax_fc"]["weight"], pb["state_dict_softmax_fc"]["weight"], rtol=0, atol=0)
        with (self.root / "interrupted/training.csv").open(newline="") as handle:
            warmup_rows = list(csv.DictReader(handle))
        self.assertEqual([int(r["epoch"]) for r in warmup_rows], [1, 2, 3])
        for field in ("dev_retrieval_loss", "dev_rank1_percent", "dev_rank5_percent"):
            self.assertEqual(len({r[field] for r in warmup_rows}), 1)
            self.assertTrue(np.isfinite(float(warmup_rows[0][field])))
        with (self.root / "partial/training.csv").open(newline="") as handle:
            partial_rows = list(csv.DictReader(handle))
        self.assertEqual([int(r["epoch"]) for r in partial_rows], [1, 2])
        self.assertTrue(all(np.isfinite(float(r["dev_retrieval_loss"])) for r in partial_rows))
        selected, _ = common.checkpoint_state(partial)
        self.assertEqual(selected["metadata"]["epoch"], 1)  # All synthetic faces are identical: earliest Rank-1 tie.
        self.assertEqual(selected["metadata"]["validation"], config["validation"])





class DesktopTests(unittest.TestCase):
    """Inference settings and error handling."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gallery = self.root / "gallery"
        self.gallery.mkdir()
        self.probe = self.root / "probe.png"
        Image.new("RGB", (120, 120), "white").save(self.probe)
        for sid in ("002", "001"):
            Image.new("RGB", (120, 120), "white").save(self.gallery / f"{sid}_face.png")
        self.checkpoint = self.root / "model.pt"
        self.checkpoint.write_bytes(b"synthetic checkpoint, never loaded")
        self.output = self.root / "result.json"

    @staticmethod
    def device(name):
        kind, _, index = str(name).partition(":")
        return SimpleNamespace(type=kind, index=int(index) if index else None,
                               __str__=lambda: name)

    def test_input_validation_checks_all_images_before_model_loading(self):
        import inference
        Image.new("RGB", (121, 120)).save(self.gallery / "003_bad.png")
        with patch.object(inference, "load_model") as load:
            with self.assertRaisesRegex(ValueError, "aligned 120x120"):
                inference.infer(self.checkpoint, self.probe, None, self.device("cpu"), self.output,
                                gallery_directory=self.gallery)
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_gallery_validation_and_output_protection(self):
        import inference
        Image.new("RGB", (120, 120)).save(self.gallery / "001_duplicate.png")
        with self.assertRaisesRegex(ValueError, "one gallery image per identity"):
            inference.validate_inputs(self.checkpoint, self.probe, None, "dev", self.gallery)
        (self.gallery / "001_duplicate.png").unlink()
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            inference.infer(self.checkpoint, self.probe, None, self.device("cpu"), self.checkpoint,
                            gallery_directory=self.gallery)
        self.assertEqual(self.checkpoint.read_bytes(), b"synthetic checkpoint, never loaded")

    def test_memory_check_distinguishes_ram_from_gpu_shortage(self):
        import inference
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda d: (2**30, 8*2**30)))
        with patch.dict("sys.modules", {"torch": fake_torch}), patch.object(inference, "system_memory", return_value={"available_gib": 1., "total_gib": 8.}):
            with self.assertRaisesRegex(MemoryError, "Insufficient RAM"):
                inference.check_resources(self.device("cpu"), .5, 1.)
        with patch.dict("sys.modules", {"torch": fake_torch}), patch.object(inference, "system_memory", return_value={"available_gib": 8., "total_gib": 8.}):
            with self.assertRaisesRegex(RuntimeError, "Insufficient GPU memory"):
                inference.check_resources(self.device("cuda:0"), .5, 1.)
            inference.check_resources(self.device("mps"), .5, 1.)

    def test_device_policy_preserves_training_auto_and_supports_rocm(self):
        def make_device(name):
            return self.device(name)
        fake = SimpleNamespace(device=make_device,
                cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 1),
                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
                version=SimpleNamespace(hip=None))
        with patch.dict("sys.modules", {"torch": fake}):
            self.assertEqual(common.device_from().type, "cpu")
            self.assertEqual(common.device_from(allow_mps=True).type, "mps")
            with self.assertRaises(ValueError):
                common.device_from("mps")
            fake.cuda.is_available = lambda: True
            fake.version.hip = "synthetic-rocm"
            self.assertEqual(common.device_backend(common.device_from(allow_mps=True)), "rocm")
            with self.assertRaises(ValueError):
                common.device_from("cuda:4")

    def test_automatic_gpu_failure_retries_cpu_but_explicit_gpu_does_not(self):
        import inference
        gpu, cpu = self.device("cuda:0"), self.device("cpu")
        fake = SimpleNamespace(device=lambda name: cpu)
        with patch.dict("sys.modules", {"torch": fake}), patch.object(inference, "device_from", return_value=gpu), patch.object(inference, "release_device_memory"), patch.object(inference, "infer", side_effect=[RuntimeError("synthetic GPU failure"), {"runtime": {"backend": "cpu"}}]) as infer:
            result = inference.run_inference(self.checkpoint, self.probe, None, "auto", self.output, status=lambda x: None)
            self.assertEqual(infer.call_count, 2)
            self.assertIs(infer.call_args.args[3], cpu)
            self.assertIn("synthetic GPU failure", result["runtime"]["fallback_warning"])
            self.assertIn("fallback_warning", common.read_json(self.output)["runtime"])
        with patch.dict("sys.modules", {"torch": fake}), patch.object(inference, "device_from", return_value=gpu), patch.object(inference, "infer", side_effect=RuntimeError("synthetic GPU failure")) as infer:
            with self.assertRaises(RuntimeError):
                inference.run_inference(self.checkpoint, self.probe, None, "cuda:0", self.output)
            self.assertEqual(infer.call_count, 1)

    def test_ram_failure_does_not_retry_another_device(self):
        import inference
        with patch.dict("sys.modules", {"torch": SimpleNamespace()}), patch.object(inference, "device_from", return_value=self.device("cuda:0")), patch.object(inference, "infer", side_effect=MemoryError("Insufficient RAM")) as infer:
            with self.assertRaises(MemoryError):
                inference.run_inference(self.checkpoint, self.probe, None, "auto", self.output)
            self.assertEqual(infer.call_count, 1)

    def test_cpu_pipeline_preserves_ties_batches_and_runtime_record(self):
        import inference
        model = SimpleNamespace(requires_grad_=lambda value: None)
        observed = []
        def extract(model, root, rows, device, batch_size, before_batch):
            before_batch()
            observed.append((len(rows), batch_size))
            return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(rows), 1))
        with patch.object(inference, "model_weight_gib", return_value=1.73), patch.object(inference, "check_resources", return_value={"available_gib": 8., "total_gib": 8.}), patch.object(inference, "seed_everything"), patch.object(inference, "load_model", return_value=(model, {})), patch.object(inference, "extract", side_effect=extract), patch.object(inference, "synchronize_device"), patch.object(inference, "release_device_memory"), patch.object(inference, "device_backend", return_value="cpu"), patch.object(inference, "environment", return_value={"fixture": True}):
            result = inference.infer(self.checkpoint, self.probe, None, self.device("cpu"), self.output,
                                     gallery_directory=self.gallery, batch_size=2, status=lambda x: None)
        self.assertEqual([m["subject_id"] for m in result["matches"]], ["001", "002"])
        self.assertEqual(observed, [(1, 1), (2, 2), (1, 1)])
        self.assertEqual(common.read_json(self.output)["runtime"]["precision"], "fp32")

    def test_frozen_paths_use_bundle_resources_and_writable_home(self):
        import inference
        with patch.object(inference.sys, "frozen", True, create=True), patch.object(inference.sys, "_MEIPASS", str(self.root / "resources"), create=True), patch.object(Path, "home", return_value=self.root):
            self.assertEqual(inference.application_directory(), self.root / "resources")
            self.assertEqual(inference.default_output(), self.root / "FaceMoE/inference.json")

    def test_desktop_cli_memory_error_is_actionable(self):
        import argparse
        def fail():
            raise MemoryError("synthetic RAM exhaustion")
        output = io.StringIO()
        with contextlib.redirect_stderr(output), self.assertRaises(SystemExit) as exit:
            common.cli_error(argparse.ArgumentParser(), fail, inference=True)
        self.assertEqual(exit.exception.code, 1)
        self.assertIn("--batch-size 1", output.getvalue())
        self.assertNotIn("train.py --preflight", output.getvalue())


@unittest.skipUnless(TORCH_AVAILABLE, "Install the cpu or cu128 extra for Torch checks")
class DesktopTorchTests(unittest.TestCase):
    def test_full_model_weight_floor_uses_meta_without_loading_a_checkpoint(self):
        import inference
        self.assertGreaterEqual(inference.model_weight_gib(), 463981776 * 4 / 2**30)
        self.assertLess(inference.model_weight_gib(), 1.8)

    def test_extraction_guard_runs_before_loading_and_preserves_batch_outputs(self):
        import torch
        class Model(torch.nn.Module):
            def forward(self, images):
                return images.mean(dim=(1, 2, 3))[:, None].expand(-1, 512) + 2
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for i in range(3):
                Image.new("RGB", (120, 120), (i*50, 20, 10)).save(folder / f"{i}.png")
            rows = [{"path": f"{i}.png"} for i in range(3)]
            expected = evaluate.extract(Model(), folder, rows, torch.device("cpu"), batch_size=1)
            actual = evaluate.extract(Model(), folder, rows, torch.device("cpu"), batch_size=2, before_batch=lambda: None)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
            with patch.object(common, "image_tensor", side_effect=AssertionError("must not decode images")):
                def stop():
                    raise MemoryError("synthetic guard")
                with self.assertRaisesRegex(MemoryError, "synthetic guard"):
                    evaluate.extract(Model(), folder, rows, torch.device("cpu"), before_batch=stop)


if __name__ == "__main__":
    unittest.main()

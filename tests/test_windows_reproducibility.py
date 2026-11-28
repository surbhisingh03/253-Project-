import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import download_dataset
import train_or_load_model


class ReproducibilityTests(unittest.TestCase):
    def test_output_root_is_isolated(self):
        with tempfile.TemporaryDirectory() as output:
            env = dict(os.environ, PCB_AUDIT_OUTPUT_ROOT=output)
            script = "from config import RESULTS; print(RESULTS)"
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=Path(__file__).resolve().parents[1] / "src",
                env=env, capture_output=True, text=True, check=True,
            )
            self.assertEqual(Path(result.stdout.strip()), Path(output) / "results")

    def test_explicit_cuda_does_not_silently_use_cpu(self):
        with patch.dict(os.environ, {"PCB_DEVICE": "cuda"}):
            with patch("torch.cuda.is_available", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                    train_or_load_model.select_device()

    def test_existing_non_git_dataset_is_not_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            destination = root / "PCB-DATASET"
            destination.mkdir()
            sentinel = destination / "keep.txt"
            sentinel.write_text("keep")
            with patch.object(download_dataset, "RAW", root), patch.object(
                download_dataset, "DEST", destination
            ):
                with self.assertRaisesRegex(SystemExit, "not a Git checkout"):
                    download_dataset.main()
            self.assertEqual(sentinel.read_text(), "keep")

    def test_reusing_checkpoint_preserves_training_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            yolo = root / "data" / "yolo"
            yolo.mkdir(parents=True)
            (yolo / "pcb.yaml").write_text("test")
            run_dir = root / "runs" / "pcb_yolov5su"
            weights = run_dir / "weights" / "best.pt"
            model = Mock()

            def train(**kwargs):
                weights.parent.mkdir(parents=True)
                weights.write_bytes(b"checkpoint")
                model.trainer.best = weights

            model.train.side_effect = train
            with patch.object(train_or_load_model, "RESULTS", root / "results"), patch.object(
                train_or_load_model, "RUNS", root / "runs"
            ), patch.object(train_or_load_model, "RAW", root / "raw"), patch.object(
                train_or_load_model, "YOLO_DIR", yolo
            ), patch.object(train_or_load_model, "select_device", return_value="cpu"), patch.object(
                train_or_load_model, "environment_record", return_value={}
            ), patch.dict(sys.modules, {"ultralytics": Mock(YOLO=Mock(return_value=model))}), patch.object(
                train_or_load_model.subprocess, "run",
                return_value=Mock(stdout="package==1.0\n"),
            ):
                train_or_load_model.main()
                training_record = (run_dir / "training_environment.json").read_text()
                train_or_load_model.main()
            self.assertEqual((run_dir / "training_environment.json").read_text(), training_record)
            self.assertEqual(json.loads(training_record)["status"], "trained")
            current = json.loads((root / "results" / "environment.json").read_text())
            self.assertEqual(current["status"], "loaded_existing")
            self.assertEqual(current["checkpoint_sha256"], json.loads(training_record)["checkpoint_sha256"])


if __name__ == "__main__":
    unittest.main()

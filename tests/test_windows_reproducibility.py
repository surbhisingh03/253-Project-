import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import augment_training_noise
import download_dataset
import generate_perturbations
import prepare_dataset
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

    def test_board_split_keeps_all_examples_from_a_template_together(self):
        records = [
            {"image_id": f"{board}_{index}", "image_path": Path(f"{board}_defect_{index}.jpg")}
            for board in ("01", "04", "05", "06", "07", "08", "09", "10", "11", "12")
            for index in range(2)
        ]
        templates = {rec["image_path"].stem.split("_")[0] for rec in records}
        assignment = prepare_dataset.board_split(records, templates)
        self.assertEqual(assignment, prepare_dataset.board_split(list(reversed(records)), templates))
        for board in templates:
            self.assertEqual(assignment[f"{board}_0"], assignment[f"{board}_1"])
        self.assertEqual({assignment[f"{board}_0"] for board in templates}, {"train", "val", "test"})
        with self.assertRaisesRegex(ValueError, "Unknown board template"):
            prepare_dataset.board_split(records, {"01"})

    def test_noise_augmentation_is_train_only_and_refuses_reruns(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val", "test"):
                image_dir = root / "yolo" / "images" / split
                label_dir = root / "yolo" / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                self.assertTrue(cv2.imwrite(str(image_dir / "board.jpg"), np.full((16, 16, 3), 127, np.uint8)))
                (label_dir / "board.txt").write_text("0 0.5 0.5 0.5 0.5\n")
            with patch.object(augment_training_noise, "YOLO_DIR", root / "yolo"), patch.object(
                augment_training_noise, "RESULTS", root / "results"
            ):
                augment_training_noise.main()
                with self.assertRaisesRegex(SystemExit, "fresh output root"):
                    augment_training_noise.main()
            self.assertTrue((root / "yolo" / "images" / "train" / "noise__board.jpg").exists())
            self.assertFalse(np.array_equal(
                cv2.imread(str(root / "yolo" / "images" / "train" / "board.jpg")),
                cv2.imread(str(root / "yolo" / "images" / "train" / "noise__board.jpg")),
            ))
            self.assertEqual(
                (root / "yolo" / "labels" / "train" / "noise__board.txt").read_text(),
                "0 0.5 0.5 0.5 0.5\n",
            )
            for split in ("val", "test"):
                self.assertEqual(len(list((root / "yolo" / "images" / split).glob("*.jpg"))), 1)

    def test_selected_perturbations_reject_invalid_names(self):
        with patch.dict(os.environ, {"PCB_PERTURBATIONS": "gaussian_noise,rotation"}):
            self.assertEqual(
                [spec[0] for spec in generate_perturbations.selected_specs()],
                ["gaussian_noise", "rotation"],
            )
        with patch.dict(os.environ, {"PCB_PERTURBATIONS": "rotation,typo"}):
            with self.assertRaisesRegex(ValueError, "Invalid PCB_PERTURBATIONS"):
                generate_perturbations.selected_specs()

    def test_selected_perturbations_write_only_requested_conditions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "data" / "yolo" / "images" / "test"
            labels = root / "data" / "yolo" / "labels" / "test"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            self.assertTrue(cv2.imwrite(str(images / "board.jpg"), np.full((32, 32, 3), 127, np.uint8)))
            (labels / "board.txt").write_text("0 0.5 0.5 0.25 0.25\n")
            with patch.dict(os.environ, {"PCB_PERTURBATIONS": "gaussian_noise,rotation"}), patch.object(
                generate_perturbations, "YOLO_DIR", root / "data" / "yolo"
            ), patch.object(generate_perturbations, "PERTURBED", root / "data" / "perturbed"), patch.object(
                generate_perturbations, "RESULTS", root / "results"
            ):
                generate_perturbations.main()
            result = root / "data" / "perturbed"
            self.assertEqual({p.name for p in result.iterdir()}, {"gaussian_noise", "rotation"})
            self.assertEqual(len(list(result.rglob("*.jpg"))), 6)
            self.assertEqual(len(list(result.rglob("*.txt"))), 6)


if __name__ == "__main__":
    unittest.main()

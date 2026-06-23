"""Tests for stage0 config normalization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune.stage0.config_loader import (  # noqa: E402
    normalize_data_cfg,
    normalize_hyperparameter,
    normalize_section_block,
)
from scripts.pretrain.compare_config import load_toml  # noqa: E402


class ConfigLoaderTests(unittest.TestCase):
    def test_nested_data_and_infra_flatten(self) -> None:
        block = {
            "data": {
                "paths": {"raw_root": "/raw", "ready_root": "/ready"},
                "split": {"test_scene_ids": ["a"]},
                "target": {"target_mode": "dynamic_body"},
            },
            "train": {
                "optimizer": {"lr": 1e-4, "seed": 7},
                "batch": {"batch_size": 8, "gradient_accumulation_steps": 2},
                "ar": {"rollout_train_steps": 4},
            },
            "infra": {
                "gpu_ids": [0, 4],
                "dataloader": {"workers": 8, "prefetch_factor": 4, "pin_memory": True},
            },
        }
        out = normalize_section_block(block)
        self.assertEqual(out["data"]["raw_root"], "/raw")
        self.assertEqual(out["data"]["target_mode"], "dynamic_body")
        hp = out["hyperparameter"]
        self.assertEqual(hp["lr"], 1e-4)
        self.assertEqual(hp["batch_size"], 8)
        self.assertEqual(hp["gradient_accumulation_steps"], 2)
        self.assertEqual(hp["rollout_train_steps"], 4)
        self.assertEqual(hp["gpu_ids"], [0, 4])
        self.assertEqual(hp["dataloader_workers"], 8)
        self.assertEqual(hp["dataloader_prefetch_factor"], 4)
        self.assertTrue(hp["pin_memory"])

    def test_legacy_flat_still_works(self) -> None:
        block = {
            "data": {
                "ready_root": "/ready",
                "target_mode": "cloth_only_baseline",
            },
            "hyperparameter": {
                "gpu_ids": [0],
                "batch_size": 1,
                "rollout_train_steps": 2,
            },
        }
        out = normalize_section_block(block)
        self.assertEqual(out["data"]["ready_root"], "/ready")
        self.assertEqual(out["hyperparameter"]["batch_size"], 1)

    def test_nested_overrides_legacy(self) -> None:
        block = {
            "hyperparameter": {"batch_size": 1, "gpu_ids": [0]},
            "train": {"batch": {"batch_size": 16}},
            "infra": {"gpu_ids": [4, 5, 6]},
        }
        hp = normalize_hyperparameter(block)
        self.assertEqual(hp["batch_size"], 16)
        self.assertEqual(hp["gpu_ids"], [4, 5, 6])

    def test_meshground_toml_loads(self) -> None:
        path = REPO_ROOT / "scripts/finetune/stage0/configs/stage0_meshground.toml"
        raw = load_toml(path)
        block = normalize_section_block(dict(raw["finetune"]))
        hp = block["hyperparameter"]
        data = block["data"]
        loss = block.get("loss") or {}
        self.assertEqual(hp["gpu_ids"], [0, 4, 5, 6])
        self.assertEqual(hp["dataloader_workers"], 12)
        self.assertEqual(hp["batch_size"], 12)
        self.assertEqual(hp["rollout_train_steps"], 1)
        self.assertTrue(data["project_ground"])
        self.assertFalse(data["use_triangle_contact"])
        self.assertIn("ccd", loss.get("enabled", []))
        self.assertNotIn("edge", loss.get("enabled", []))
        self.assertEqual(loss.get("pos_mode"), "relative")
        self.assertEqual(float((loss.get("weights") or {})["ccd"]), 0.40)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Preprocess stage0 raw_data → ready_data for GeoPT finetune."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune.stage0.preprocess import build_stage0_ready_dataset

DEFAULT_DATASET_ROOT = Path("/essfs10/qianrui/data/stage0_random_drop_1k_meshground_a")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dataset root (contains raw_data/ or stage0_* scenes)",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="Override raw scenes root (default: dataset-root/raw_data or dataset-root)",
    )
    parser.add_argument(
        "--ready-root",
        type=Path,
        default=None,
        help="Output ready_data root (default: dataset-root/ready_data)",
    )
    parser.add_argument(
        "--dynamic-sample-num",
        type=int,
        default=1024,
        help="Linspace subsample count for every dynamic body (cloth + volume)",
    )
    parser.add_argument(
        "--cloth-sample-num",
        type=int,
        default=None,
        help="Deprecated; use --dynamic-sample-num",
    )
    parser.add_argument(
        "--volume-sample-num",
        type=int,
        default=None,
        help="Deprecated; use --dynamic-sample-num",
    )
    parser.add_argument("--edge-k", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    raw_root = args.raw_root or (dataset_root / "raw_data")
    if not raw_root.is_dir() or not any(raw_root.glob("stage0_*")):
        raw_root = dataset_root
    ready_root = args.ready_root or (dataset_root / "ready_data")

    meta_path = build_stage0_ready_dataset(
        raw_root=raw_root,
        ready_root=ready_root,
        dynamic_sample_num=args.dynamic_sample_num,
        cloth_sample_num=args.cloth_sample_num,
        volume_sample_num=args.volume_sample_num,
        edge_k=args.edge_k,
        overwrite=args.overwrite,
    )
    print(f"Wrote {meta_path}")
    print(
        f"ready_data layout (Plan B): {ready_root}/stage0_XXXX/"
        "{context.npz,bodies/cloth000.npz,...}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train GeoPT Transolver on stage0 from random init (no pretrain checkpoint)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune.stage0.engine import default_config_path, run_stage0_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoPT stage0 meshground from-scratch")
    parser.add_argument(
        "--resume",
        type=str,
        default=os.environ.get("RESUME_CHECKPOINT", ""),
        help="Checkpoint to resume (env: RESUME_CHECKPOINT)",
    )
    args = parser.parse_args()

    config_path = default_config_path(
        "GEOPT_FROM_SCRATCH_CONFIG",
        "scripts/from_scratch/stage0/configs/stage0_meshground.toml",
    )
    resume_path = Path(args.resume).expanduser() if args.resume else None
    if resume_path is not None and not resume_path.is_absolute():
        resume_path = REPO_ROOT / resume_path
    if resume_path is not None and not resume_path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")

    run_stage0_training(
        config_path=config_path,
        section="from_scratch",
        load_init=False,
        resume_path=resume_path,
        finished_message="Stage0 from-scratch finished.",
    )


if __name__ == "__main__":
    main()

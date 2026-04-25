#!/usr/bin/env python3
"""
Optional end-to-end runner for all project tasks.

This script is intentionally separate from the core training modules so you can
use it only when needed.
"""
import argparse
import subprocess
import sys
from typing import List


def run_step(module: str) -> None:
    cmd = [sys.executable, "-m", module]
    print(f"\n==> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def build_pipeline(skip_preprocessing: bool) -> List[str]:
    steps: List[str] = []
    if not skip_preprocessing:
        steps.extend(
            [
                "src.preprocessing.piano_roll",
                "src.preprocessing.sequence_builder",
                "src.preprocessing.data_split",
            ]
        )

    steps.extend(
        [
            "src.training.train_autoencoder",
            "src.generation.generate_autoencoder_music",
            "src.training.train_vae",
            "src.generation.generate_vae_music",
            "src.training.train_transformer",
            "src.generation.generate_transformer_music",
            "src.training.train_rlhf",
        ]
    )
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full music-generation pipeline (all 4 tasks)."
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip preprocessing modules and start from training.",
    )
    args = parser.parse_args()

    steps = build_pipeline(skip_preprocessing=args.skip_preprocessing)
    print(f"Executing {len(steps)} modules...")

    for step in steps:
        run_step(step)

    print("\nAll selected tasks completed successfully.")


if __name__ == "__main__":
    main()

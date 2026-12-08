#!/usr/bin/env python3
"""Freeze the CPU-only prompt-factor intervention cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.prompt_interventions.data import prepare


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.config, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

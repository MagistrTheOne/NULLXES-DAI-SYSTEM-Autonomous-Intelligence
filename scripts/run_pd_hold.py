#!/usr/bin/env python3
"""Run PD-hold stand-still test via Hydra CLI."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src layout is importable when invoked as a script.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import hydra
from omegaconf import DictConfig

from nullxes.common.config import load_nullxes_config
from nullxes.common.logging import get_logger
from nullxes.sim.mujoco.pd_hold import run_pd_hold

logger = get_logger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    config = load_nullxes_config(cfg)
    result = run_pd_hold(config)

    logger.info("PD-hold complete: stable=%s fell=%s", result.stable, result.fell)
    logger.info("max_joint_deviation_rad=%.4f", result.max_joint_deviation_rad)
    logger.info("min_base_height_m=%.4f final_base_height_m=%.4f", result.min_base_height_m, result.final_base_height_m)
    logger.info("steps=%d duration_s=%.2f", result.steps, result.duration_s)

    if not result.stable:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

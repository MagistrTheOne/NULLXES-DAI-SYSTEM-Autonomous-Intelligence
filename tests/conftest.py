"""Shared pytest fixtures and helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from nullxes.common.config import NullxesConfig, load_nullxes_config, repo_root, resolve_path


def menagerie_available() -> bool:
    """Return True when MuJoCo Menagerie H1 model is present."""
    model_path = resolve_path("third_party/mujoco_menagerie/unitree_h1/scene.xml")
    return model_path.is_file()


@contextmanager
def hydra_config() -> Iterator[DictConfig]:
    """Load root Hydra config from configs/."""
    config_dir = str(repo_root() / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        yield compose(config_name="config")


def load_config() -> NullxesConfig:
    """Compose and validate the default NULLXES configuration."""
    with hydra_config() as cfg:
        return load_nullxes_config(cfg)

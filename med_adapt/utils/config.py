from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger
from ml_collections import ConfigDict

from med_adapt.utils.paths import CONFIGS_ROOT

# Remove default handler and add a tqdm-aware one.
logger.remove()
logger.add(
    lambda msg: print(msg, end=""),  # stdout sink
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO",
)


def get_logger(name: str | None = None) -> logger:
    """Return a named child logger consistent with the package-wide logger."""
    if name is None:
        return logger
    return logger.opt(depth=1).bind(name=name)


def load_json_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = CONFIGS_ROOT / path
    with open(path, "r") as f:
        return json.load(f) or {}


def get_config(config_path: str | Path) -> ConfigDict:
    return ConfigDict(load_json_config(config_path), convert_dict=True)

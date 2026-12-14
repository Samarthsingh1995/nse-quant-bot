from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be mapping: {path}")
    return data


@dataclass
class AppConfig:
    settings: dict[str, Any]
    universe: dict[str, Any]
    strategies: dict[str, Any]

    @classmethod
    def load(cls, root: str | Path = "nse_quant_bot/config") -> "AppConfig":
        rootp = Path(root)
        return cls(
            settings=load_yaml(rootp / "settings.yaml"),
            universe=load_yaml(rootp / "universe.yaml"),
            strategies=load_yaml(rootp / "strategies.yaml"),
        )

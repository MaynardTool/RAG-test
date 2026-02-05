from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any, Dict


class ConfigManager:
    def __init__(self, config_path: Path, prompt_config_path: Path) -> None:
        self.config_path = config_path
        self.prompt_config_path = prompt_config_path

    def load_config(self) -> Dict[str, Any]:
        return self._load_yaml(self.config_path)

    def load_prompt_config(self) -> Dict[str, Any]:
        return self._load_yaml(self.prompt_config_path)

    @staticmethod
    def _load_yaml(path: Path) -> Dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Missing config file: {path}")
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)

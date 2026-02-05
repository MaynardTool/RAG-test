from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppPaths:
    root: Path
    uploads: Path
    vector_db: Path
    db_path: Path

    @staticmethod
    def from_config(root: Path, config: dict) -> "AppPaths":
        uploads = root / config["paths"]["uploads"]
        vector_db = root / config["paths"]["vector_db"]
        db_path = root / config["database"]["path"]
        uploads.mkdir(parents=True, exist_ok=True)
        vector_db.mkdir(parents=True, exist_ok=True)
        return AppPaths(root=root, uploads=uploads, vector_db=vector_db, db_path=db_path)

"""配置加载。所有路径都相对项目根目录，避免 labs 在不同目录下跑就找不到文件。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "lab.yaml"


class Config(dict):
    """一个支持点式取值的 dict，外加几个路径快捷方法。"""

    def __init__(self, raw: dict[str, Any], root: Path = ROOT):
        super().__init__(raw)
        self.root = Path(root)

    def section(self, name: str) -> dict[str, Any]:
        value = self.get(name, {})
        return value if isinstance(value, dict) else {}

    def get_in(self, *keys: str, default: Any = None) -> Any:
        node: Any = self
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def dir(self, key: str, create: bool = True) -> Path:
        """paths 段里登记的目录，例如 cfg.dir('outputs')。"""
        rel = self.section("paths").get(key, key)
        path = self.root / rel
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def file(self, key: str, *parts: str, create_parent: bool = True) -> Path:
        path = self.dir(key, create=True).joinpath(*parts)
        if create_parent:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_dirs(self) -> None:
        for key in self.section("paths"):
            self.dir(key)


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.exists():
        raise FileNotFoundError(f"找不到配置文件: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return Config(raw, root=cfg_path.resolve().parent.parent)

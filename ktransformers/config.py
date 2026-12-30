import os
import shutil
from typing import Any

import yaml


class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class Config(metaclass=Singleton):
    """Minimal runtime configuration used by TandemMoE operators."""

    CONFIG_FILE_NAME = "config.yaml"

    @staticmethod
    def _base_path() -> str:
        return os.path.dirname(__file__)

    @staticmethod
    def to_path(path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(Config._base_path(), path)

    @staticmethod
    def load() -> dict[str, Any]:
        base_path = Config._base_path()
        default_config = os.path.join(base_path, "configs", Config.CONFIG_FILE_NAME)
        if not os.path.exists(default_config):
            raise FileNotFoundError(f"Missing TandemMoE config file: {default_config}")

        localstore_path = os.path.join(os.path.expanduser("~"), ".ktransformers")
        os.makedirs(localstore_path, exist_ok=True)
        config_path = os.path.join(localstore_path, Config.CONFIG_FILE_NAME)
        if not os.path.exists(config_path):
            shutil.copyfile(default_config, config_path)

        with open(config_path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    def __init__(self):
        cfg = self.load()
        self.base_path = self._base_path()
        self.user_path = os.path.expanduser("~")
        self.localstore_path = os.path.join(self.user_path, ".ktransformers")

        ext_cfg = cfg.get("ext", {})
        self.ext = ext_cfg
        self.cpu_infer = int(ext_cfg.get("cpu_infer", 10))

        self.long_context_config = cfg.get("long_context", {})
        self.model = cfg.get("model", {})
        self.model_device = self.model.get("device", "cuda:0")

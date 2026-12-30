import json
import os
import threading
from typing import Any, Dict, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


PACKED_STORE_FORMAT = "tandem-marlin-store-v1"
PACKED_EXPERT_FORMAT = "tandem-marlin-expert-v1"


class MarlinPackedExpertStore:
    """Lazy per-expert storage for already packed Marlin tensors."""

    def __init__(
        self,
        root: str,
        model_metadata: Dict[str, Any],
        writable: bool = False,
    ):
        self.root = os.path.abspath(root)
        self.manifest_path = os.path.join(self.root, "manifest.json")
        self.model_metadata = dict(model_metadata)
        self.writable = bool(writable)
        self._lock = threading.RLock()
        self.manifest = self._load_or_create_manifest()

    def _load_or_create_manifest(self) -> Dict[str, Any]:
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if manifest.get("format") != PACKED_STORE_FORMAT:
                raise ValueError(
                    f"Unsupported Marlin packed store format: {manifest.get('format')}"
                )
            expected = self.model_metadata
            actual = manifest.get("model", {})
            checked_keys = (
                "architecture",
                "num_layers",
                "num_experts_per_layer",
                "hidden_size",
                "intermediate_size",
            )
            mismatches = [
                key for key in checked_keys
                if expected.get(key) is not None
                and actual.get(key) is not None
                and expected.get(key) != actual.get(key)
            ]
            if mismatches:
                details = ", ".join(
                    f"{key}: expected={expected.get(key)} actual={actual.get(key)}"
                    for key in mismatches
                )
                raise ValueError(f"Marlin packed store model mismatch: {details}")
            return manifest

        if not self.writable:
            raise FileNotFoundError(
                f"Marlin packed store manifest not found: {self.manifest_path}"
            )
        os.makedirs(self.root, exist_ok=True)
        manifest = {
            "format": PACKED_STORE_FORMAT,
            "model": self.model_metadata,
            "experts": {},
        }
        self._write_manifest(manifest)
        return manifest

    def _write_manifest(self, manifest: Optional[Dict[str, Any]] = None) -> None:
        if manifest is None:
            manifest = self.manifest
        os.makedirs(self.root, exist_ok=True)
        temporary_path = self.manifest_path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(temporary_path, self.manifest_path)

    @staticmethod
    def _expert_key(layer_idx: int, expert_idx: int) -> str:
        return f"{int(layer_idx)}:{int(expert_idx)}"

    def _relative_expert_path(self, layer_idx: int, expert_idx: int) -> str:
        return os.path.join(
            f"layer_{int(layer_idx):03d}",
            f"expert_{int(expert_idx):03d}.safetensors",
        )

    def has_expert(self, layer_idx: int, expert_idx: int) -> bool:
        item = self.manifest["experts"].get(self._expert_key(layer_idx, expert_idx))
        if item is None:
            return False
        return os.path.exists(os.path.join(self.root, item["file"]))

    def first_expert(self) -> Optional[Tuple[int, int]]:
        if not self.manifest["experts"]:
            return None
        key = min(
            self.manifest["experts"],
            key=lambda item: tuple(int(value) for value in item.split(":")),
        )
        layer_idx, expert_idx = key.split(":")
        return int(layer_idx), int(expert_idx)

    def get_tensor_shape(
        self,
        layer_idx: int,
        expert_idx: int,
        tensor_name: str,
    ) -> torch.Size:
        item = self.manifest["experts"][self._expert_key(layer_idx, expert_idx)]
        path = os.path.join(self.root, item["file"])
        with safe_open(path, framework="pt", device="cpu") as handle:
            return torch.Size(handle.get_slice(tensor_name).get_shape())

    def load_expert(self, layer_idx: int, expert_idx: int) -> Dict[str, Any]:
        key = self._expert_key(layer_idx, expert_idx)
        item = self.manifest["experts"].get(key)
        if item is None:
            raise KeyError(f"Packed expert not found: layer={layer_idx} expert={expert_idx}")
        path = os.path.join(self.root, item["file"])
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            if metadata.get("format") != PACKED_EXPERT_FORMAT:
                raise ValueError(f"Invalid packed expert file: {path}")
            projection_metadata = json.loads(metadata["projection_metadata"])
            result = {}
            for projection in ("gate", "up", "down"):
                result[projection] = {
                    "qweight": handle.get_tensor(f"{projection}.qweight"),
                    "scales": handle.get_tensor(f"{projection}.scales"),
                    "g_idx": handle.get_tensor(f"{projection}.g_idx"),
                    "sort_indices": handle.get_tensor(f"{projection}.sort_indices"),
                    "metadata": projection_metadata[projection],
                }
        return result

    def save_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        projections: Dict[str, Dict[str, Any]],
    ) -> str:
        if not self.writable:
            raise PermissionError("Marlin packed store is read-only")
        relative_path = self._relative_expert_path(layer_idx, expert_idx)
        output_path = os.path.join(self.root, relative_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        tensors = {}
        projection_metadata = {}
        for projection in ("gate", "up", "down"):
            state = projections[projection]
            projection_metadata[projection] = state["metadata"]
            for tensor_name in ("qweight", "scales", "g_idx", "sort_indices"):
                tensor = state[tensor_name].detach().to("cpu").contiguous()
                tensors[f"{projection}.{tensor_name}"] = tensor

        temporary_path = output_path + ".tmp"
        save_file(
            tensors,
            temporary_path,
            metadata={
                "format": PACKED_EXPERT_FORMAT,
                "layer_idx": str(int(layer_idx)),
                "expert_idx": str(int(expert_idx)),
                "projection_metadata": json.dumps(
                    projection_metadata,
                    ensure_ascii=True,
                    sort_keys=True,
                ),
            },
        )
        os.replace(temporary_path, output_path)
        with self._lock:
            self.manifest["experts"][self._expert_key(layer_idx, expert_idx)] = {
                "file": relative_path,
                "bytes": os.path.getsize(output_path),
            }
            self._write_manifest()
        return output_path

    def expert_count(self) -> int:
        return len(self.manifest["experts"])

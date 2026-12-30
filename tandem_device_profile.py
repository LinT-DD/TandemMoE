"""Portable device profiles and GPU expert-capacity helpers for TandemMoE."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import sys
from typing import Any


DEVICE_PROFILE_FORMAT = "tandem-device-profile-v1"


def parse_gpu_expert_slots(value: str | int | None) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    try:
        slots = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("gpu_expert_slots must be 'auto' or an integer") from exc
    if slots < 0:
        raise ValueError("gpu_expert_slots must be non-negative")
    return slots


def _read_first_cpu_model() -> str | None:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() in {"model name", "Hardware"}:
            return value.strip()
    return None


def _physical_cpu_topology(
    root: str | os.PathLike[str] = "/sys/devices/system/cpu",
) -> tuple[int | None, int | None]:
    packages: dict[int, set[int]] = {}
    for cpu_dir in Path(root).glob("cpu[0-9]*"):
        topology = cpu_dir / "topology"
        try:
            package_id = int(
                (topology / "physical_package_id").read_text(encoding="ascii").strip()
            )
            core_id = int(
                (topology / "core_id").read_text(encoding="ascii").strip()
            )
        except (OSError, ValueError):
            continue
        packages.setdefault(package_id, set()).add(core_id)
    if not packages:
        return None, None
    return len(packages), sum(len(cores) for cores in packages.values())


def collect_hardware_fingerprint(torch_module: Any | None = None) -> dict[str, Any]:
    sockets, physical_cores = _physical_cpu_topology()
    fingerprint: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_model": _read_first_cpu_model(),
        "cpu_logical_count": os.cpu_count(),
        "cpu_socket_count": sockets,
        "cpu_physical_core_count": physical_cores,
    }
    if torch_module is None:
        try:
            import torch as torch_module
        except Exception:
            torch_module = None
    if torch_module is None:
        return fingerprint

    fingerprint["torch_version"] = str(getattr(torch_module, "__version__", "unknown"))
    fingerprint["torch_cuda_version"] = str(
        getattr(getattr(torch_module, "version", None), "cuda", None)
    )
    try:
        cuda_available = bool(torch_module.cuda.is_available())
    except Exception:
        cuda_available = False
    fingerprint["cuda_available"] = cuda_available
    if not cuda_available:
        return fingerprint

    device = int(torch_module.cuda.current_device())
    properties = torch_module.cuda.get_device_properties(device)
    fingerprint["gpu"] = {
        "index": device,
        "name": str(getattr(properties, "name", "unknown")),
        "uuid": str(getattr(properties, "uuid", "")) or None,
        "total_memory_bytes": int(getattr(properties, "total_memory", 0)),
        "compute_capability": [
            int(getattr(properties, "major", 0)),
            int(getattr(properties, "minor", 0)),
        ],
        "multiprocessor_count": int(
            getattr(properties, "multi_processor_count", 0)
        ),
    }
    return fingerprint


def compare_hardware_fingerprints(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> list[str]:
    mismatches = []
    expected_gpu = expected.get("gpu") or {}
    actual_gpu = actual.get("gpu") or {}
    for key in ("name", "compute_capability"):
        if expected_gpu.get(key) and expected_gpu.get(key) != actual_gpu.get(key):
            mismatches.append(
                f"gpu.{key}: profile={expected_gpu.get(key)!r} "
                f"current={actual_gpu.get(key)!r}"
            )
    expected_memory = int(expected_gpu.get("total_memory_bytes") or 0)
    actual_memory = int(actual_gpu.get("total_memory_bytes") or 0)
    if expected_memory and actual_memory:
        difference = abs(expected_memory - actual_memory)
        if difference > max(256 * 1024**2, int(expected_memory * 0.02)):
            mismatches.append(
                "gpu.total_memory_bytes: "
                f"profile={expected_memory} current={actual_memory}"
            )
    for key in ("cpu_model", "cpu_physical_core_count"):
        if expected.get(key) and expected.get(key) != actual.get(key):
            mismatches.append(
                f"{key}: profile={expected.get(key)!r} current={actual.get(key)!r}"
            )
    return mismatches


def load_device_profile(path: str | os.PathLike[str]) -> dict[str, Any]:
    profile_path = Path(path).resolve()
    with profile_path.open(encoding="utf-8") as handle:
        profile = json.load(handle)
    if not isinstance(profile, dict):
        raise ValueError("device profile must be a JSON object")
    if profile.get("format") != DEVICE_PROFILE_FORMAT:
        raise ValueError(
            f"unsupported device profile format: {profile.get('format')!r}"
        )
    profile["_profile_path"] = str(profile_path)
    return profile


def write_device_profile(
    path: str | os.PathLike[str],
    profile: dict[str, Any],
) -> str:
    output_path = Path(path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = dict(profile)
    document.pop("_profile_path", None)
    document["format"] = DEVICE_PROFILE_FORMAT
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
    os.replace(temporary_path, output_path)
    return str(output_path)


def _explicit_cli_destinations(argv: list[str]) -> set[str]:
    destinations = set()
    for item in argv:
        if not item.startswith("--"):
            continue
        option = item.split("=", 1)[0]
        if option.startswith("--no-"):
            option = "--" + option[5:]
        destinations.add(option[2:].replace("-", "_"))
    return destinations


def _resolve_profile_path(profile_path: str, value: Any) -> Any:
    if not isinstance(value, str) or not value:
        return value
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((Path(profile_path).parent / path).resolve())


def apply_device_profile(
    args: Any,
    profile: dict[str, Any],
    argv: list[str] | None = None,
) -> list[str]:
    """Apply profile defaults while preserving every explicit CLI argument."""

    argv = list(sys.argv[1:] if argv is None else argv)
    explicit = _explicit_cli_destinations(argv)
    runtime = profile.get("runtime") or {}
    artifacts = profile.get("artifacts") or {}
    profile_path = str(profile["_profile_path"])
    path_fields = {
        "model_path",
        "gguf_path",
        "performance_model_path",
        "decode_heat_path",
        "marlin_packed_store",
    }
    applied = []
    for source in (profile.get("model") or {}, artifacts, runtime):
        if not isinstance(source, dict):
            continue
        for destination, value in source.items():
            if destination in explicit or not hasattr(args, destination):
                continue
            if destination in path_fields:
                value = _resolve_profile_path(profile_path, value)
            setattr(args, destination, value)
            applied.append(destination)
    return applied


def packed_store_summary(path: str | os.PathLike[str]) -> dict[str, Any]:
    root = Path(path).resolve()
    with (root / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    experts = manifest.get("experts") or {}
    sizes = [
        int(item.get("bytes") or 0)
        for item in experts.values()
        if isinstance(item, dict) and int(item.get("bytes") or 0) > 0
    ]
    if not sizes:
        raise ValueError(f"packed store has no expert byte metadata: {root}")
    sizes.sort()
    return {
        "root": str(root),
        "format": manifest.get("format"),
        "model": manifest.get("model") or {},
        "expert_count": len(sizes),
        "minimum_expert_file_bytes": sizes[0],
        "median_expert_file_bytes": sizes[len(sizes) // 2],
        "maximum_expert_file_bytes": sizes[-1],
    }


def resolve_safe_gpu_slots(
    *,
    free_bytes: int,
    total_bytes: int,
    slot_bytes: int,
    requested_slots: int,
    minimum_slots: int,
    reserve_bytes: int = 0,
    reserve_ratio: float = 0.05,
    memory_ratio: float = 1.0,
    allow_partial_layers: bool = False,
) -> tuple[int, dict[str, int | float | bool]]:
    if slot_bytes <= 0:
        raise ValueError("slot_bytes must be positive")
    if minimum_slots < 0:
        raise ValueError("minimum_slots must be non-negative")
    if requested_slots < minimum_slots and not allow_partial_layers:
        raise ValueError("requested_slots must be at least minimum_slots")
    ratio = min(1.0, max(0.0, float(memory_ratio)))
    ratio_budget = int(max(0, total_bytes) * ratio)
    required_reserve = max(
        max(0, int(reserve_bytes)),
        int(max(0, total_bytes) * max(0.0, float(reserve_ratio))),
    )
    free_budget = max(0, int(free_bytes) - required_reserve)
    usable_bytes = min(free_budget, ratio_budget) if ratio_budget else free_budget
    capacity = usable_bytes // int(slot_bytes)
    if capacity < minimum_slots and not allow_partial_layers:
        raise RuntimeError(
            "insufficient free GPU memory for one expert slot per layer: "
            f"capacity={capacity} minimum={minimum_slots} "
            f"free_bytes={free_bytes} reserve_bytes={required_reserve} "
            f"slot_bytes={slot_bytes}"
        )
    effective_slots = max(0, min(int(requested_slots), int(capacity)))
    return effective_slots, {
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
        "slot_bytes": int(slot_bytes),
        "requested_slots": int(requested_slots),
        "minimum_slots": int(minimum_slots),
        "reserve_bytes": int(required_reserve),
        "usable_bytes": int(usable_bytes),
        "capacity_slots": int(capacity),
        "effective_slots": int(effective_slots),
        "memory_ratio": ratio,
        "partial_layer_residency": bool(effective_slots < minimum_slots),
    }

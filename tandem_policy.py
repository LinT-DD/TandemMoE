"""Portable policy selection for the unified TandemMoE runtime."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import statistics
from typing import Any


@dataclass(frozen=True)
class TandemPolicyDecision:
    mode: str
    reason: str
    estimated_deadline_ms: float | None = None
    feasible_transfer_ratio: float | None = None
    median_cpu_gpu_ratio: float | None = None
    profiled_experts: int = 0


def parse_cpu_infer_threads(value: str | int | None) -> str | int | None:
    if value is None or value == "auto":
        return value
    try:
        threads = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("cpu_infer_threads must be 'auto' or an integer") from exc
    if threads < 2:
        raise ValueError("cpu_infer_threads must be at least 2")
    return threads


def parse_expert_cache_size(value: str | int) -> str | int:
    if isinstance(value, int):
        parsed = value
    else:
        text = str(value).strip().lower()
        if text == "auto":
            return "auto"
        parsed = int(text)
    if parsed < 1:
        raise ValueError("expert cache size must be at least 1")
    return parsed


def resolve_layer_cache_sizes(
    cache_size: str | int,
    layer_cache_sizes: str | None,
    *,
    num_layers: int,
    num_experts: int,
    total_slots: int | None = None,
    route_heat: dict[str, Any] | None = None,
    allow_zero_slots: bool = False,
    first_moe_layer: int = 0,
) -> list[int]:
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1")
    if num_experts < 1:
        raise ValueError("num_experts must be at least 1")
    first_moe = max(0, min(int(first_moe_layer or 0), num_layers))
    moe_layers = list(range(first_moe, num_layers))
    num_moe_layers = len(moe_layers)

    if layer_cache_sizes:
        if total_slots is not None:
            raise ValueError(
                "gpu_expert_slots and layer_cache_sizes cannot be used together"
            )
        values = [
            int(value.strip())
            for value in str(layer_cache_sizes).split(",")
            if value.strip()
        ]
        if len(values) != num_layers:
            raise ValueError(
                f"layer_cache_sizes requires {num_layers} entries, got {len(values)}"
            )
        min_entry = 0 if (allow_zero_slots or first_moe > 0) else 1
        if any(value < min_entry or value > num_experts for value in values):
            raise ValueError(
                f"layer_cache_sizes entries must be in [{min_entry}, {num_experts}]"
            )
        return values

    parsed = parse_expert_cache_size(cache_size)
    per_layer = num_experts if parsed == "auto" else min(parsed, num_experts)
    if num_moe_layers == 0:
        return [0] * num_layers
    if total_slots is not None:
        total_slots = int(total_slots)
        minimum_slots = 0 if allow_zero_slots else num_moe_layers
        maximum_slots = num_moe_layers * per_layer
        if first_moe > 0 and total_slots > maximum_slots and total_slots <= num_layers * per_layer:
            total_slots = maximum_slots
        if total_slots < minimum_slots or total_slots > maximum_slots:
            raise ValueError(
                f"gpu_expert_slots must be in [{minimum_slots}, {maximum_slots}]"
            )
        if total_slots == 0:
            return [0] * num_layers

        has_heat = isinstance(route_heat, dict) and bool(route_heat)
        if total_slots < num_moe_layers:
            # Extreme memory-constrained edge GPU: fewer total slots than MoE layers.
            # Assign one slot each to the highest-heat MoE layers first; keep colder
            # and dense layers at 0 GPU slots.
            capacities = [0] * num_layers
            if has_heat:
                layer_scores = []
                for layer_idx in moe_layers:
                    layer_heat = route_heat.get(
                        str(layer_idx),
                        route_heat.get(layer_idx, {}),
                    )
                    if not isinstance(layer_heat, dict):
                        layer_heat = {}
                    top_score = max(
                        (
                            max(0.0, float(layer_heat.get(str(e), layer_heat.get(e, 0.0))))
                            for e in range(num_experts)
                        ),
                        default=0.0,
                    )
                    layer_scores.append((top_score, -layer_idx, layer_idx))
                layer_scores.sort(reverse=True)
                for _, _, layer_idx in layer_scores[:total_slots]:
                    capacities[layer_idx] = 1
            else:
                # Evenly space available GPU slots across the MoE layers.
                for slot_idx in range(total_slots):
                    moe_pos = (slot_idx * num_moe_layers) // total_slots
                    while capacities[moe_layers[moe_pos]] >= 1:
                        moe_pos = (moe_pos + 1) % num_moe_layers
                    capacities[moe_layers[moe_pos]] = 1
            return capacities

        capacities = [0 if idx < first_moe else 1 for idx in range(num_layers)]
        remaining = total_slots - num_moe_layers
        if remaining == 0:
            return capacities

        marginal_slots = []
        if has_heat:
            for layer_idx in moe_layers:
                layer_heat = route_heat.get(
                    str(layer_idx),
                    route_heat.get(layer_idx, {}),
                )
                if not isinstance(layer_heat, dict):
                    layer_heat = {}
                counts = sorted(
                    (
                        max(
                            0.0,
                            float(
                                layer_heat.get(
                                    str(expert_idx),
                                    layer_heat.get(expert_idx, 0.0),
                                )
                            ),
                        )
                        for expert_idx in range(num_experts)
                    ),
                    reverse=True,
                )
                if not any(counts):
                    counts = [1.0] * num_experts
                for rank in range(1, per_layer):
                    marginal_slots.append((counts[rank], -rank, -layer_idx, layer_idx))
            marginal_slots.sort(reverse=True)
            for _, _, _, layer_idx in marginal_slots[:remaining]:
                capacities[layer_idx] += 1
            return capacities

        moe_pos = 0
        while remaining:
            layer_idx = moe_layers[moe_pos]
            if capacities[layer_idx] < per_layer:
                capacities[layer_idx] += 1
                remaining -= 1
            moe_pos = (moe_pos + 1) % num_moe_layers
        return capacities

    return [0 if idx < first_moe else per_layer for idx in range(num_layers)]


def _allowed_cpu_indices(
    topology_root: str | os.PathLike[str],
) -> set[int] | None:
    try:
        is_system_root = (
            Path(topology_root).resolve()
            == Path("/sys/devices/system/cpu").resolve()
        )
    except OSError:
        is_system_root = False
    if is_system_root and hasattr(os, "sched_getaffinity"):
        try:
            affinity = set(os.sched_getaffinity(0))
            if affinity:
                return affinity
        except OSError:
            pass
    return None


def _cgroup_cpu_quota(
    cgroup_root: str | os.PathLike[str] = "/sys/fs/cgroup",
) -> int | None:
    """Detect container CPU quota (cgroup v2 cpu.max or cgroup v1 cfs_quota_us)."""
    root = Path(cgroup_root)
    # cgroup v2: "quota period" (e.g., "800000 100000" or "max 100000")
    cpu_max = root / "cpu.max"
    try:
        if cpu_max.exists():
            parts = cpu_max.read_text(encoding="ascii").strip().split()
            if len(parts) >= 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, quota // period)
    except (OSError, ValueError):
        pass

    # cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    for sub in (root / "cpu", root):
        q_path = sub / "cpu.cfs_quota_us"
        p_path = sub / "cpu.cfs_period_us"
        try:
            if q_path.exists() and p_path.exists():
                quota = int(q_path.read_text(encoding="ascii").strip())
                period = int(p_path.read_text(encoding="ascii").strip())
                if quota > 0 and period > 0:
                    return max(1, quota // period)
        except (OSError, ValueError):
            continue
    return None


def recommend_cpu_infer_threads(
    *,
    topology_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    cgroup_root: str | os.PathLike[str] | None = None,
) -> int:
    """Prefer one socket's physical cores (capped by container cgroup CPU quota)."""

    allowed = _allowed_cpu_indices(topology_root)
    packages: dict[int, set[int]] = {}
    root = Path(topology_root)
    for cpu_dir in root.glob("cpu[0-9]*"):
        if allowed is not None:
            try:
                cpu_idx = int(cpu_dir.name[3:])
            except ValueError:
                continue
            if cpu_idx not in allowed:
                continue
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

    physical_cores_per_socket = [
        len(core_ids)
        for core_ids in packages.values()
        if core_ids
    ]
    if physical_cores_per_socket:
        recommended = max(2, min(physical_cores_per_socket))
    else:
        logical_cpus = len(allowed) if allowed else (os.cpu_count() or 2)
        recommended = max(2, logical_cpus // 2)

    if cgroup_root is not None:
        cg_quota = _cgroup_cpu_quota(cgroup_root)
    else:
        try:
            is_sys = Path(topology_root).resolve() == Path("/sys/devices/system/cpu").resolve()
        except OSError:
            is_sys = False
        cg_quota = _cgroup_cpu_quota() if is_sys else None
    if cg_quota is not None and cg_quota >= 2:
        recommended = max(2, min(recommended, cg_quota))
    return recommended


def physical_core_count(
    *,
    topology_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
) -> int:
    """Return distinct physical cores within the active affinity mask."""
    allowed = _allowed_cpu_indices(topology_root)
    cores: set[tuple[int, int]] = set()
    root = Path(topology_root)
    for cpu_dir in root.glob("cpu[0-9]*"):
        if allowed is not None:
            try:
                cpu_idx = int(cpu_dir.name[3:])
            except ValueError:
                continue
            if cpu_idx not in allowed:
                continue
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
        cores.add((package_id, core_id))
    if cores:
        return len(cores)
    logical_cpus = len(allowed) if allowed else (os.cpu_count() or 2)
    return max(1, logical_cpus // 2)


def resolve_cpu_infer_threads(value: str | int | None) -> int | None:
    parsed = parse_cpu_infer_threads(value)
    if parsed in (None, "auto"):
        return recommend_cpu_infer_threads() if parsed == "auto" else None
    # Cap AVX-512 CPUInfer workers at physical cores to avoid SMT port contention
    return min(int(parsed), physical_core_count())


def decode_heat_metadata_path(path: str) -> str:
    root, extension = os.path.splitext(path)
    return f"{root}.meta{extension or '.json'}"


def load_decode_heat_metadata(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    metadata_path = decode_heat_metadata_path(path)
    if not os.path.exists(metadata_path):
        return {}
    try:
        with open(metadata_path, encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def write_decode_heat_metadata(path: str, metadata: dict[str, Any]) -> str:
    metadata_path = decode_heat_metadata_path(path)
    temporary_path = metadata_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    os.replace(temporary_path, metadata_path)
    return metadata_path


def _load_performance_rows(path: str) -> list[dict[str, float]]:
    with open(path, encoding="utf-8") as handle:
        data: Any = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("performance profile must be a JSON object")

    rows = []
    for value in data.values():
        if not isinstance(value, dict):
            continue
        if not all(key in value for key in ("cpu_exec", "gpu_exec", "cpu_to_gpu")):
            continue
        row = {
            "cpu_exec": float(value["cpu_exec"]),
            "gpu_exec": float(value["gpu_exec"]),
            "cpu_to_gpu": float(value["cpu_to_gpu"]),
        }
        if min(row.values()) < 0.0:
            continue
        rows.append(row)
    return rows


def _has_decode_heat(path: str | None) -> bool:
    if not path or not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as handle:
            data: Any = json.load(handle)
    except Exception:
        return False
    if not isinstance(data, dict) or not data:
        return False

    def has_positive_count(value: Any) -> bool:
        if isinstance(value, dict):
            return any(has_positive_count(item) for item in value.values())
        try:
            return float(value) > 0.0
        except (TypeError, ValueError):
            return False

    return has_positive_count(data)


def select_tandem_policy(
    *,
    performance_model_path: str | None,
    decode_heat_path: str | None,
    prefill_heat_init: bool,
    lookahead_layers: int = 3,
    cpu_gpu_ratio_threshold: float = 3.0,
    request_tokens: int | None = None,
    short_request_static_tokens: int = 0,
    all_experts_resident: bool = False,
    transfer_chunks: int = 1,
    cuda_marlin_available: bool = False,
) -> TandemPolicyDecision:
    """Choose the lowest-risk TandemMoE policy from measured device costs.

    Dynamic movement is admitted only when at least one profiled expert can
    meet the estimated lookahead deadline. If movement is infeasible, compact
    experts stay on the CPU while larger experts use heat-guided GPU residency
    when a placement signal is available.
    """

    has_placement_signal = bool(prefill_heat_init or _has_decode_heat(decode_heat_path))
    if not performance_model_path or not os.path.exists(performance_model_path):
        if cuda_marlin_available:
            return TandemPolicyDecision(
                mode="dynamic",
                reason=(
                    "no offline performance profile provided; enabling startup "
                    "micro-calibration and hybrid CPU-GPU dynamic scheduling"
                ),
            )
        return TandemPolicyDecision(
            mode="cpu",
            reason="no device performance profile is available; using the conservative CPU route",
        )

    try:
        rows = _load_performance_rows(performance_model_path)
    except Exception as exc:
        return TandemPolicyDecision(
            mode="cpu",
            reason=f"device performance profile analysis failed ({exc}); using the CPU route",
        )

    if not rows:
        return TandemPolicyDecision(
            mode="cpu",
            reason="the device performance profile has no valid expert rows; using the CPU route",
        )

    lookahead = max(1, int(lookahead_layers))
    effective_chunks = max(1, min(3, int(transfer_chunks or 1)))
    per_layer_windows = [
        max(row["cpu_exec"], row["gpu_exec"])
        for row in rows
    ]
    estimated_deadline_ms = lookahead * statistics.median(per_layer_windows)
    feasible_count = sum(
        (row["cpu_to_gpu"] / effective_chunks) <= estimated_deadline_ms
        for row in rows
    )
    feasible_ratio = feasible_count / len(rows)
    cpu_gpu_ratios = [
        row["cpu_exec"] / max(row["gpu_exec"], 1e-9)
        for row in rows
    ]
    median_cpu_gpu_ratio = statistics.median(cpu_gpu_ratios)
    common = {
        "estimated_deadline_ms": estimated_deadline_ms,
        "feasible_transfer_ratio": feasible_ratio,
        "median_cpu_gpu_ratio": median_cpu_gpu_ratio,
        "profiled_experts": len(rows),
    }

    if all_experts_resident and has_placement_signal:
        return TandemPolicyDecision(
            mode="static",
            reason=(
                "the calibrated GPU capacity holds every model expert; "
                "stable residency avoids unnecessary dynamic bookkeeping"
            ),
            **common,
        )

    if feasible_count:
        request_budget = max(0, int(short_request_static_tokens))
        if (
            has_placement_signal
            and request_tokens is not None
            and int(request_tokens) <= request_budget
        ):
            return TandemPolicyDecision(
                mode="static",
                reason=(
                    f"request budget {int(request_tokens)} <= {request_budget}; "
                    "use stable heat-guided residency instead of starting "
                    "dynamic migration"
                ),
                **common,
            )
        return TandemPolicyDecision(
            mode="dynamic",
            reason=(
                f"{feasible_count}/{len(rows)} profiled transfers meet the estimated "
                f"{estimated_deadline_ms:.2f} ms deadline"
            ),
            **common,
        )

    if median_cpu_gpu_ratio <= max(1.0, float(cpu_gpu_ratio_threshold)):
        return TandemPolicyDecision(
            mode="cpu",
            reason=(
                f"0/{len(rows)} transfers meet the estimated "
                f"{estimated_deadline_ms:.2f} ms deadline and the median CPU/GPU "
                f"execution ratio {median_cpu_gpu_ratio:.2f} is within the "
                f"{cpu_gpu_ratio_threshold:.2f} CPU-route threshold"
            ),
            **common,
        )

    if has_placement_signal:
        return TandemPolicyDecision(
            mode="static",
            reason=(
                f"0/{len(rows)} profiled transfers meet the estimated "
                f"{estimated_deadline_ms:.2f} ms deadline; heat-guided residency "
                "avoids decode-time movement"
            ),
            **common,
        )

    return TandemPolicyDecision(
        mode="cpu",
        reason=(
            f"0/{len(rows)} profiled transfers meet the estimated "
            f"{estimated_deadline_ms:.2f} ms deadline and no placement heat is "
            "available"
        ),
        **common,
    )

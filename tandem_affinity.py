"""GPU-local main-thread affinity helpers for single-GPU decode."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterable


_CPU_DIR_PATTERN = re.compile(r"cpu([0-9]+)$")


@dataclass(frozen=True)
class DecodeMainAffinity:
    cpu: int
    numa_node: int | None
    pci_address: str | None
    mode: str


def parse_decode_main_cpu(value: str | int | None) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"auto", "none"}:
            return normalized
        value = normalized
    try:
        cpu = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("decode_main_cpu must be 'auto', 'none', or a CPU id") from exc
    if cpu < 0:
        raise ValueError("decode_main_cpu must be non-negative")
    return cpu


def _normalize_pci_address(value: str) -> str:
    address = value.strip().lower()
    if address.count(":") == 2:
        return address
    if address.count(":") == 3:
        domain, bus, device_function = address.split(":", 2)
        return f"{int(domain, 16):04x}:{bus}:{device_function}"
    raise ValueError(f"invalid PCI address: {value}")


def _cuda_pci_from_properties(properties: Any) -> str | None:
    domain = getattr(properties, "pci_domain_id", None)
    bus = getattr(properties, "pci_bus_id", None)
    device = getattr(properties, "pci_device_id", None)
    if domain is None or bus is None or device is None:
        return None
    return f"{int(domain):04x}:{int(bus):02x}:{int(device):02x}.0"


def _read_nvidia_gpu_uuid(information_path: Path) -> str | None:
    try:
        text = information_path.read_text(encoding="ascii")
    except OSError:
        return None
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() == "GPU UUID":
            return value.strip()
    return None


def resolve_cuda_pci_address(
    torch_module: Any,
    *,
    proc_gpu_root: str | os.PathLike[str] = "/proc/driver/nvidia/gpus",
) -> str:
    device = torch_module.cuda.current_device()
    properties = torch_module.cuda.get_device_properties(device)
    direct_address = _cuda_pci_from_properties(properties)
    if direct_address is not None:
        return _normalize_pci_address(direct_address)

    device_uuid = str(getattr(properties, "uuid", "")).strip().lower()
    if not device_uuid:
        raise RuntimeError("CUDA device properties expose neither PCI ids nor a UUID")

    root = Path(proc_gpu_root)
    for information_path in root.glob("*/information"):
        candidate_uuid = _read_nvidia_gpu_uuid(information_path)
        if candidate_uuid and candidate_uuid.lower() == device_uuid:
            return _normalize_pci_address(information_path.parent.name)
    raise RuntimeError(f"CUDA device UUID {device_uuid} was not found under {root}")


def _read_cpu_list(path: Path) -> set[int]:
    text = path.read_text(encoding="ascii").strip()
    cpus: set[int] = set()
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            cpus.update(range(int(start_text), int(end_text) + 1))
        else:
            cpus.add(int(item))
    return cpus


def _node_cpus(node_path: Path) -> set[int]:
    cpulist_path = node_path / "cpulist"
    if cpulist_path.exists():
        return _read_cpu_list(cpulist_path)

    cpus = set()
    for cpu_path in node_path.glob("cpu[0-9]*"):
        match = _CPU_DIR_PATTERN.fullmatch(cpu_path.name)
        if match:
            cpus.add(int(match.group(1)))
    return cpus


def _physical_thread_candidates(cpus: Iterable[int], cpu_root: Path) -> list[int]:
    physical = []
    for cpu in sorted(set(cpus)):
        siblings_path = cpu_root / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        try:
            siblings = _read_cpu_list(siblings_path)
        except (OSError, ValueError):
            continue
        if siblings and cpu == min(siblings):
            physical.append(cpu)
    return physical


def _thread_siblings(cpu: int, cpu_root: Path) -> set[int]:
    siblings_path = cpu_root / f"cpu{cpu}" / "topology" / "thread_siblings_list"
    try:
        siblings = _read_cpu_list(siblings_path)
    except (OSError, ValueError):
        return {cpu}
    return siblings or {cpu}


def _irq_pressure_by_cpu(
    cpus: Iterable[int],
    *,
    cpu_root: Path,
    irq_root: Path,
) -> dict[int, float]:
    candidates = sorted(set(int(cpu) for cpu in cpus))
    sibling_sets = {
        cpu: _thread_siblings(cpu, cpu_root)
        for cpu in candidates
    }
    pressure = {cpu: 0.0 for cpu in candidates}
    try:
        affinity_paths = list(irq_root.glob("*/smp_affinity_list"))
    except OSError:
        return pressure

    for affinity_path in affinity_paths:
        try:
            irq_cpus = _read_cpu_list(affinity_path)
        except (OSError, ValueError):
            continue
        if not irq_cpus:
            continue
        irq_width = len(irq_cpus)
        for cpu, siblings in sibling_sets.items():
            overlap = len(siblings.intersection(irq_cpus))
            if overlap:
                # A dedicated IRQ can preempt the decode submission thread
                # directly or through its SMT sibling. Broad masks contribute
                # only their proportional share.
                pressure[cpu] += overlap / irq_width
    return pressure


def _select_best_cpu_from_pool(
    pool: Iterable[int],
    *,
    cpu_root: Path,
    irq_root: Path,
) -> int:
    eligible = sorted(set(int(cpu) for cpu in pool))
    if not eligible:
        raise RuntimeError("no eligible CPU cores are available in the affinity mask")
    physical_cpus = _physical_thread_candidates(eligible, cpu_root)
    candidates = physical_cpus or eligible
    irq_pressure = _irq_pressure_by_cpu(
        candidates,
        cpu_root=cpu_root,
        irq_root=irq_root,
    )
    # The CPUInfer task queue owns backend worker zero; the Python thread is
    # primarily latency-sensitive CUDA submission. Prefer an IRQ-light core,
    # with the highest CPU id as a deterministic tie breaker.
    return min(candidates, key=lambda cpu: (irq_pressure[cpu], -cpu))


def select_gpu_local_cpu(
    pci_address: str | None,
    allowed_cpus: Iterable[int],
    *,
    pci_root: str | os.PathLike[str] = "/sys/bus/pci/devices",
    node_root: str | os.PathLike[str] = "/sys/devices/system/node",
    cpu_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    irq_root: str | os.PathLike[str] = "/proc/irq",
) -> tuple[int, int | None]:
    allowed_set = {int(cpu) for cpu in allowed_cpus}
    if not allowed_set:
        raise RuntimeError("allowed_cpus must not be empty")

    numa_node: int | None = None
    if pci_address:
        normalized_pci = _normalize_pci_address(pci_address)
        numa_path = Path(pci_root) / normalized_pci / "numa_node"
        try:
            parsed_node = int(numa_path.read_text(encoding="ascii").strip())
            if parsed_node >= 0:
                numa_node = parsed_node
        except (OSError, ValueError):
            numa_node = None

    # Single-socket consumer/edge desktops, laptops, WSL2, and integrated SoCs
    # expose numa_node == -1 or omit PCI NUMA sysfs entries. Fall back cleanly
    # to the active affinity pool while still avoiding SMT siblings and IRQs.
    if numa_node is None:
        selected = _select_best_cpu_from_pool(
            allowed_set,
            cpu_root=Path(cpu_root),
            irq_root=Path(irq_root),
        )
        return selected, None

    local_cpus = _node_cpus(Path(node_root) / f"node{numa_node}")
    eligible_cpus = local_cpus.intersection(allowed_set)
    if not eligible_cpus:
        raise RuntimeError(
            f"no allowed CPU is local to GPU {normalized_pci} on NUMA node {numa_node}"
        )

    selected = _select_best_cpu_from_pool(
        eligible_cpus,
        cpu_root=Path(cpu_root),
        irq_root=Path(irq_root),
    )
    return selected, numa_node


def bind_decode_main_thread(
    spec: str | int | None,
    torch_module: Any,
    *,
    get_affinity: Callable[[int], set[int]] = os.sched_getaffinity,
    set_affinity: Callable[[int, set[int]], None] = os.sched_setaffinity,
    proc_gpu_root: str | os.PathLike[str] = "/proc/driver/nvidia/gpus",
    pci_root: str | os.PathLike[str] = "/sys/bus/pci/devices",
    node_root: str | os.PathLike[str] = "/sys/devices/system/node",
    cpu_root: str | os.PathLike[str] = "/sys/devices/system/cpu",
    irq_root: str | os.PathLike[str] = "/proc/irq",
) -> DecodeMainAffinity | None:
    parsed = parse_decode_main_cpu(spec)
    if parsed in (None, "none"):
        return None

    allowed_cpus = set(get_affinity(0))
    if isinstance(parsed, int):
        if parsed not in allowed_cpus:
            raise RuntimeError(
                f"requested decode main CPU {parsed} is outside the allowed affinity "
                f"{sorted(allowed_cpus)}"
            )
        set_affinity(0, {parsed})
        return DecodeMainAffinity(
            cpu=parsed,
            numa_node=None,
            pci_address=None,
            mode="explicit",
        )

    try:
        pci_address: str | None = resolve_cuda_pci_address(
            torch_module,
            proc_gpu_root=proc_gpu_root,
        )
    except Exception:
        pci_address = None
    cpu, numa_node = select_gpu_local_cpu(
        pci_address,
        allowed_cpus,
        pci_root=pci_root,
        node_root=node_root,
        cpu_root=cpu_root,
        irq_root=irq_root,
    )
    set_affinity(0, {cpu})
    return DecodeMainAffinity(
        cpu=cpu,
        numa_node=numa_node,
        pci_address=pci_address,
        mode="auto",
    )

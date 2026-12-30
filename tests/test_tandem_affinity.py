from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tandem_affinity import (
    bind_decode_main_thread,
    parse_decode_main_cpu,
    resolve_cuda_pci_address,
    select_gpu_local_cpu,
)


class FakeProperties:
    uuid = "GPU-test-uuid"


class FakeCuda:
    @staticmethod
    def current_device():
        return 0

    @staticmethod
    def get_device_properties(device):
        assert device == 0
        return FakeProperties()


class FakeTorch:
    cuda = FakeCuda()


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def test_parse_decode_main_cpu():
    assert parse_decode_main_cpu("auto") == "auto"
    assert parse_decode_main_cpu("none") == "none"
    assert parse_decode_main_cpu("12") == 12
    assert parse_decode_main_cpu(4) == 4


def test_resolve_cuda_pci_address_from_uuid(tmp_path):
    information = tmp_path / "proc" / "0000:3b:00.0" / "information"
    _write(
        information,
        "Model: NVIDIA GPU\nGPU UUID: GPU-test-uuid\nBus Location: 0000:3b:00.0\n",
    )

    assert (
        resolve_cuda_pci_address(FakeTorch(), proc_gpu_root=tmp_path / "proc")
        == "0000:3b:00.0"
    )


def test_select_gpu_local_physical_cpu(tmp_path):
    pci_root = tmp_path / "pci"
    node_root = tmp_path / "node"
    cpu_root = tmp_path / "cpu"
    _write(pci_root / "0000:3b:00.0" / "numa_node", "0\n")
    _write(node_root / "node0" / "cpulist", "0,2,40,42\n")
    _write(cpu_root / "cpu0" / "topology" / "thread_siblings_list", "0,40\n")
    _write(cpu_root / "cpu2" / "topology" / "thread_siblings_list", "2,42\n")
    _write(cpu_root / "cpu40" / "topology" / "thread_siblings_list", "0,40\n")
    _write(cpu_root / "cpu42" / "topology" / "thread_siblings_list", "2,42\n")

    selected = select_gpu_local_cpu(
        "0000:3b:00.0",
        {2, 40, 42},
        pci_root=pci_root,
        node_root=node_root,
        cpu_root=cpu_root,
        irq_root=tmp_path / "irq",
    )

    assert selected == (2, 0)


def test_select_gpu_local_cpu_avoids_dedicated_irq_on_smt_sibling(tmp_path):
    pci_root = tmp_path / "pci"
    node_root = tmp_path / "node"
    cpu_root = tmp_path / "cpu"
    irq_root = tmp_path / "irq"
    _write(pci_root / "0000:3b:00.0" / "numa_node", "0\n")
    _write(node_root / "node0" / "cpulist", "0,2,4,40,42,44\n")
    for cpu, siblings in {
        0: "0,40\n",
        2: "2,42\n",
        4: "4,44\n",
        40: "0,40\n",
        42: "2,42\n",
        44: "4,44\n",
    }.items():
        _write(
            cpu_root / f"cpu{cpu}" / "topology" / "thread_siblings_list",
            siblings,
        )
    _write(irq_root / "10" / "smp_affinity_list", "0,2,4,40,42,44\n")
    _write(irq_root / "11" / "smp_affinity_list", "44\n")

    selected = select_gpu_local_cpu(
        "0000:3b:00.0",
        {0, 2, 4, 40, 42, 44},
        pci_root=pci_root,
        node_root=node_root,
        cpu_root=cpu_root,
        irq_root=irq_root,
    )

    assert selected == (2, 0)


def test_bind_auto_changes_only_calling_thread_affinity(tmp_path):
    pci_root = tmp_path / "pci"
    node_root = tmp_path / "node"
    cpu_root = tmp_path / "cpu"
    proc_root = tmp_path / "proc"
    _write(pci_root / "0000:3b:00.0" / "numa_node", "0\n")
    _write(node_root / "node0" / "cpulist", "0,2,40,42\n")
    _write(cpu_root / "cpu0" / "topology" / "thread_siblings_list", "0,40\n")
    _write(cpu_root / "cpu2" / "topology" / "thread_siblings_list", "2,42\n")
    _write(proc_root / "0000:3b:00.0" / "information", "GPU UUID: GPU-test-uuid\n")
    affinity_calls = []

    result = bind_decode_main_thread(
        "auto",
        FakeTorch(),
        get_affinity=lambda pid: {0, 2, 40, 42},
        set_affinity=lambda pid, cpus: affinity_calls.append((pid, cpus)),
        proc_gpu_root=proc_root,
        pci_root=pci_root,
        node_root=node_root,
        cpu_root=cpu_root,
        irq_root=tmp_path / "irq",
    )

    assert result is not None
    assert result.cpu == 2
    assert result.numa_node == 0
    assert affinity_calls == [(0, {2})]


def test_single_socket_negative_numa_node_falls_back_cleanly(tmp_path):
    pci_root = tmp_path / "pci"
    cpu_root = tmp_path / "cpu"
    _write(pci_root / "0000:01:00.0" / "numa_node", "-1\n")
    _write(cpu_root / "cpu0" / "topology" / "thread_siblings_list", "0,8\n")
    _write(cpu_root / "cpu4" / "topology" / "thread_siblings_list", "4,12\n")
    _write(cpu_root / "cpu8" / "topology" / "thread_siblings_list", "0,8\n")
    _write(cpu_root / "cpu12" / "topology" / "thread_siblings_list", "4,12\n")

    selected, numa_node = select_gpu_local_cpu(
        "0000:01:00.0",
        {0, 4, 8, 12},
        pci_root=pci_root,
        node_root=tmp_path / "node",
        cpu_root=cpu_root,
        irq_root=tmp_path / "irq",
    )

    assert selected == 4
    assert numa_node is None

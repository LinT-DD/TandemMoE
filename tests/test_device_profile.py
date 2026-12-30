import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tandem_device_profile import (
    DEVICE_PROFILE_FORMAT,
    apply_device_profile,
    compare_hardware_fingerprints,
    load_device_profile,
    parse_gpu_expert_slots,
    resolve_safe_gpu_slots,
    write_device_profile,
)


def test_gpu_expert_slot_parser_accepts_auto_and_integer():
    assert parse_gpu_expert_slots("auto") == "auto"
    assert parse_gpu_expert_slots("128") == 128
    assert parse_gpu_expert_slots(64) == 64


def test_safe_gpu_slots_respect_free_memory_reserve_and_request():
    gib = 1024**3
    effective, report = resolve_safe_gpu_slots(
        free_bytes=12 * gib,
        total_bytes=16 * gib,
        slot_bytes=100 * 1024**2,
        requested_slots=120,
        minimum_slots=32,
        reserve_bytes=1 * gib,
        reserve_ratio=0.05,
        memory_ratio=1.0,
    )

    assert effective == 112
    assert report["capacity_slots"] == 112
    assert report["reserve_bytes"] == gib


def test_device_profile_paths_are_relative_and_cli_values_win(tmp_path):
    profile_path = tmp_path / "profiles" / "device.json"
    performance_path = tmp_path / "profiles" / "performance.json"
    performance_path.parent.mkdir(parents=True)
    performance_path.write_text("{}", encoding="utf-8")
    write_device_profile(
        profile_path,
        {
            "format": DEVICE_PROFILE_FORMAT,
            "model": {
                "model_path": "../model",
                "gguf_path": "../model.gguf",
            },
            "artifacts": {
                "performance_model_path": "performance.json",
            },
            "runtime": {
                "cpu_infer_threads": 20,
                "gpu_expert_slots": 128,
            },
        },
    )
    profile = load_device_profile(profile_path)
    args = argparse.Namespace(
        model_path=None,
        gguf_path=None,
        performance_model_path=None,
        cpu_infer_threads="auto",
        gpu_expert_slots="auto",
    )

    applied = apply_device_profile(
        args,
        profile,
        argv=["--cpu_infer_threads", "12"],
    )

    assert args.cpu_infer_threads == "auto"
    assert args.gpu_expert_slots == 128
    assert args.model_path == str((tmp_path / "model").resolve())
    assert args.performance_model_path == str(performance_path.resolve())
    assert "cpu_infer_threads" not in applied


def test_hardware_fingerprint_reports_material_mismatches():
    mismatches = compare_hardware_fingerprints(
        {
            "cpu_model": "CPU-A",
            "cpu_physical_core_count": 20,
            "gpu": {
                "name": "GPU-A",
                "total_memory_bytes": 24 * 1024**3,
                "compute_capability": [8, 6],
            },
        },
        {
            "cpu_model": "CPU-B",
            "cpu_physical_core_count": 16,
            "gpu": {
                "name": "GPU-B",
                "total_memory_bytes": 16 * 1024**3,
                "compute_capability": [8, 9],
            },
        },
    )

    assert any("gpu.name" in item for item in mismatches)
    assert any("cpu_model" in item for item in mismatches)


def test_safe_gpu_slots_supports_partial_layer_edge_vram():
    mib = 1024**2
    effective, report = resolve_safe_gpu_slots(
        free_bytes=900 * mib,
        total_bytes=8192 * mib,
        slot_bytes=50 * mib,
        requested_slots=64,
        minimum_slots=32,
        reserve_bytes=400 * mib,
        reserve_ratio=0.0,
        memory_ratio=1.0,
        allow_partial_layers=True,
    )

    assert effective == 10
    assert report["partial_layer_residency"] is True

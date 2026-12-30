import csv
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tandem_calibrate import (
    gpu_slot_candidates,
    resolve_model_metadata,
    select_contiguous_static_threshold,
    validate_benchmark_cases,
)


def test_gpu_slot_candidates_never_drop_below_one_slot_per_layer():
    assert gpu_slot_candidates(34, 32) == [34, 32]


def test_static_threshold_requires_a_contiguous_winning_prefix():
    records = [
        {"tokens": 32, "static_tps": 20.0, "dynamic_tps": 19.0},
        {"tokens": 128, "static_tps": 18.0, "dynamic_tps": 19.0},
        {"tokens": 512, "static_tps": 21.0, "dynamic_tps": 20.0},
    ]

    assert select_contiguous_static_threshold(records) == 32


def test_benchmark_validation_rejects_partial_success(tmp_path):
    raw_path = tmp_path / "benchmark_compare.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "mode",
                "max_new_tokens",
                "repeat",
                "returncode",
                "decode_eval_rate_tps",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "mode": "baseline",
                "max_new_tokens": 32,
                "repeat": 1,
                "returncode": 0,
                "decode_eval_rate_tps": 12.0,
            }
        )

    try:
        validate_benchmark_cases(
            tmp_path,
            modes=["baseline", "tandem_auto"],
            tokens=[32],
            repeats=1,
        )
    except RuntimeError as exc:
        assert "tandem_auto/tokens=32/repeat=1" in str(exc)
    else:
        raise AssertionError("partial benchmark unexpectedly passed")


def test_model_metadata_falls_back_to_huggingface_config(tmp_path):
    model_path = tmp_path / "model"
    packed_store = tmp_path / "packed"
    model_path.mkdir()
    packed_store.mkdir()
    (model_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MixtralForCausalLM"],
                "num_hidden_layers": 32,
                "num_local_experts": 8,
            }
        ),
        encoding="utf-8",
    )
    (packed_store / "manifest.json").write_text(
        json.dumps({"format": "test", "model": {}, "experts": {}}),
        encoding="utf-8",
    )

    metadata = resolve_model_metadata(
        {"resolved_total_slots": 128},
        packed_store=packed_store,
        model_path=model_path,
    )

    assert metadata == {
        "architecture": "MixtralForCausalLM",
        "num_layers": 32,
        "num_experts_per_layer": 8,
        "total_experts": 256,
    }

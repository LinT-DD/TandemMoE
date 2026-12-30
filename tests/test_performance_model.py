import json
from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ktransformers.operators.performance_model import ExpertPerformanceModel


def test_runtime_measurements_use_actual_samples_and_fill_unseen_experts(tmp_path):
    model = ExpertPerformanceModel(
        num_layers=2,
        num_experts_per_layer=2,
        hidden_size=4,
        intermediate_size=8,
        dtype=torch.float16,
    )
    model.record_runtime_cpu(0, {0: 1}, 8.0)
    model.record_runtime_cpu(0, {0: 1}, 10.0)
    model.record_runtime_gpu(0, {0: 1, 1: 1}, 2.0)
    output = tmp_path / "runtime.json"

    model.save_runtime_measurements(str(output))

    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["0"]["cpu_exec"] == 9.0
    assert data["0"]["gpu_exec"] == 1.0
    assert data["3"]["cpu_exec"] == 9.0
    assert data["3"]["gpu_exec"] == 1.0

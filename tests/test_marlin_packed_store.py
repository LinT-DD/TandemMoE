from pathlib import Path
import sys
import tempfile

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ktransformers.operators.marlin_packed_store import MarlinPackedExpertStore


def _projection_state(offset):
    return {
        "qweight": torch.arange(8, dtype=torch.int32).reshape(2, 4) + offset,
        "scales": torch.arange(4, dtype=torch.float32).reshape(2, 2) + offset,
        "g_idx": torch.arange(2, dtype=torch.int32),
        "sort_indices": torch.arange(2, dtype=torch.int32),
        "metadata": {
            "num_bits": 4,
            "group_size": 64,
            "act_order": False,
            "is_k_full": True,
            "padding": False,
            "in_features": 4,
            "out_features": 4,
            "original_in_features": 4,
            "original_out_features": 4,
            "has_bias": False,
        },
    }


def test_packed_store_round_trip_and_lazy_shape_lookup():
    model_metadata = {
        "architecture": "TestMoE",
        "num_layers": 2,
        "num_experts_per_layer": 4,
        "hidden_size": 4,
        "intermediate_size": 4,
    }
    with tempfile.TemporaryDirectory() as temporary_dir:
        writer = MarlinPackedExpertStore(
            temporary_dir,
            model_metadata,
            writable=True,
        )
        writer.save_expert(
            1,
            2,
            {
                "gate": _projection_state(0),
                "up": _projection_state(10),
                "down": _projection_state(20),
            },
        )

        reader = MarlinPackedExpertStore(
            temporary_dir,
            model_metadata,
            writable=False,
        )
        assert reader.has_expert(1, 2)
        assert reader.first_expert() == (1, 2)
        assert reader.get_tensor_shape(1, 2, "up.qweight") == torch.Size([2, 4])

        loaded = reader.load_expert(1, 2)
        assert torch.equal(
            loaded["down"]["qweight"],
            _projection_state(20)["qweight"],
        )
        assert loaded["gate"]["metadata"]["group_size"] == 64

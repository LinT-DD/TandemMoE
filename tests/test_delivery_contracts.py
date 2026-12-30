import ast
from pathlib import Path
import os
import subprocess
import sys

from run_tandem import _export_decode_heat


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _function_call_lines(path: Path, function_name: str, attribute: str) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    )
    return [
        node.lineno
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attribute
    ]


def test_dynamic_prefetch_reserves_staging_before_victim_eviction():
    path = PROJECT_ROOT / "ktransformers" / "operators" / "experts.py"
    reserve_lines = _function_call_lines(
        path,
        "prefetch_tandem_experts",
        "_reserve_pinned_staging_slot",
    )
    unload_lines = _function_call_lines(
        path,
        "prefetch_tandem_experts",
        "unload_expert_weights",
    )

    assert reserve_lines
    assert unload_lines
    # A candidate that is already resident needs no H2D staging, so the
    # function also has an earlier cleanup-only unload branch. The actual
    # transfer/replacement branch must reserve staging before its eviction.
    assert min(reserve_lines) < max(unload_lines)

    load_reserve_lines = _function_call_lines(
        path,
        "load_expert_weights",
        "_reserve_pinned_staging_slot",
    )
    pop_lines = _function_call_lines(path, "load_expert_weights", "pop")
    assert load_reserve_lines
    assert pop_lines
    assert min(load_reserve_lines) < min(pop_lines)


def test_dynamic_expert_compute_starts_at_each_projection_boundary():
    path = PROJECT_ROOT / "ktransformers" / "operators" / "experts.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_forward_gpu_expert_pipelined"
    )
    source = ast.get_source_segment(path.read_text(encoding="utf-8"), function)

    ordered_operations = (
        "loading_lock[0].wait()",
        "gate_run(current_state, gate_weight)",
        "loading_lock[1].wait()",
        "up_run(current_state, up_weight)",
        "loading_lock[2].wait()",
        "down_run(hidden_state, down_weight)",
    )
    positions = [source.index(operation) for operation in ordered_operations]
    assert positions == sorted(positions)


def test_setup_pins_cmake_to_the_active_python_environment():
    source = (PROJECT_ROOT / "setup.py").read_text(encoding="utf-8")

    assert '"-DPYTHON_EXECUTABLE=' in source
    assert '"-DPython_EXECUTABLE=' in source
    assert '"-DPython_ROOT_DIR=' in source


def test_run_tandem_help_does_not_require_a_visible_gpu():
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "run_tandem.py", "--help"],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "--gpu_expert_slots" in result.stdout
    assert "--tandem_mode" in result.stdout


def test_tandem_calibrate_help_does_not_require_a_visible_gpu():
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "tandem_calibrate.py", "--help"],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "--packed_store" in result.stdout
    assert "--autotune" in result.stdout


def test_decode_heat_export_prefers_complete_gpu_route_data():
    calls = []

    class Cache:
        marlin_route_hits = {0: 2}

        @staticmethod
        def export_marlin_route_heat(path):
            calls.append(("gpu", path))

    class CPUExperts:
        @staticmethod
        def export_route_heat(path):
            calls.append(("cpu", path))

    _export_decode_heat("decode_heat.json", Cache(), CPUExperts)

    assert calls == [("gpu", "decode_heat.json")]


def test_decode_heat_export_falls_back_to_cpu_route_data():
    calls = []

    class Cache:
        marlin_route_hits = {}

        @staticmethod
        def export_marlin_route_heat(path):
            calls.append(("gpu", path))

    class CPUExperts:
        @staticmethod
        def export_route_heat(path):
            calls.append(("cpu", path))

    _export_decode_heat("decode_heat.json", Cache(), CPUExperts)

    assert calls == [("cpu", "decode_heat.json")]


def test_run_tandem_preserves_ktransformers_import_order():
    tree = ast.parse((PROJECT_ROOT / "run_tandem.py").read_text(encoding="utf-8"))
    imports = {
        node.module: node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module
        in {
            "ktransformers.operators.experts",
            "ktransformers.models.modeling_deepseek",
        }
    }

    assert imports["ktransformers.operators.experts"] < imports[
        "ktransformers.models.modeling_deepseek"
    ]


def test_elastic_gpu_residents_bind_and_invalidate_fused_runner():
    path = PROJECT_ROOT / "ktransformers" / "operators" / "experts.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    refresh_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_refresh_static_runner"
    )
    refresh_src = ast.get_source_segment(source, refresh_fn)
    assert "protected_gpu_experts" not in refresh_src
    assert "pending_expert_locks" in refresh_src

    unload_calls = _function_call_lines(
        path,
        "unload_expert_weights",
        "_invalidate_static_runner",
    )
    assert unload_calls


def test_prefill_heat_materialization_supports_hybrid_dense_moe_models():
    path = PROJECT_ROOT / "ktransformers" / "operators" / "experts.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    mat_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "materialize_prefill_heat_allocations"
    )
    mat_src = ast.get_source_segment(source, mat_fn)
    assert "len(self.load_size)" not in mat_src
    assert "self.tandem_prefill_materialized = True" in mat_src


def test_repository_contains_no_legacy_scheduler_naming():
    forbidden = ("BalanceScheduler", "balance_scheduler", "--balance_", "moe-balance", "moebalance")
    for p in PROJECT_ROOT.rglob("*"):
        if ".git" in p.parts or "third_party" in p.parts or "build" in p.parts:
            continue
        if not p.is_file() or p.suffix in (".so", ".o", ".pyc", ".a"):
            continue
        if p.resolve() == Path(__file__).resolve():
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        low = txt.lower()
        for token in forbidden:
            assert token.lower() not in low, f"Legacy token {token!r} found in {p.relative_to(PROJECT_ROOT)}"

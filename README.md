# TandemMoE

**TandemMoE** is a CPU–GPU cooperative inference framework for sparse Mixture-of-Experts (MoE) large language models on memory-constrained devices. It preserves exact top-$k$ expert routing without expert dropping while hiding host-to-device (H2D) transfer latency through measurement-calibrated scheduling and uncertainty- and deadline-aware chunked prefetching.

## Key Features

- **Hardware-Calibrated Performance Modeling (`PerfTable`)**: Offline device profiling captures CPU expert execution latency, GPU Marlin INT4 expert execution latency, and chunked PCIe H2D transfer costs for the active CPU/GPU platform.
- **Execution-Time Equalization CPU–GPU Scheduling**: Partitions GPU expert slots across stable offline hot experts and elastic dynamic slots, balancing concurrent CPU and GPU expert execution times within each MoE layer while keeping host-side DRAM bandwidth contention low.
- **Uncertainty- and Deadline-Aware Chunked Transfer**:
  - **Confidence-Gated Filtering**: Evaluates cross-layer routing confidence and suppresses low-probability speculative transfers that pollute PCIe bandwidth and evict warm GPU residents.
  - **Queue-Aware Full & First-Chunk Deadlines**: Tracks pending H2D transfer queues and checks whether either the full expert or its first projection chunk can arrive before the target layer's execution deadline.
  - **Chunked Projection-Boundary Overlap**: Splits expert projections (`gate`, `up`, `down`) into fine-grained chunks and overlaps H2D DMA transfers with GPU and CPU compute at each projection boundary.

---

## Requirements

- **OS**: Linux (x86_64 with AVX2 / AVX-512 recommended for CPU expert execution)
- **Python**: 3.10 – 3.12 (Python 3.11 recommended)
- **GPU & Toolkit**: NVIDIA GPU with CUDA 12.1 or newer
- **Build Tools**: `gcc`/`g++` (C++17), `cmake`, `ninja`

---

## Installation

### 1. Create the `tandemmoe` Conda Environment

```bash
conda create -n tandemmoe python=3.11 -y
conda activate tandemmoe

# Install PyTorch matching your local CUDA toolkit (example: CUDA 12.8; use cu121/cu124 if needed)
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# Install Python dependencies
pip install \
  transformers==4.43.2 \
  accelerate>=0.31.0 \
  datasets \
  sentencepiece>=0.1.97 \
  protobuf \
  pyyaml \
  ninja \
  packaging \
  cpufeature \
  safetensors \
  setuptools \
  wheel \
  build
```

### 2. Clone TandemMoE with Submodules

```bash
git clone --recursive https://github.com/LinT-DD/TandemMoE.git
cd TandemMoE
```

If you already cloned the repository without `--recursive`, initialize the submodules before building:

```bash
git submodule update --init --recursive
```

### 3. Build Native CPU & CUDA Extensions

```bash
export CUDA_PATH=/usr/local/cuda
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:$LD_LIBRARY_PATH"
export TORCH_CUDA_ARCH_LIST="$(
  python -c 'import torch; m, n = torch.cuda.get_device_capability(); print(f"{m}.{n}")'
)"

python setup.py build_ext --inplace
```

> **Note**: Re-run `python setup.py build_ext --inplace` if you migrate the workspace to a GPU with a different CUDA compute capability.

---

## Supported Models & Edge / Memory-Constrained Generality

TandemMoE is designed to adapt automatically across memory-constrained consumer, workstation, and edge CPU–GPU devices without model- or hardware-specific manual tuning:
- **Multi-Architecture MoE Support**: Supports both coarse- and fine-grained MoE architectures (`Mixtral-8x7B` / `8x22B`, `DeepSeek-V2-Lite` / `DeepSeek-V2` / `DeepSeek-V3`, `Qwen2-MoE`, and custom GGUF MoE models with arbitrary expert counts $N$ and top-$k$ widths). The confidence threshold ($c \ge 1/k$) adapts automatically to each model's active top-$k$.
- **Adaptive VRAM Budgeting (Including Sub-Layer Edge Budgets)**: `gpu_expert_slots=auto` queries live free CUDA memory after dense/attention weights and reserves safety headroom. Even on tight 6–12 GB edge/laptop GPUs where free VRAM holds fewer than one expert slot per layer ($0 \le G_{\max} < L$), TandemMoE automatically assigns available GPU slots to the highest-heat layers (or falls back to cooperative `cpu` expert execution when $G_{\max}=0$) instead of failing with OOM.
- **Portable CPU Topology, Container Quota & Architecture Support**: Automatically detects physical cores vs. SMT hyperthreads across multi-socket NUMA servers, single-socket consumer/edge platforms (Intel Core, AMD Ryzen, WSL2, or ARM64/UMA SoCs), and Docker/Kubernetes/Slurm containers with cgroup v1/v2 CPU quotas (`cpu.max` / `cpu.cfs_quota_us`). Pre-Ampere GPUs (`SM < 8.0`) automatically fall back to cooperative `cpu` MoE execution without crashing.
- **Zero-Calibration Plug-and-Play & Offline Calibration**: Runs out-of-the-box without prior offline calibration via fast (`<0.2 s`) startup micro-calibration of CPU/GPU/PCIe costs and prompt-prefill-seeded GPU residency, while also supporting `tandem_calibrate.py` for full offline `PerfTable` and packed-store profiling.

TandemMoE takes two inputs for each MoE model:
1. A **Hugging Face model directory** (`config.json`, tokenizer files, and architecture metadata).
2. **Quantized GGUF weights** (e.g., `Q4_K_M`) used for memory-efficient host storage and offline Marlin GPU expert packing.

Model weights and generated calibration files are excluded from this repository. Example environment setup for **Mixtral-8x7B-Instruct-v0.1** and **DeepSeek-V2-Lite-Chat**:

```bash
# Example A: Mixtral-8x7B-Instruct-v0.1
export MODEL_PATH=/path/to/Mixtral-8x7B-Instruct-v0.1
export GGUF_PATH=/path/to/Mixtral-8x7B-Instruct-v0.1-GGUF/mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf
export PACKED_STORE=/path/to/packed_store/mixtral_marlin

# Example B: DeepSeek-V2-Lite-Chat
# export MODEL_PATH=/path/to/DeepSeek-V2-Lite-Chat
# export GGUF_PATH=/path/to/DeepSeek-V2-Lite-Chat-GGUF/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf
# export PACKED_STORE=/path/to/packed_store/deepseek_v2_lite_marlin
```

---

## Hardware Calibration

Run `tandem_calibrate.py` once per `(CPU, GPU, Model)` configuration. It probes free GPU memory capacity, builds the offline Marlin-packed expert store, benchmarks CPU/GPU expert execution and H2D transfer latencies (`PerfTable`), collects decode routing heat, and emits a reusable `tandem_device_profile.json`:

```bash
CUDA_VISIBLE_DEVICES=0 python tandem_calibrate.py \
  --model_path "$MODEL_PATH" \
  --gguf_path "$GGUF_PATH" \
  --packed_store "$PACKED_STORE" \
  --output_dir "./calibration/$(hostname)"
```

- If the official MTBench `question.jsonl` is not cached locally, pass `--mtbench_path /path/to/question.jsonl` or `--allow_dataset_network`.
- Coordinate autotuning over GPU slot budgets and lookahead parameters is enabled by default; pass `--no-autotune` for a fast single-pass hardware calibration.

---

## Running Inference

### Zero-Calibration Plug-and-Play Quick Start (Any Machine)

You can run inference immediately on any supported CPU–GPU machine without running `tandem_calibrate.py` first—TandemMoE automatically probes free VRAM (`G_max`), micro-calibrates `PerfTable` defaults at startup (`<0.2 s`), and seeds initial GPU expert placement from prompt prefill routing heat:

```bash
CUDA_VISIBLE_DEVICES=0 python run_tandem.py \
  --model_path "$MODEL_PATH" \
  --gguf_path "$GGUF_PATH" \
  --tandem_mode auto \
  --prompt "Explain how CPU-GPU cooperative scheduling hides PCIe latency." \
  --max_new_tokens 128 \
  --greedy_decode
```

### Calibrated Custom-Prompt Inference

```bash
CUDA_VISIBLE_DEVICES=0 python run_tandem.py \
  --device_profile "./calibration/$(hostname)/tandem_device_profile.json" \
  --tandem_mode auto \
  --prompt "Explain how CPU-GPU cooperative scheduling hides PCIe latency." \
  --max_new_tokens 128 \
  --greedy_decode
```

### Recommended Automatic Policy (`--tandem_mode auto`)

```bash
CUDA_VISIBLE_DEVICES=0 python run_tandem.py \
  --device_profile "./calibration/$(hostname)/tandem_device_profile.json" \
  --tandem_mode auto \
  --max_new_tokens 128 \
  --num_samples 4 \
  --greedy_decode \
  --ignore_eos \
  --decode_loop_fastpath
```

### Explicit Runtime Modes & Scheduling Controls

You can also invoke `run_tandem.py` with explicit runtime policies or custom scheduling parameters for controlled experiments and ablation studies:

```bash
CUDA_VISIBLE_DEVICES=0 python run_tandem.py \
  --model_path "$MODEL_PATH" \
  --gguf_path "$GGUF_PATH" \
  --performance_model_path "./calibration/$(hostname)/expert_performance.json" \
  --decode_heat_path "./calibration/$(hostname)/decode_heat.json" \
  --marlin_packed_store "$PACKED_STORE" \
  --tandem_mode dynamic \
  --tandem_prediction_policy deadline \
  --tandem_lookahead_layers 3 \
  --transfer_chunks 3 \
  --cpu_infer_threads auto \
  --decode_main_cpu auto \
  --max_new_tokens 256 \
  --num_samples 4 \
  --greedy_decode \
  --ignore_eos \
  --decode_loop_fastpath
```

Key CLI options:
- `--tandem_mode {auto,dynamic,static,cpu}`:
  - `auto`: Selects the optimal runtime mode using the calibrated device profile and request budget.
  - `dynamic`: Enables hybrid CPU–GPU execution with uncertainty- and deadline-aware cross-layer prefetching and elastic slot replacement.
  - `static`: Pins offline hot experts in GPU memory without runtime replacement or speculative H2D transfers.
  - `cpu`: Executes routed experts on NUMA-local physical CPU cores while keeping attention and dense projections on the GPU.
- `--gpu_expert_slots`: Total GPU expert slot budget $G_{\max}$ (`auto` probes available CUDA memory).
- `--cpu_infer_threads`: Worker threads for CPU expert execution (`auto` binds to physical cores on a single socket, avoiding SMT hyperthread contention).
- `--transfer_chunks`: Number of chunks per expert projection transfer for fine-grained H2D–compute overlap.
- `--tandem_lookahead_layers`: Cross-layer routing lookahead distance.
- `--tandem_prefetch_confidence_threshold`: Minimum predicted routing confidence required to admit a speculative prefetch candidate.

---

## Benchmarking

Use `benchmark_compare.py` to run matched comparisons across generation lengths with identical prompts, thread affinity, and decoding settings:

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark_compare.py \
  --model_path "$MODEL_PATH" \
  --gguf_path "$GGUF_PATH" \
  --device_profile "./calibration/$(hostname)/tandem_device_profile.json" \
  --modes baseline,tandem_auto \
  --tokens 32,64,128,256,512 \
  --num_samples 4 \
  --repeats 3 \
  --greedy_decode \
  --ignore_eos \
  --no-stream_output \
  --decode_loop_fastpath \
  --out_dir "./benchmark_results"
```

Outputs written to `--out_dir`:
- `benchmark_compare.csv`: Per-run prompt prefill rate, decode throughput (tokens/s), wall-clock latency, and selected runtime policy.
- `benchmark_summary.csv`: Mean/stdev decode throughput and paired speedup per output token length.
- `benchmark_overall.csv`: Arithmetic and geometric mean speedups across all evaluated lengths.

---

## Regression Tests

TandemMoE includes a unit and contract test suite covering the performance model, deadline-aware TandemMoE scheduler, packed Marlin expert store, thread affinity, device calibration, and CLI contracts (runnable even on hosts without a visible GPU):

```bash
python tests/run_regressions.py
```

---

## Repository Structure

```text
TandemMoE/
├── run_tandem.py                 # Main TandemMoE inference entry point
├── tandem_calibrate.py           # Offline hardware profiler & device profile generator
├── tandem_policy.py              # Auto-mode policy selection & capacity resolution
├── tandem_device_profile.py      # Hardware fingerprinting & profile loader
├── tandem_affinity.py            # NUMA/socket-aware physical core & thread affinity
├── profile_packed_transfer.py    # Chunked H2D transfer & Marlin store micro-profiler
├── benchmark_compare.py          # Multi-length reproducible benchmark driver
├── ktransformers/
│   ├── operators/
│   │   ├── tandem_scheduler.py  # Execution-time equalization & deadline-aware prefetch planner
│   │   ├── performance_model.py  # PerfTable latency lookup & transfer cost estimator
│   │   ├── marlin_packed_store.py# Offline INT4 Marlin expert store & chunked H2D loader
│   │   └── experts.py            # Hybrid CPUInfer + GPU Marlin pipelined expert execution
│   ├── ktransformers_ext/        # Native C++/CUDA extensions (CPUInfer & GPTQ-Marlin kernels)
│   ├── models/                   # MoE model definitions (Mixtral, DeepSeek-V2/V3, Qwen2-MoE)
│   └── optimize/                 # YAML operator placement & optimization rules
├── tests/                        # Unit and delivery-contract regression suite
└── third_party/                  # Git submodules (llama.cpp, pybind11) and llamafile kernels
```

---

## Acknowledgements

TandemMoE's low-level GGUF loader, CPU SIMD operator runtime, and Marlin INT4 CUDA kernels build upon [KTransformers](https://github.com/kvcache-ai/ktransformers), [llama.cpp](https://github.com/ggml-org/llama.cpp), and [llamafile](https://github.com/Mozilla-Ocho/llamafile). We thank the open-source community for these foundational components.

## License

This project is released under the Apache License 2.0. See [LICENSE](LICENSE) for details.

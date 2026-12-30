#!/usr/bin/env python3
"""Calibrate staged expert H2D time from a packed Marlin expert store."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from safetensors import safe_open


def parse_args():
    parser = argparse.ArgumentParser(
        description="Update an expert performance profile with pinned staged H2D time"
    )
    parser.add_argument("--packed_store", required=True)
    parser.add_argument("--input_profile", required=True)
    parser.add_argument("--output_profile", required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def select_manifest_items(manifest, count):
    items = sorted(
        manifest["experts"].items(),
        key=lambda item: tuple(int(value) for value in item[0].split(":")),
    )
    count = min(len(items), max(1, int(count)))
    if count == len(items):
        return items
    indices = {
        round(index * (len(items) - 1) / max(1, count - 1))
        for index in range(count)
    }
    return [items[index] for index in sorted(indices)]


def load_qweights(path):
    with safe_open(path, framework="pt", device="cpu") as handle:
        return [
            handle.get_tensor(f"{projection}.qweight").contiguous()
            for projection in ("gate", "up", "down")
        ]


def measure_staged_transfer(tensors, device, warmup, repeats):
    pinned = [
        torch.empty_like(tensor, device="cpu", pin_memory=True)
        for tensor in tensors
    ]
    targets = [
        torch.empty_like(tensor, device=device)
        for tensor in tensors
    ]
    stream = torch.cuda.Stream(device=device)

    def run_once():
        for target, source in zip(pinned, tensors):
            target.copy_(source)
        with torch.cuda.stream(stream):
            for target, source in zip(targets, pinned):
                target.copy_(source, non_blocking=True)
        stream.synchronize()

    for _ in range(max(0, int(warmup))):
        run_once()

    values = []
    for _ in range(max(1, int(repeats))):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        run_once()
        values.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(values), values


def main():
    args = parse_args()
    packed_root = Path(args.packed_store).resolve()
    with (packed_root / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(args.input_profile, encoding="utf-8") as handle:
        profile = json.load(handle)

    measurements = []
    sampled = []
    for expert_key, item in select_manifest_items(manifest, args.samples):
        path = packed_root / item["file"]
        tensors = load_qweights(path)
        median_ms, values = measure_staged_transfer(
            tensors,
            args.device,
            args.warmup,
            args.repeats,
        )
        measurements.append(median_ms)
        sampled.append(
            {
                "expert": expert_key,
                "bytes": sum(tensor.nbytes for tensor in tensors),
                "median_ms": median_ms,
                "samples_ms": values,
            }
        )
        print(f"expert={expert_key} staged_transfer_ms={median_ms:.3f}")

    calibrated_ms = statistics.median(measurements)
    updated_rows = 0
    for value in profile.values():
        if not isinstance(value, dict):
            continue
        if not all(key in value for key in ("cpu_exec", "gpu_exec", "cpu_to_gpu")):
            continue
        value["cpu_to_gpu"] = calibrated_ms
        updated_rows += 1

    output_path = Path(args.output_profile).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(profile, handle, indent=2, sort_keys=True)
    os.replace(temporary_path, output_path)

    metadata_path = output_path.with_suffix(".meta.json")
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "method": "pinned_staging_cpu_copy_plus_h2d",
                "device": args.device,
                "calibrated_transfer_ms": calibrated_ms,
                "profile_rows_updated": updated_rows,
                "sampled_experts": sampled,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
    print(
        f"calibrated_transfer_ms={calibrated_ms:.3f} "
        f"rows={updated_rows} output={output_path}"
    )


if __name__ == "__main__":
    main()

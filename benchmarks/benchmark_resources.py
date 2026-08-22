#!/usr/bin/env python3
"""Benchmark a Wyoming endpoint while sampling its container resources.

The script samples Docker's CPU and memory statistics and, when requested,
NVIDIA GPU utilization and VRAM usage. Samples include the warm-up and measured
requests so the reported resource figures describe sustained warmed operation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmark_wyoming import benchmark

_MEMORY_UNITS = {
    "B": 1,
    "kB": 1_000,
    "KB": 1_000,
    "KiB": 1_024,
    "MB": 1_000**2,
    "MiB": 1_024**2,
    "GB": 1_000**3,
    "GiB": 1_024**3,
}


async def command_output(*command: str) -> str:
    """Run one telemetry command and return stdout or raise a useful error."""

    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    if process.returncode:
        detail = stderr.decode().strip() or stdout.decode().strip()
        raise RuntimeError(f"{' '.join(command[:2])} failed: {detail}")
    return stdout.decode().strip()


def memory_to_mib(value: str) -> float:
    """Convert Docker's human-readable memory value to MiB."""

    match = re.fullmatch(r"([0-9.]+)([A-Za-z]+)", value)
    if match is None or match.group(2) not in _MEMORY_UNITS:
        raise ValueError(f"Unrecognized Docker memory value: {value!r}")
    return float(match.group(1)) * _MEMORY_UNITS[match.group(2)] / 1_024**2


async def docker_sample(container: str) -> dict[str, float]:
    """Collect one CPU and RAM usage sample from Docker."""

    output = await command_output(
        "docker",
        "stats",
        "--no-stream",
        "--format",
        "{{.CPUPerc}}\t{{.MemUsage}}",
        container,
    )
    cpu_percent, memory_usage = output.split("\t", maxsplit=1)
    memory_value = memory_usage.split("/", maxsplit=1)[0].strip()
    return {
        "container_cpu_percent": float(cpu_percent.removesuffix("%")),
        "container_ram_mib": memory_to_mib(memory_value),
    }


async def container_host_pid(container: str) -> int:
    """Return the host PID of a running Docker container's main process."""

    output = await command_output(
        "docker", "inspect", "--format", "{{.State.Pid}}", container
    )
    pid = int(output)
    if pid < 1:
        raise RuntimeError(f"Container {container!r} is not running")
    return pid


async def gpu_sample(host_pid: int) -> dict[str, float]:
    """Collect whole-GPU utilization and the container process's VRAM usage."""

    output = await command_output(
        "nvidia-smi",
        "--query-gpu=utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    process_output = await command_output(
        "nvidia-smi",
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    )
    vram_by_pid: dict[int, float] = {}
    for line in process_output.splitlines():
        pid, memory_used = line.split(",", maxsplit=1)
        vram_by_pid[int(pid.strip())] = float(memory_used.strip())
    if host_pid not in vram_by_pid:
        raise RuntimeError(
            f"GPU container PID {host_pid} was not listed by nvidia-smi"
        )
    return {
        "system_gpu_utilization_percent": float(output.splitlines()[0].strip()),
        "container_vram_mib": vram_by_pid[host_pid],
    }


async def collect_samples(
    container: str,
    interval_seconds: float,
    include_gpu: bool,
    gpu_host_pid: int | None,
    stop: asyncio.Event,
    samples: list[tuple[float, dict[str, float]]],
) -> None:
    """Collect resource samples until the benchmark signals completion."""

    while not stop.is_set():
        sample = await docker_sample(container)
        if include_gpu:
            assert gpu_host_pid is not None
            sample.update(await gpu_sample(gpu_host_pid))
        samples.append((time.perf_counter(), sample))
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
        except TimeoutError:
            pass


def summarize(
    samples: list[tuple[float, dict[str, float]]],
) -> dict[str, dict[str, float | int]]:
    """Summarize each sampled metric as minimum, mean, and maximum."""

    if not samples:
        raise RuntimeError("No resource samples were collected")

    return {
        metric: {
            "samples": len(values),
            "min": round(min(values), 3),
            "mean": round(statistics.fmean(values), 3),
            "max": round(max(values), 3),
        }
        for metric in samples[0][1]
        if (values := [sample[metric] for _, sample in samples])
    }


def sampling_details(
    samples: list[tuple[float, dict[str, float]]], requested_interval: float
) -> dict[str, float | int]:
    """Report the observed timing of resource samples."""

    timestamps = [timestamp for timestamp, _ in samples]
    intervals = [right - left for left, right in zip(timestamps, timestamps[1:])]
    return {
        "samples": len(samples),
        "requested_interval_seconds": requested_interval,
        "observed_duration_seconds": round(timestamps[-1] - timestamps[0], 3),
        "observed_mean_interval_seconds": round(statistics.fmean(intervals), 3)
        if intervals
        else 0.0,
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the transcription benchmark and monitor it concurrently."""

    stop = asyncio.Event()
    samples: list[tuple[float, dict[str, float]]] = []
    gpu_host_pid = await container_host_pid(args.container) if args.gpu else None
    monitor = asyncio.create_task(
        collect_samples(
            args.container,
            args.sample_interval,
            args.gpu,
            gpu_host_pid,
            stop,
            samples,
        )
    )
    try:
        performance = await benchmark(args)
    finally:
        stop.set()
        await monitor

    return {
        "performance": performance,
        "resource_samples": summarize(samples),
        "sampling": sampling_details(samples, args.sample_interval),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--container", required=True)
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--runs", default=100, type=int)
    parser.add_argument("--warmup", default=5, type=int)
    parser.add_argument("--timeout", default=300.0, type=float)
    parser.add_argument("--expect", help="Fail unless every transcript matches.")
    parser.add_argument("--gpu", action="store_true", help="Sample NVIDIA metrics.")
    parser.add_argument("--sample-interval", default=0.25, type=float)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.sample_interval <= 0:
        parser.error("--sample-interval must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    print(json.dumps(asyncio.run(run(parse_args(argv))), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

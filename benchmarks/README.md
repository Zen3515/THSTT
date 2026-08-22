# Wyoming benchmark

`benchmark_wyoming.py` measures warmed, sequential client-to-transcript latency
over the Wyoming TCP protocol. It uploads a complete WAV immediately, so the
result represents batch-style ASR throughput rather than real-time microphone
streaming.

For each run it records end-to-end latency. Its throughput metrics are:

- `requests_per_second`: completed utterances per elapsed second.
- `audio_seconds_per_second`: input audio duration divided by mean latency.
- `real_time_factor`: mean latency divided by input audio duration; lower is
  better, and values under `1.0` are faster than real time.

Example after starting the CPU and GPU services:

```bash
uv run python benchmarks/benchmark_wyoming.py \
  --port 10300 \
  --wav /path/to/audio.wav \
  --expect 'expected Thai transcript'

uv run python benchmarks/benchmark_wyoming.py \
  --port 10301 \
  --wav /path/to/audio.wav \
  --expect 'expected Thai transcript'
```

Committed results belong in `benchmarks/results/` and should state the image,
hardware, input duration, warm-up count, and run count.

## Resource-aware run

`benchmark_resources.py` additionally samples one container's CPU percentage
and RAM use. Pass `--gpu` for NVIDIA metrics: it records whole-GPU utilization
and only the selected container process's VRAM, excluding desktop and other
GPU clients. It emits min/mean/max measurements together with the latency
result and reports the actual sampling cadence; Docker can impose a slower
cadence than the requested 250 ms interval.

```bash
uv run python benchmarks/benchmark_resources.py \
  --port 10301 \
  --container thstt-gpu-e2e \
  --gpu \
  --wav /path/to/audio.wav \
  --runs 500 \
  --warmup 5
```

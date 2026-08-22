# Wyoming benchmark results
This is the canonical benchmark record. Add future runs as dated sections in
this file and add their headline values to the central table below.

## Benchmark summary

| Benchmark | CPU mean / p95 / RAM mean | GPU mean / p95 / RAM mean / VRAM mean |
| --- | --- | --- |
| 2026-08-21 — first-release baseline | 94.312 ms / 102.652 ms / 1386.16 MiB | 24.801 ms / 27.002 ms / 1418.08 MiB / 910 MiB |

## 2026-08-21 — first-release baseline

### Method

- Service images: `thstt:cpu` and `thstt:cu128`.
- CPU service: `--device cpu`, port `10302`.
- GPU service: `--device cuda --gpus all`, port `10300`.
- Client: `benchmarks/benchmark_resources.py` over loopback TCP using the
  Wyoming protocol. It also queried Docker container statistics and NVIDIA
  telemetry throughout each sustained workload.
- Input: `typhoon-asr/examples/cv_test.wav`, 16 kHz mono PCM WAV, 6.912 s.
- Each service received 5 unmeasured warm-up requests. CPU then received 300
  sequential measured requests, and GPU received 1,000. The client uploads
  each complete clip as quickly as possible, so these are batch
  client-to-transcript metrics, not paced microphone-streaming metrics.
- Every request was required to return the expected Thai transcript.

Hardware: AMD Ryzen 9 9955HX (32 logical CPUs); NVIDIA GeForce RTX 3090
(24,576 MiB, driver 595.84).

### Results

| Device | Runs | Mean latency | p50 | p95 | Throughput | Audio speed | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 300 | 94.312 ms | 94.102 ms | 102.652 ms | 10.603 req/s | 73.288 audio s/s | 0.013645 |
| RTX 3090 | 1,000 | 24.801 ms | 24.516 ms | 27.002 ms | 40.321 req/s | 278.697 audio s/s | 0.003588 |

The GPU reduced mean end-to-end latency by about **3.8×** and increased
sequential audio throughput by the same factor. Both paths produced:

```text
และหลังจากนั้นเป็นเวลานานเธอจึงสั่งซื้อผลิตภัณฑ์อีกอัน
```

### CPU, RAM, and VRAM

Docker samples container CPU percentage and memory use. CPU percentages are
relative to a single logical CPU; equivalent logical CPUs are included for
clarity. NVIDIA's per-process memory list was matched against the GPU
container's host PID, so THSTT's VRAM is not conflated with the desktop,
browser, editor, or other local GPU clients. Values are **min / mean / max**.

| Resource | CPU container | GPU container |
| --- | ---: | ---: |
| Container CPU | 1049.29% / 1467.29% / 1533.28% | 359.64% / 395.37% / 409.35% |
| Equivalent logical CPUs | 10.49 / 14.67 / 15.33 | 3.60 / 3.95 / 4.09 |
| Container RAM | 1385.47 / 1386.16 / 1387.52 MiB | 1417.22 / 1418.08 / 1419.26 MiB |
| THSTT process VRAM | n/a | 910 / 910 / 910 MiB |
| Whole-3090 utilization | n/a | 43.00% / 48.77% / 52.00% |

The whole-3090 utilization includes unrelated desktop clients and is supplied
only as context; the CPU/RAM/VRAM rows are scoped to the THSTT containers.

Resource monitoring collected 15 CPU samples over 28.066 s and 13 GPU samples
over 24.039 s. Both observed an approximately 2.003–2.005 s cadence, despite
a requested 250 ms interval, because Docker's one-shot stats command is slower
than that target.

### Model disk size versus runtime VRAM

The cached Typhoon artifact is 462,469,120 bytes (441 MiB); the complete
mounted Hugging Face cache occupies 442 MB. The Typhoon GPU container used 910
MiB throughout the sustained test. The model archive's on-disk size therefore
does not equal its runtime footprint, but it is much closer to the model's
sub-1-GB claim than whole-GPU readings on this shared workstation.

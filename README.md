# THSTT (Thai Speech to Text)

`thstt` is a production-oriented [Wyoming](https://github.com/rhasspy/wyoming)
speech-to-text server for Thai. It makes Typhoon ASR available to Home Assistant
Assist and any other standard Wyoming client without a THSTT-specific client
integration.

## What this service provides

The server accepts standard Wyoming ASR events, normalizes incoming PCM audio
to 16 kHz/16-bit/mono, transcribes one utterance, and returns one final
`transcript` event. It is intended to be a local network component of a Home
Assistant voice pipeline: the microphone/satellite sends audio, THSTT performs
speech-to-text, and Home Assistant handles conversation and optional TTS.

The official [Home Assistant Wyoming integration](https://www.home-assistant.io/integrations/wyoming/)
connects external local voice services to Assist. It can discover a reachable
service or be configured manually with the server host and port.

## Current STT engine: Typhoon ASR

The only shipped mode is `--backend typhoon`, using
[Typhoon ASR Real-Time](https://github.com/scb-10x/typhoon-asr) with
`scb10x/typhoon-asr-realtime`. It supports Thai (`th` and `th-TH`) and final
transcripts only. Typhoon's supported Python API is batch inference, so THSTT
does not claim partial/incremental transcript support.

The backend interface is intentionally extensible, but **Whisper is not an
available THSTT backend today**. For multilingual recognition, Whisper models,
or a different accuracy/latency trade-off, run a separate Wyoming STT server:

- [OpenAI Whisper](https://github.com/openai/whisper) is the reference Whisper
  implementation.
- [wyoming-faster-whisper](https://github.com/rhasspy/wyoming-faster-whisper)
  exposes CTranslate2/Faster-Whisper through the same Wyoming integration.

Home Assistant can use either service as the STT choice in a voice pipeline;
choose one based on language coverage and operational requirements. Do not set
`THSTT_BACKEND=whisper`: only `typhoon` is registered in this release.

## Requirements

* Linux or macOS, Python 3.10–3.12, and [uv](https://docs.astral.sh/uv/)
* Sufficient RAM for the selected backend; CUDA is optional for Typhoon
* Internet access only for the first model download (unless it is already in
  the configured cache directory)

## Install with uv

```sh
uv sync
```

For Home Assistant mDNS discovery, also install the optional extra:

```sh
uv sync --extra zeroconf
```

The committed `uv.lock` intentionally selects the CPU-only Torch wheel from
PyTorch’s CPU index. The container build also has a separately committed,
reviewable CUDA 12.8 dependency definition (`pyproject.cuda.toml` and
`uv.cuda.lock`). Do not install a CUDA deployment from the CPU lockfile.

## Run

Start the default Typhoon backend on the conventional Wyoming port:

```sh
uv run thstt \
  --uri tcp://0.0.0.0:10300 \
  --model-cache-dir ./data
```

The first start downloads and loads `scb10x/typhoon-asr-realtime`; subsequent
starts reuse the cache. With the default model on CUDA, THSTT also runs a
one-second silent sample before opening its listener. This moves the initial
decoder setup into startup so the first voice command can use a warm model.

With the default model and one active transcription, THSTT passes each
complete PCM utterance directly to the NeMo encoder and RNNT decoder. This
avoids creating a data loader for every command. Custom models, file input
and configurations with multiple active transcriptions use NeMo's standard
`transcribe()` path. Both paths wait for `audio-stop`.

## Server configuration: CLI, environment, and defaults

Every server setting is resolved in this order: **CLI argument → environment
variable → built-in default**. Empty environment variables behave as unset.
Boolean environment values accept `true`/`false`, `yes`/`no`, `on`/`off`, and
`1`/`0`. The explicit negative CLI flags override a truthy environment value.
The Docker image sets container-appropriate defaults for its URI and cache
directory (`tcp://0.0.0.0:10300` and `/data`); the table shows application
defaults when the server is started outside the image.

| CLI argument | Environment variable | Built-in default | Purpose |
| --- | --- | --- | --- |
| `--uri URI` | `THSTT_URI` | `tcp://0.0.0.0:10300` | Wyoming `tcp://`, `unix://`, or `stdio://` endpoint |
| `--backend NAME` | `THSTT_BACKEND` | `typhoon` | ASR engine; this release only registers `typhoon` |
| `--model ID` | `THSTT_MODEL` | `scb10x/typhoon-asr-realtime` | Backend model identifier |
| `--device {auto,cpu,cuda}` | `THSTT_DEVICE` | `auto` | Inference device selection |
| `--model-cache-dir PATH` | `THSTT_MODEL_CACHE_DIR` | `data` | Persistent model/cache directory |
| `--max-concurrent-transcriptions N` | `THSTT_MAX_CONCURRENT_TRANSCRIPTIONS` | `1` | Simultaneous inference limit |
| `--max-queued-transcriptions N` | `THSTT_MAX_QUEUED_TRANSCRIPTIONS` | `0` | Waiting inference limit; `0` fails fast when busy |
| `--max-queue-seconds SECONDS` | `THSTT_MAX_QUEUE_SECONDS` | `30` | Maximum inference queue wait |
| `--max-connections N` | `THSTT_MAX_CONNECTIONS` | `32` | Simultaneous Wyoming connection limit |
| `--max-audio-seconds SECONDS` | `THSTT_MAX_AUDIO_SECONDS` | `60` | Maximum normalized utterance duration |
| `--max-audio-bytes BYTES` | `THSTT_MAX_AUDIO_BYTES` | `16777216` | Maximum input PCM bytes per request |
| `--max-event-bytes BYTES` | `THSTT_MAX_EVENT_BYTES` | `1048576` | Maximum Wyoming event/frame section size |
| `--connection-idle-seconds SECONDS` | `THSTT_CONNECTION_IDLE_SECONDS` | `30` | Timeout for receiving an event or sending a response |
| `--shutdown-grace-seconds SECONDS` | `THSTT_SHUTDOWN_GRACE_SECONDS` | `30` | Active-work drain period after SIGTERM |
| `--zeroconf [NAME]` | `THSTT_ZEROCONF` | disabled | Advertise through Home Assistant mDNS; `true` uses `thstt-asr`, or set a name |
| `--no-zeroconf` | `THSTT_ZEROCONF` | n/a | Explicitly disable mDNS, even when the environment enables it |
| `--metrics-uri tcp://HOST:PORT` | `THSTT_METRICS_URI` | disabled | Prometheus listener; bind it to localhost or a protected network |
| `--no-metrics` | `THSTT_METRICS_URI` | n/a | Explicitly disable metrics, even when the environment enables it |
| `--debug` / `--no-debug` | `THSTT_DEBUG` | `false` | Enable or explicitly disable diagnostic logging |
| `--log-json` / `--no-log-json` | `THSTT_LOG_JSON` | `false` | Enable or explicitly disable structured JSON logs |
| `--log-format FORMAT` | `THSTT_LOG_FORMAT` | `%(levelname)s:%(name)s:%(message)s` | Text-log format when JSON logging is off |
| `--version` | — | — | Print the package version and exit |

`--help` is supplied by `argparse` and prints this CLI reference; it has no
environment equivalent.

The image health probe has its own, similarly resolved options:

| Health-check CLI | Environment variable | Default |
| --- | --- | --- |
| `python -m thstt.healthcheck --host HOST` | `THSTT_HEALTHCHECK_HOST` | `127.0.0.1` |
| `--port PORT` | `THSTT_HEALTHCHECK_PORT` | `10300` |
| `--timeout SECONDS` | `THSTT_HEALTHCHECK_TIMEOUT` | `5` |

For example, this local source run uses environment configuration only:

```sh
THSTT_DEVICE=cpu THSTT_MODEL_CACHE_DIR=./data uv run thstt
```

## Backend architecture

`--backend typhoon` is the current default and exposes its Thai model and
capabilities through standard Wyoming discovery. The server itself is not
coupled to Typhoon: the handler, discovery response, metrics, and lifecycle
depend on the `AsrBackend` contract in
[`src/thstt/backends/base.py`](src/thstt/backends/base.py).

To add a model later, implement that contract in a new backend module and add
one `BackendRegistration` in
[`src/thstt/backends/registry.py`](src/thstt/backends/registry.py).
The new backend then becomes selectable with `--backend`; it supplies its own
default model, language normalization, metadata, loading, transcription, and
metrics snapshot without adding Typhoon-specific branches to the server.
Backends may also implement `PcmBackend.transcribe_pcm_timed` to accept
normalized audio directly. Typhoon uses this path. File-based backends
receive a WAV when the utterance ends.

The conservative default permits one inference and **no waiting queue**. A
second request reaching inference receives a standard Wyoming `error` with
code `stt-busy`, rather than accumulating unbounded latency or memory use.
The service accepts `describe`, `transcribe`, `audio-start`, `audio-chunk`,
and `audio-stop`, and returns a standard final `transcript` or terminal
`error`. Discovery advertises only the capability supplied by the selected
backend; Typhoon advertises Thai final-transcript ASR.

A Unix socket is also supported:

```sh
uv run thstt --uri unix:///run/thstt.sock
```

`stdio://` is useful for Wyoming command adapters:

```sh
uv run thstt --uri stdio://
```

## Home Assistant

For a Thai voice assistant, add THSTT on port `10300` and THTTS on port
`10200` as separate Wyoming services. In **Settings → Voice assistants**,
select Thai, THSTT for speech recognition, your conversation agent, and a
Thai THTTS voice for speech output.

Assist decides when you finish speaking and sends `audio-stop`. THSTT
returns one final transcript to the conversation agent. The agent's reply
can stream to THTTS while more text is being generated. No direct connection
between the two services is required during normal use.

### Test both services together

With both servers running locally, run this from the THSTT checkout.

```sh
uv run python scripts/wyoming_smoke.py --tts-text "สวัสดีครับ" --expect "สวัสดีครับ"
```

This check feeds THTTS audio directly to THSTT over Wyoming. It bypasses
Home Assistant, so no device command is executed. Use `--host` and `--port`
for THSTT and `--tts-host` and `--tts-port` for THTTS. Omit `--expect` to
print the recognized words and require a nonempty result. Try `--wav` with
a microphone recording instead of `--tts-text` to check recognition separately.
Synthesized speech can sound different from a person's voice, and the
transcript can contain spoken numbers rather than written digits.

THSTT buffers normalized PCM in memory until `audio-stop` (about 1.92 MB
for 60 seconds). It averages stereo channels and joins samples split across
packets. A format change or a truncated final sample returns
`stt-invalid-audio`. Empty input and digital silence produce an empty
transcript without running the model. The default Typhoon model also returns
an empty result if the entire recording is 16 ms or shorter, below its minimum
input size. THSTT preserves quiet speech and pauses within longer recordings.

### Automatic discovery with Docker Compose

The standard Compose deployment enables `THSTT_ZEROCONF=true` and uses host
networking, so Home Assistant can discover THSTT immediately on the LAN:

```sh
docker compose up -d
```

The image includes the Zeroconf dependency. In Home Assistant, THSTT appears
under discovered **Wyoming Protocol** integrations; select **Configure**, then
choose the discovered THSTT service in **Settings → Voice assistants**.
The standard Compose deployment is for Linux Docker hosts: it has no Docker
port mappings because THSTT binds directly to host TCP port `10300`, while
metrics remain local to the host at `127.0.0.1:9108`.

### Manual integration

Use manual setup when Home Assistant is on a different network, multicast is
blocked, or you do not use the discovery overlay:

1. Start THSTT and ensure the Home Assistant host can reach TCP port `10300`.
2. In Home Assistant, open **Settings → Devices & services → Add integration**
   and select **Wyoming Protocol**.
3. Enter the THSTT host/IP address and port `10300`, then finish setup.
4. In **Settings → Voice assistants**, create or edit an assistant and select
   the discovered THSTT service for speech-to-text.

THSTT advertises one installed Thai model for both `th` and `th-TH`.
The canonical transcript language is `th`. Requests for an
unsupported language or model receive a standard Wyoming error rather than a
silent fallback. Zeroconf remains disabled for source and custom deployments
unless explicitly enabled; the standard Compose deployment enables it.

See Home Assistant's [Wyoming integration guide](https://www.home-assistant.io/integrations/wyoming/)
and [local voice assistant guide](https://www.home-assistant.io/voice_control/voice_remote_local_assistant/)
for pipeline-level setup.

## Installation and production deployment

THSTT is a raw Wyoming TCP service: it does not provide HTTP, TLS, or
authentication. Publish port `10300` only to a trusted LAN/VPN, or put an
appropriate authenticated and encrypted network boundary in front of it. Keep
the Prometheus listener private; the supplied Compose file binds it to
localhost only.

### Release images

Release images are published to `ghcr.io/zen3515/thstt`. The unqualified tags
are CPU by design:

| Host | Image tag to use |
| --- | --- |
| CPU-only | `ghcr.io/zen3515/thstt:latest` or `:v2026.8.1` |
| NVIDIA GPU | `ghcr.io/zen3515/thstt:latest-gpu` or `:v2026.8.1-gpu` |

### Docker Compose

[`compose.yaml`](compose.yaml) is the hardened, Home Assistant-discoverable CPU
deployment for Linux Docker hosts, and [`compose.gpu.yaml`](compose.gpu.yaml)
is the NVIDIA override. They provide a non-root image, read-only root
filesystem, persistent `/data`, no Linux capabilities, `no-new-privileges`, a
bounded `/tmp`, a 45-second stop period, and a local-only metrics port. The
Docker image health check does not pass until the model has loaded and a
Wyoming `describe` request succeeds.

CPU deployment:

```sh
docker compose up -d
docker compose ps
docker compose logs --follow thstt
```

NVIDIA deployment (requires the NVIDIA Container Toolkit and a compatible
driver):

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up -d
docker compose -f compose.yaml -f compose.gpu.yaml ps
```

The GPU override uses Docker Compose's `gpus: all` support. To select a
specific release rather than `latest`, set the image variable for the command:

```sh
THSTT_GPU_IMAGE=ghcr.io/zen3515/thstt:v2026.8.1-gpu \
  docker compose -f compose.yaml -f compose.gpu.yaml up -d
```

The first start downloads the model into the named `thstt-data` volume. Retain
that volume across upgrades and rollbacks. The model load needs up to 1 GiB of
temporary space while unpacking. The tested image sizes are 2.63 GiB (CPU) and
8.60 GiB (CUDA); the CUDA image includes PyTorch CUDA runtime libraries, while
the persisted Typhoon model cache is about 442 MB.

### Build from source

Use the included Compose files with locally built images when developing or in
an air-gapped environment:

```sh
docker build --build-arg TORCH_VARIANT=cpu -t thstt:cpu .
THSTT_CPU_IMAGE=thstt:cpu docker compose up -d

docker build --build-arg TORCH_VARIANT=cu128 -t thstt:cu128 .
THSTT_GPU_IMAGE=thstt:cu128 \
  docker compose -f compose.yaml -f compose.gpu.yaml up -d
```

The health check follows a TCP listener configured through `THSTT_URI`.
Wildcard binds use the corresponding IPv4 or IPv6 loopback address.
The health-check environment variables override that target, and explicit
probe flags take precedence. If you set a custom listener with the server's
`--uri` flag alone, set the matching health-check variables as well.

### GitHub Packages and releases

Pushing a calendar-version tag such as `v2026.8.1` triggers the release
workflow. It publishes the image to the GitHub Container Registry path derived
from the repository (`ghcr.io/<owner>/<repository>`, lower-cased), builds CPU
and GPU variants concurrently, and creates a GitHub Release with generated
notes.

| Image tag | Variant | Platforms |
| --- | --- | --- |
| `v2026.8.1`, `latest` | CPU (default) | `linux/amd64`, `linux/arm64` |
| `v2026.8.1-cpu`, `latest-cpu` | CPU (explicit) | `linux/amd64`, `linux/arm64` |
| `v2026.8.1-gpu`, `latest-gpu` | CUDA 12.8 | `linux/amd64` |

An unqualified version or `latest` selects the CPU image. Use the explicit
`-gpu` tag on an NVIDIA host. After tag validation and the Python checks,
each native runner uploads its checked image by digest. The workflow assigns
the six tags only after all three builds pass, then creates the GitHub Release.

### Operations and metrics

`--log-json`/`THSTT_LOG_JSON=true` writes one JSON object per log entry. Completion records contain
a request ID, device, normalized audio duration, queue/inference/total time,
and transcript character count. `stop_to_transcript_seconds` measures the
interval from receiving `audio-stop` to sending the result, excluding the
time spent speaking. Failure records contain the Wyoming error code.
THSTT request logs omit PCM and transcript text, including in debug mode.

`--metrics-uri`/`THSTT_METRICS_URI` serves Prometheus text at `/metrics`; bind it to localhost or
another protected network. It contains connection/request counters, failure
codes, audio seconds, request/queue/inference histograms, model load duration,
inference queue state, Linux RSS, and PyTorch CUDA allocated memory when
applicable. It does not contain speech data.

Suggested initial alerts: a non-healthy container, any sustained
`stt-busy`/`stt-timeout` errors, queue saturation, a p95 regression relative to
the benchmark below, or unexpectedly rising RSS/VRAM. Restarting downloads
neither the model nor package dependencies when the `/data` volume is retained.

## Benchmark results

Benchmarked on 2026-08-21 with `scb10x/typhoon-asr-realtime` and the 6.912 s
16 kHz mono Thai fixture from Typhoon ASR. The client sent complete WAVs as
quickly as possible over local Wyoming TCP, so this measures warmed batch
client-to-transcript performance, not paced microphone-streaming latency.
Every request returned the expected transcript.

Hardware: AMD Ryzen 9 9955HX (32 logical CPUs) and NVIDIA GeForce RTX 3090
(24 GiB, driver 595.84). CPU used `thstt:cpu`; GPU used
`thstt:cu128` with `--gpus all` and `--device cuda`.

| Device | Measured runs | Mean latency | p95 latency | Audio throughput | RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 300 | 94.312 ms | 102.652 ms | 73.288 audio s/s | 0.013645 |
| RTX 3090 | 1,000 | 24.801 ms | 27.002 ms | 278.697 audio s/s | 0.003588 |

The GPU was about **3.8× faster** on this warmed sequential workload.

Container resources were sampled during those same sustained workloads. Docker
CPU percentages are relative to one logical CPU (for example, 1,500% means
about 15 logical CPUs). RAM is the container's Docker-accounted memory. Values
are **min / average / peak**:

| Metric | CPU container | GPU container |
| --- | ---: | ---: |
| CPU use | 1049.29% / 1467.29% / 1533.28% | 359.64% / 395.37% / 409.35% |
| Equivalent logical CPUs | 10.49 / 14.67 / 15.33 | 3.60 / 3.95 / 4.09 |
| RAM | 1385.47 / 1386.16 / 1387.52 MiB | 1417.22 / 1418.08 / 1419.26 MiB |
| THSTT process VRAM | n/a | 910 / 910 / 910 MiB |

The model artifact itself is 441 MiB on disk (442 MB including its cache). Do
not use whole-GPU `nvidia-smi` memory as THSTT's VRAM figure on a shared desktop:
other apps are using the 3090. The VRAM row above is measured by matching the
GPU container's host PID in `nvidia-smi`. Resource sampling obtained 15 CPU and
13 GPU samples respectively, with an observed ~2.0 s cadence because Docker's
stats API is slower than the requested 250 ms interval. See
[`benchmarks/results/2026-08-21_cpu_gpu_wyoming.md`](benchmarks/results/2026-08-21_cpu_gpu_wyoming.md)
for the complete method and caveats.

## Development

```sh
uv lock --check
uv run ruff check .
uv run pytest
uv build
```

Branch pushes, pull requests and manual **Actions → CI → Run workflow**
runs check the locked Python package, then build CPU images for AMD64
and ARM64 and the CUDA 12.8 image for AMD64. These checks do not push images.
Each build runs `thstt --version`, imports NeMo and Zeroconf, and verifies the
PyTorch variant and Wyoming ASR metadata as the service user with networking
disabled. The CUDA check verifies the compiled runtime without a GPU.

CI does not download the model or exercise NVIDIA drivers. Before deployment,
run `scripts/wyoming_smoke.py` against the service on the target hardware.

## Limitations

* Thai recognition only (`th` and `th-TH` are accepted).
* Final transcripts only; no incremental NeMo decoder is exposed by Typhoon’s
  current public API.
* No speech synthesis, wake word, translation, VAD, word timestamps, or
  Home Assistant name-biasing features.

# voicevox-go

Lightweight Go (CGO) VOICEVOX inference server built directly on `liry24/voicevox_core` `v0.17.1-liry.7` (C ABI `0.17.1` compatible, `linux/amd64` `x86-64-v3` AVX2/FMA) with zero-RAM startup catalog scanning, elastic VVM slot pooling (`1 -> 2`), lazy Open JTalk purge, immediate `jemalloc` RSS reclamation, official compatible endpoints, and a 1-roundtrip 24 kHz Opus / WAV API.

## Quick Start (Docker / GHCR)

```bash
docker run -d --name voicevox-go -p 50021:50021 ghcr.io/liry24/voicevox-go:minimal
```

Image variants published to GHCR:

| Tag | Included `.vvm` files | Notes |
| :--- | :--- | :--- |
| `:minimal`, `:latest` | `0.vvm` | 四国めたん, ずんだもん, 春日部つむぎ, 雨晴はう |
| `:commercial` | Talk VVMs excluding restricted characters | Excludes `6 7 15 16 17 18 20` (corporate/commercial restriction chars) |
| `:full` | `0.vvm` – `25.vvm` | All talk VVMs (`0.17.1`) |

Custom build with `VVM_FILES`:

```bash
docker build --build-arg VVM_FILES="0.vvm 1.vvm 3.vvm" -t voicevox-go:custom .
```

## HTTP API

| Endpoint | Description |
| :--- | :--- |
| `GET /health`, `GET /version`, `GET /core_versions`, `GET /engine_manifest` | Health probe and engine metadata (`/health` and `/version` bypass `VV_API_KEY`) |
| `GET /speakers`, `GET /v1/speakers`, `GET /speaker_info` | Static speaker catalog (works with 0 models loaded) |
| `POST /audio_query`, `POST /synthesis` | Official compatible 2-step synthesis (24 kHz mono WAV) |
| `POST /initialize_speaker`, `GET /is_initialized_speaker` | Explicit speaker load / state check |
| `POST /v1/tts` | 1-roundtrip chunked synthesis (`length_prefixed_opus` or `wav`) |
| `POST /v1/prewarm` | Proactive model load (`unclaimed: true \| false`) |
| `POST /v1/unload` | Immediate unload + `jemalloc` `arena.4096.purge` |
| `GET /v1/status` | Loaded VVM slots, remaining TTLs, concurrency caps & active `in_flight`, active `allocator` (`jemalloc` / `glibc` / `go`), RSS (MB), hit/reload counters |

## CLI Flags

- `--dump-speakers`: Prints `/speakers`-compatible JSON built from `VV_MODELS_DIR` and `VV_LAZY_VVM_TIER` to `stdout` without initializing ONNX Runtime or starting the HTTP server, then exits `0`.

## Environment Variables

- `VV_HOST` (default `""`), `VV_PORT` (falls back to `PORT`, default `50021`), `VV_API_KEY` (optional Bearer token)
- `VV_UNIX_SOCKET` (default `""`, absolute path `<= 100` bytes; enables `flock`-guarded UNIX domain socket listener instead of TCP)
- `VV_UNIX_SOCKET_MODE` (octal default `"0600"`, range `0001`–`0777`)
- `VV_WATCH_STDIN` (default `false`; gracefully drains on `stdin` EOF)
- `VV_IDLE_EXIT_TTL` (default `0`; gracefully drains when HTTP requests, loaded VVMs, and loads/waiters stay at `0` for this duration)
- `VV_ALLOW_EXIT_ON_UNLOAD` (defaults to `true` when `VV_UNIX_SOCKET` or `VV_IDLE_EXIT_TTL` is enabled, else `false`; enables `POST /v1/unload` `{"all":true,"exit_when_idle":true}`)
- `VV_LAZY_VVM_TIER` (default `""`; `"commercial"` for the 19 commercial-allowed VVMs or `"full"` for `0.vvm`–`25.vvm`)
- `VV_LAZY_CACHE_DIR` (default `"/var/cache/voicevox/models"`), `VV_LAZY_CACHE_MAX_MB` (default `512`, `>= 64`), `VV_VVM_BASE_URL` (default `https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.1`)
- `VV_ACQUIRE_WAIT_TIMEOUT` (default `"2s"`, `"0"` disables waiting before returning `429 pool_exhausted`)
- `VV_CPU_NUM_THREADS` (default `2`), `VV_MAX_CHUNK_RUNES` (default `95`), `VV_MAX_TEXT_RUNES` (default `1000`), `VV_MAX_AUDIO_QUERY_RUNES` (defaults to `VV_MAX_CHUNK_RUNES`)
- `VV_STREAM_SLICE_FRAMES` (default `"45,78,150,195"`), `VV_STREAM_TAIL_ABSORB` (default `28`), `VV_STREAM_MIN_CHUNK_RUNES` (default `40`), `VV_STREAM_MAX_MERGED_RUNES` (default `68`)
- `VV_BASE_SLOTS` (`1`), `VV_MAX_SLOTS` (`2`), `VV_MAX_RSS_MB` (`2400`)
- `VV_MAX_CONCURRENT_SYNTH` (default `4`, process-wide synthesis cap acquired ahead of VVM slot acquisition), `VV_SYNTH_CONCURRENCY_PER_VVM` (default `1`, or `min(VV_MAX_CONCURRENT_SYNTH, 4)` when `VV_CORE_CONCURRENT_SESSIONS=true`)
- `VV_BASE_IDLE_TTL` (`90s`), `VV_BURST_IDLE_TTL` (`45s`), `VV_MIN_DWELL_TTL` (`30s`), `VV_UNCLAIMED_PREWARM_TTL` (`30s`)
- `VV_CORE_ORT_ARENA` (image default `"shared"`), `VV_CORE_ARENA_SHRINK` (`"true"`), `VV_CORE_ORT_OPT_LEVEL` (core default `"2"`, `"3"` enables extended/layout ORT optimizations), `VV_CORE_GLOBAL_THREADS` (`"2"`), `VV_CORE_CONCURRENT_SESSIONS` (default `"false"`), `VV_CORE_TALK_ONLY` (`"true"`), `VV_CORE_LAZY_JTALK` (`"true"`), `VV_CORE_PURGE_JTALK_ON_EMPTY` (`"true"`), `VV_CORE_JTALK_MADV_RANDOM` (`"true"`), `VV_CORE_DECODE_CHUNK_FRAMES` (`"250"`), `VV_CORE_PURGE_ALLOCATOR` (`"false"`, allocator purging is owned by `Pool`'s `VV_PURGE_ON_EVICT`), `VV_CORE_MMAP_VVM` (`"true"`), `VV_CORE_ORT_MEM_PATTERN` (`"true"`), `VV_CORE_ORT_FLUSH_TO_ZERO` (`"true"`)

## License & Attribution

- Go source code in this repository is licensed under the [MIT License](./LICENSE).
- Container images (`ghcr.io/liry24/voicevox-go`, `LicenseRef-VOICEVOX-Composite`) include `voicevox_core` (MIT), `voicevox_onnxruntime`, `voicevox_vvm`, and Open JTalk dictionary (Modified BSD); see [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) and `/usr/share/licenses/voicevox-go/TERMS.txt`. When publishing generated audio, include the required VOICEVOX attribution (e.g., `VOICEVOX:ずんだもん`).

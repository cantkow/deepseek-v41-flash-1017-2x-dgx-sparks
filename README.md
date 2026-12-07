# DeepSeek-V4.1-Flash-1017 on two DGX Sparks, native TensorFold

[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT) on the
native TensorFold engine (Zig and CUDA, built from latest TensorFold `main`). It runs at TP=2 on two NVIDIA DGX Sparks
(GB10, 128 GB unified each) over their dual-HCA CX7 RoCE link, with text, thinking, structured output (`libtfgrammar`),
tool calling, **images** (native CUDA vision tower, up to 8 per request), and **video** (sampled frames via `libtfvideo`).
It serves an OpenAI-compatible API with 8 slots and a 1,048,576-token context and KV pool.

## What this is

Upstream TensorFold `main` now includes the native `deepseek_v41` CUDA engine, fp16 router bias and DSpark confidence
head support, GPU grammar masks, native `engram-token-map.bin`, and the native DeepSeek `encoding.py` chat encoder.
This recipe pins `main` and applies four focused patches (`engine/patches/`):

- **The engine** (`engine/engine.sh`) checks out `ashhart/TensorFold` `main` at `e31eeb976` and applies:
  1. `0001`: accept directory paths in `TF_DSV41_BIAS_VL` strict environment validation.
  2. `0002`: port the CUDA vision tower (`vision.cu`, `vision_native.zig`, `vision_open.zig`, `boot_plan.zig`),
     PNG/JPEG/GIF/BMP/WebP decoder hardening, and 8-image native admission from
     [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark).
  3. `0003`: tune `sm_121` EXL3 v3 `x3gm` defaults and skip idle RoCE CQ polling.
  4. `0004`: serve `video_url` as evenly sampled frames through TensorFold's shared `api.VideoOffer` and `libtfvideo`
     (FFmpeg 9.0.2), with optional unwrapped video group markers so DeepSeek's vision spans require no extra delimiter tokens.
- **The 1017 pack** defaults to
  [Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw)
  (EXL3 at 2.9 bpw, ~197 GB, embeds all 43 `gate.bias_vl` tensors directly in `/model`).
  [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw)
  and [jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw)
  also work by overriding `PACK_REPO`.
- **The 1017 Engram tables** are packed from shards 47 and 48 of the 1017 base repo (`scripts/stage.sh engram`). Each
  rank keeps its own ~95 GB half on local NVMe.
- **Native assets** (`scripts/stage.sh assets`): `engram-token-map.bin` (`tf-dsv41-token-map`), `rope.bin` (1,050,624
  rows), `sigs.json`, and 144 `sm_121` AOT Triton cubins (4K + 2K prefill, compiled with `nvcr.io/nvidia/pytorch:26.07-py3`).
- **Docker image** (`docker/Dockerfile`): verified end-to-end with `LIBPROOF PASS`, bundling `tensorfold-dsv41`,
  `tf-dsv41`, `tf-dsv41-token-map`, `tf-dsv41-assets`, `libtfgrammar.so` (xgrammar v0.2.8), `libtfvideo.so`
  (FFmpeg 9.0.2), `libturbojpeg.so.0` (3.1.4.1), `libwebpdecoder.so.3` (1.6.0), and pinned `libcublas-13-3=13.6.0.2-1`.
- **Video.** DeepSeek-V4.1 has no native video encoder. A `video_url` content part is decoded by `libtfvideo` and
  sampled evenly at up to 2 frames/sec, capped by `TF_DSV41_VIDEO_MAX_FRAMES` (default 8, 1-32). Each sampled frame is
  encoded by the CUDA vision tower after a `Frame at X.Y seconds:` label.

## Measured

Measured with [recipe-harness](https://github.com/BobClawblaw/recipe-harness) using target
`harness/dsv41-1017-gb10-native-vision8.toml` on two DGX Sparks (GB10, TP=2 over dual-HCA RoCE, 8 slots, 1,048,576-token
context and split KV pool, 4K prefill active above the 4.0 GiB hard floor, DSpark drafts, native vision + video,
`libtfgrammar`).

### Multi-stream throughput (`harness/dsv41-speed8.toml`)

Steady-state warm run (`20261207-004438-dsv41-speed8`, all 46 row graphs and 8 draft-pass graphs resident, 6.5 GiB
`MemAvailable` idle on both head and worker). Aggregate tok/s across prose / code / structured / list, first-token
latency, and engine round counters from `docker logs`:

| Streams | prose | code | structured | list | First token | Engine rounds |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 48.9 | 73.7 | 62.0 | 59.7 | 0.19-0.31 s | 2.46 tok/round (66% acc, 40.3 ms) |
| 2 | 74.5 | 108.3 | 78.9 | 118.6 | 0.36-0.50 s | 2.67 tok/round (68% acc, 56.1 ms) |
| 4 | 93.1 | 122.4 | 106.2 | 151.4 | 0.65-0.93 s | 2.77 tok/round (70% acc, 94.0 ms) |
| 8 | 117.0 | 143.1 | 128.0 | 153.0 | 1.38-1.84 s | 2.60 tok/round (67% acc, 154.1 ms) |

On the preceding cool-chassis run (`20261207-003805-dsv41-speed8`), peak aggregate throughput reached 55.0 / 81.8 / 62.5 /
67.0 tok/s at 1 stream (37.2 ms/round) and 123.9 / 179.2 / 109.3 / 157.2 tok/s at 8 streams.

### Live verification checks

- Greedy text (thinking off and on): `What is 17 * 23?` -> `391` (0.40 s off, 0.59 s thinking at 65.8 tok/s).
- Native `image_url`: synthetic red circle PNG -> `Red circle` (1.70 s).
- Native `video_url`: 4-second 4-color MP4 (0-1 s red, 1-2 s green, 2-3 s blue, 3-4 s yellow) decoded into 8 frames via
  `libtfvideo` -> identified all four colors in exact chronological order with timestamps in 2.34 s (88.8 tok/s,
  75/91 drafts accepted).

## Quality

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/) | [Run `20261207-003255-logic` Dossier](https://bobclawblaw.github.io/recipe-harness/target/dsv41-1017-gb10-native-vision8/20261207-003255-logic/)

- **Thinking Off** (`max_tokens=4,096`): **10/10 (100.0%)** | **71.2 tok/s** | 5,743 completion tokens | 80.6s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **58.6 tok/s** | 7,031 completion tokens | 21,423 reasoning chars | 120.0s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 59.3 tok/s, 11.89s, 705 tok) | **PASS** (`3`, 60.7 tok/s, 58.28s, 3,540 tok, 12,419c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 69.2 tok/s, 4.93s, 341 tok) | **PASS** (`C`, 62.3 tok/s, 3.92s, 244 tok, 722c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 69.7 tok/s, 11.73s, 817 tok) | **PASS** (`Bob`, 27.5 tok/s, 15.19s, 418 tok, 1,090c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 67.5 tok/s, 5.01s, 338 tok) | **PASS** (`Delta`, 54.4 tok/s, 5.52s, 300 tok, 853c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 77.9 tok/s, 2.41s, 188 tok) | **PASS** (`25`, 70.0 tok/s, 2.33s, 163 tok, 263c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 84.7 tok/s, 5.09s, 431 tok) | **PASS** (`23`, 68.1 tok/s, 4.40s, 300 tok, 905c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 96.7 tok/s, 4.80s, 464 tok) | **PASS** (`68`, 82.2 tok/s, 5.33s, 438 tok, 750c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 65.5 tok/s, 22.30s, 1,460 tok) | **PASS** (`21`, 61.5 tok/s, 14.91s, 917 tok, 2,849c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 84.0 tok/s, 7.84s, 659 tok) | **PASS** (`58`, 74.1 tok/s, 7.04s, 521 tok, 1,007c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 73.5 tok/s, 4.63s, 340 tok) | **PASS** (`100`, 61.7 tok/s, 3.08s, 190 tok, 565c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/dedup-invariant/) |

### Speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **72.3 tok/s** vs Undrafted **39.8 tok/s** (**1.82x** speedup) | Greedy parity **4/4** exact

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 48.6 | 24.8 | **1.96x** | 0.21s | **EXACT** (`f7b06762373c`) |
| `code` | 85.4 | 44.8 | **1.91x** | 0.24s | **EXACT** (`df8499dbd417`) |
| `structured` | 92.5 | 44.9 | **2.06x** | 0.27s | **EXACT** (`fefafac43234`) |
| `list` | 62.8 | 44.5 | **1.41x** | 0.26s | **EXACT** (`1d848ead4ebd`) |

### Built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **35.1 tok/s** | 270 completion tokens | 7.7s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 35.9 tok/s, 0.97s, 35 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 50.9 tok/s, 1.41s, 72 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 14.2 tok/s, 1.13s, 16 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 29.5 tok/s, 1.08s, 32 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 38.1 tok/s, 1.36s, 52 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 36.3 tok/s, 1.74s, 63 tok) |

### Checks

| Check | Result |
|---|---|
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## Requirements

- **Hardware:** two DGX Sparks with their CX7 ports cabled and addressed, Docker with the NVIDIA runtime and RDMA
  devices, and passwordless ssh from the head to the worker over the link.
- **Asset build image:** `nvcr.io/nvidia/pytorch:26.07-py3` (provides Triton 3.7.1 + PyTorch for `scripts/stage.sh assets`;
  override with `TRITON_IMAGE`).
- **Each node's NVMe:**

  | What | Size |
  |---|---|
  | Pack (EAQ v1 2.9 bpw) | ~197 GB |
  | Engram half | ~95 GB |
  | Prepared weights (written on first start) | ~99 GB |
  | Assets (`rope.bin`, `engram-token-map.bin`, 144 AOT cubins) | ~514 MB |
  | Session tier (cap) | 128 GiB |

  The head needs ~190 GB more temporarily while staging Engram halves (`engram-src` can be deleted once `stage.sh engram`
  passes both `--check` verifications and syncs rank 1).
- **Nothing else on the GPUs.**

## Run

```bash
git clone --recurse-submodules https://github.com/BobClawblaw/deepseek-v41-flash-1017-2x-dgx-sparks.git
cd deepseek-v41-flash-1017-2x-dgx-sparks
scripts/stage.sh setup      # writes config/native.env: fill in every <placeholder>
scripts/stage.sh all        # weights, Engram, Docker engine image, assets, cache
scripts/stage.sh start      # generates/syncs shared rank secret, launches rank 1 on worker, rank 0 on head
```

- **Multi-host TP bootstrap key:** latest TensorFold requires a shared `0600` rank key (`TF_RANK_SECRET_FILE`) across
  hosts. `scripts/stage.sh start` creates `$STATE_DIR/rank-secret` automatically on first launch and copies it (`0600`)
  to the worker.
- **When it is ready:** `/health` returns 200 and rank 0's log (`/tmp/dsv41-r0.log`) prints the serving banner. First
  boot writes ~99 GB of prepared weights per node (~8 minutes); subsequent boots load from prepared cache in ~2-5 minutes
  including graph capture and calibration.
- **Stopping:** `scripts/stage.sh stop` lets rank 0 drain cleanly, then stops rank 1.

Then:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "DeepSeek-V4.1-Flash-TF",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}], "temperature": 0, "reasoning_effort": "low"}'
```

Images and video use OpenAI content parts: `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`
and `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`. Thinking is on by default (`high`);
`"chat_template_kwargs": {"enable_thinking": false}` turns it off per request.

## Known issues

- **KV pool sizing and 4K prefill headroom.** With the vision tower loaded, `TF_DSV41_POOL_TOKENS=1048576` (1M tokens,
  1.04 GiB split KV) leaves ~6.5 GiB worst serving `MemAvailable` on rank 0, keeping the 2.37 GiB 4K prefill workspace
  above the 4.0 GiB hard floor. Larger pools (for example 1.5M tokens) still boot cleanly but fall back to 2,048-row
  prefill segments at peak load.
- **Worker driver state after a failed start.** If a start aborts mid-allocation (such as a memory-gate refusal or
  missing kernel variant), the worker's NVIDIA driver can log `NV_ERR_NO_MEMORY` and fail `ibv_reg_mr` on the next
  attempt until the worker is rebooted.
- **Missing kernel variants.** Changing a serving knob can request a Triton variant outside the compiled AOT set
  (`MissingTritonVariant`). Re-running `scripts/stage.sh assets` compiles only the missing variants and syncs to the
  worker.

## License

Apache-2.0 (see LICENSE and NOTICE). The model weights keep their own licenses: MIT for DeepSeek's release, MIT for
the EXL3 packs.

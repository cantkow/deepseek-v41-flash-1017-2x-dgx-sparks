# DeepSeek-V4.1-Flash-1017 on two DGX Sparks, native TensorFold

[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT) on the
native TensorFold engine (Zig and CUDA, built from latest TensorFold `main` + 7 `sm_121` patches). Runs at TP=2 on two
NVIDIA DGX Sparks (GB10, 128 GB unified each) over their dual-rail 200GbE CX7 RoCE link (MTU 9000 / RoCE 4096 B), with
text, thinking, structured output (`libtfgrammar`), tool calling, **images** (native CUDA vision tower, up to 8 per
request), **video** (sampled frames via `libtfvideo`), and built-in opt-in support for the **zero-copy Keys abliterated
`wo_b` EXL3 overlay** (`scripts/stage.sh keys` + `KEYS_OVERLAY=1`, only 651 MiB extra disk/node, stock F16 MTP dtypes
untouched). Serves an OpenAI-compatible API with 8 live slots and a 1,048,576-token context and split KV pool.

## What this is

Upstream TensorFold `main` now includes the native `deepseek_v41` CUDA engine, fp16 router bias and DSpark confidence
head support, GPU grammar masks, native `engram-token-map.bin`, and the native DeepSeek `encoding.py` chat encoder.
This recipe pins `main` and applies seven focused patches (`engine/patches/`):

- **The engine** (`engine/engine.sh`) checks out `ashhart/TensorFold` `main` at `e31eeb976` and applies:
  1. `0001`: accept directory paths in `TF_DSV41_BIAS_VL` strict environment validation.
  2. `0002`: port the CUDA vision tower (`vision.cu`, `vision_native.zig`, `vision_open.zig`, `boot_plan.zig`),
     PNG/JPEG/GIF/BMP/WebP decoder hardening, and 8-image native admission from
     [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark).
  3. `0003`: tune `sm_121` EXL3 v3 `x3gm` defaults and skip idle RoCE CQ polling.
  4. `0004`: serve `video_url` as evenly sampled frames through TensorFold's shared `api.VideoOffer` and `libtfvideo`
     (FFmpeg 9.0.2), with optional unwrapped video group markers so DeepSeek's vision spans require no extra delimiter tokens.
  5. `0005`: add `TF_DSV41_DEPTH_OVERHEAD_MS` draft round overhead pricing and suspect-row calibration retiming so
     first-boot thermal/scheduling spikes cannot poison `calib-zig` verify envelopes.
  6. `0006`: port Bertholomus / jayleaton decode mechanisms: `TF_DSV41_IDX_IOTA=1` (skip index scores when top-k covers
     every visible entry), `TF_DSV41_ROT_FOLD=3` (fold `wo_a` and `wo_b` input rotations into attention merge and `wo_a`
     epilogue, cutting 80 launches/round), and `TF_DSV41_KV_MIRROR=4096` (keep a 47 MiB/rank replicated mirror of each
     slot's first 4,096 positions to bypass split-KV RoCE exchanges on short windows).
  7. `0007`: port Anothers' zero-spill `sm_121` `x3ld` shared-memory funnelshift decode, fused expert `rot_in`, `RT=8`
     router prefetch, `dense3` routing for LM head / prefill `engram.wkv` / `dspark.main_proj`, and fused `r1` DSpark
     passes (non-aliasing mHC boundaries, fused `q_norm`, `qrope=1`, `woFold`, and direct bf16 TP exchanges).
- **The 1017 pack** defaults to
  [Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw)
  (EXL3 at 2.9 bpw, ~197 GB, embeds all 43 `gate.bias_vl` tensors directly in `/model`).
  [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw)
  and [jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw)
  also work by overriding `PACK_REPO`.
- **Zero-copy Keys overlay (`scripts/stage.sh keys`, `KEYS_OVERLAY=1`):** First-class opt-in support for
  [drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)
  (`exl3_wo_b_l10_35_mia29.safetensors`, L10-35 `wo_b` EXL3 `mul1` K=5 sidecar, pinned to revision
  `de412d2249632903dace23399526e40a145aada5` and SHA-256 verified). Because TensorFold's `pack.zig` honors per-tensor
  ownership in `model.safetensors.index.json`, `scripts/stage.sh keys` hardlinks all 39 stock shards untouched (only
  651 MiB extra model disk per node), redirects only the 104 `layers.{10..35}.attn.wo_b.*` tensors to the sidecar, and
  keeps stock F16 MTP dtypes intact (no 200 GB shard duplication, zero drafting collapse). Setting `KEYS_OVERLAY=1`
  switches automatically to `${MODEL_DIR}-keys`, `${PREPARED_DIR}-keys`, and `${STATE_DIR}-keys` so stock and Keys
  caches stay completely separate.
- **The 1017 Engram tables** are packed from shards 47 and 48 of the 1017 base repo (`scripts/stage.sh engram`). Each
  rank keeps its own ~95 GB half on local NVMe.
- **Native assets** (`scripts/stage.sh assets`): `engram-token-map.bin` (`tf-dsv41-token-map`), `rope.bin` (1,050,624
  rows), `sigs.json`, and 143 `sm_121` AOT Triton cubins (4K + 2K prefill, compiled with `nvcr.io/nvidia/pytorch:26.07-py3`).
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

Isolated warm run (`20261207-015516-dsv41-speed8`, loopback-only `HOST=127.0.0.1`, compact head GPU capped at
`nvidia-smi -lgc 300,2350` for 0 us thermal throttling at 61-62 C, clean `calib-zig` 21.2 / 74.7 ms verify and 4.61 ms
DSpark pass, 47 MiB/rank `KV_MIRROR=4096`, 6.5 GiB idle `MemAvailable` on head and 7.0 GiB on worker). Aggregate tok/s
across prose / code / structured / list, first-token latency, and engine round counters from `docker logs`:

| Streams | prose | code | structured | list | First token | Engine rounds |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 58.5 | 89.9 | 66.3 | 71.4 | 0.19-0.26 s | 2.49 tok/round (64% acc, 34.8 ms) |
| 2 | 87.6 | 128.0 | 91.3 | 153.9 | 0.35-0.48 s | 2.72 tok/round (67% acc, 47.2 ms) |
| 4 | 120.3 | 163.2 | 121.1 | 193.7 | 0.68-0.92 s | 2.78 tok/round (67% acc, 75.8 ms) |
| 8 | 149.4 | 208.6 | 146.6 | 206.8 | 1.37-1.86 s | 2.64 tok/round (65% acc, 121.7 ms) |

At a conservative `nvidia-smi -lgc 300,2100` cap (`20261207-014826-dsv41-speed8`, peak 54 C), aggregate throughput still
reached 48.4 / 89.0 / 66.1 / 69.2 tok/s at 1 stream and 146.3 / 208.3 / 138.3 / 206.4 tok/s at 8 streams (121.9 ms/round).

### Keys overlay (`KEYS_OVERLAY=1`) throughput & quality

Verified on the exact same 7-patch engine and dual-rail RoCE setup (`nvidia-smi -lgc 300,2350`, 64 C peak, 0 us thermal
throttling, `calib-zig` 21.2 / 72.1 ms verify and 4.15 ms DSpark pass, 0 suspect rows retimed; identical 103.73 GiB
CUDA memory footprint to stock):

| Streams | prose | code | structured | list | First token | Engine rounds |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 58.1 | 93.1 | 70.4 | 67.1 | 0.19-0.27 s | 2.23 tok/round (60% acc, 30.9 ms) |
| 2 | 83.3 | 127.4 | 98.0 | 148.4 | 0.35-0.48 s | 2.81 tok/round (65% acc, 49.1 ms) |
| 4 | 109.8 | 155.7 | 128.0 | 186.5 | 0.56-0.92 s | 2.79 tok/round (64% acc, 77.7 ms) |
| 8 | 138.4 | 203.1 | 163.2 | 209.5 | 1.30-1.76 s | 2.67 tok/round (63% acc, 122.5 ms) |

| Gate (`KEYS_OVERLAY=1`) | Result |
|---|---|
| Logic gate (thinking off) | **10/10 (100.0%)** at **73.5 tok/s** (0 cut, 0 errors) |
| Logic gate (thinking on) | **10/10 (100.0%)** at **64.8 tok/s** (avg 1,281 reasoning chars, 68.2 s total, 0 leaks) |
| Structured output (`libtfgrammar`) | **18/18 obey**, drafted == plain **12/12**, bad regex -> 400 |
| Tool calling | **5/5** tool cases right (`68.1 tok/s`) |
| Built-in vision check | **6/6 (100.0%)** at **39.5 tok/s** |
| Speculative decoding | Drafted **70.3** vs Plain **46.5 tok/s** (**1.51x**), **4/4** exact greedy parity (distinct SHAs confirming Keys weights active) |

### Live verification checks

- Greedy text (thinking off and on): `What is 17 * 23?` -> `391` (0.25 s off, 0.49 s thinking).
- Native `image_url`: synthetic red circle PNG -> `Red circle` (1.83 s).
- Native `video_url`: 4-second 4-color MP4 (0-1 s red, 1-2 s green, 2-3 s blue, 3-4 s yellow) decoded into 8 frames via
  `libtfvideo` -> `Red, green, blue, yellow` in 1.25 s (1,564 prompt tokens).

## Quality

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/) | [Run `20261207-020034-logic` Dossier](https://bobclawblaw.github.io/recipe-harness/target/dsv41-1017-gb10-native-vision8/20261207-020034-logic/)

- **Thinking Off** (`max_tokens=4,096`): **10/10 (100.0%)** | **73.5 tok/s** | 5,743 completion tokens | 78.1s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **66.2 tok/s** | 7,031 completion tokens | 21,423 reasoning chars | 106.3s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 57.3 tok/s, 12.29s, 705 tok) | **PASS** (`3`, 64.0 tok/s, 55.28s, 3,540 tok, 12,419c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 71.5 tok/s, 4.77s, 341 tok) | **PASS** (`C`, 63.1 tok/s, 3.87s, 244 tok, 722c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 73.7 tok/s, 11.08s, 817 tok) | **PASS** (`Bob`, 59.7 tok/s, 7.00s, 418 tok, 1,090c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 70.0 tok/s, 4.83s, 338 tok) | **PASS** (`Delta`, 68.7 tok/s, 4.37s, 300 tok, 853c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 77.4 tok/s, 2.43s, 188 tok) | **PASS** (`25`, 70.4 tok/s, 2.31s, 163 tok, 263c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 89.7 tok/s, 4.80s, 431 tok) | **PASS** (`23`, 70.7 tok/s, 4.24s, 300 tok, 905c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 100.3 tok/s, 4.63s, 464 tok) | **PASS** (`68`, 88.4 tok/s, 4.96s, 438 tok, 750c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 68.7 tok/s, 21.26s, 1,460 tok) | **PASS** (`21`, 63.9 tok/s, 14.35s, 917 tok, 2,849c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 87.7 tok/s, 7.51s, 659 tok) | **PASS** (`58`, 75.2 tok/s, 6.93s, 521 tok, 1,007c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 75.4 tok/s, 4.51s, 340 tok) | **PASS** (`100`, 64.3 tok/s, 2.96s, 190 tok, 565c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/dsv41-1017-gb10-native-vision8/dedup-invariant/) |

### Speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **74.3 tok/s** vs Undrafted **46.5 tok/s** (**1.60x** speedup) | Greedy parity **4/4** exact | Engine **1.58 tok/round**, 67% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 53.0 | 46.7 | **1.13x** | 0.22s | **EXACT** (`f7b06762373c`) |
| `code` | 86.2 | 46.6 | **1.85x** | 0.24s | **EXACT** (`df8499dbd417`) |
| `structured` | 94.2 | 46.0 | **2.05x** | 0.27s | **EXACT** (`fefafac43234`) |
| `list` | 64.0 | 46.6 | **1.37x** | 0.27s | **EXACT** (`1d848ead4ebd`) |

### Built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **41.5 tok/s** | 270 completion tokens | 6.5s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 38.0 tok/s, 0.92s, 35 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 56.4 tok/s, 1.28s, 72 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 21.0 tok/s, 0.76s, 16 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 38.8 tok/s, 0.82s, 32 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 42.8 tok/s, 1.21s, 52 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 41.6 tok/s, 1.52s, 63 tok) |

### Checks

| Check | Result |
|---|---|
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## Requirements

- **Hardware:** two DGX Sparks with their CX7 ports cabled and addressed, Docker with the NVIDIA runtime and RDMA
  devices, and passwordless ssh from the head to the worker over the link. For full 200 Gbps RoCE bandwidth and lowest
  multi-stream latency, bring up **both** CX7 PCIe rails on the cabled QSFP port (e.g. `enp1s0f0np0` + `enP2p1s0f0np0`,
  or `enp1s0f1np1` + `enP2p1s0f1np1`), set `mtu 9000` on both rails (`ibv_devinfo` should report `active_mtu: 4096 (5)`),
  and pass both HCAs in `NCCL_IB_HCA`.
- **Asset build image:** `nvcr.io/nvidia/pytorch:26.07-py3` (provides Triton 3.7.1 + PyTorch for `scripts/stage.sh assets`;
  override with `TRITON_IMAGE`).
- **Each node's NVMe:**

  | What | Size |
  |---|---|
  | Pack (EAQ v1 2.9 bpw) | ~197 GB |
  | Engram half | ~95 GB |
  | Prepared weights (written on first start) | ~99 GB |
  | Assets (`rope.bin`, `engram-token-map.bin`, 143 AOT cubins) | ~514 MB |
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

# Option A: serve stock 1017 EXL3 pack
scripts/stage.sh start      # generates/syncs shared rank secret, launches rank 1 on worker, rank 0 on head

# Option B: serve zero-copy Keys abliterated L10-35 wo_b EXL3 overlay (gated HF repo; requires 'hf auth login' or HF_TOKEN)
scripts/stage.sh keys                 # downloads & SHA-256 verifies 651 MiB sidecar, builds ${MODEL_DIR}-keys on both nodes
KEYS_OVERLAY=1 scripts/stage.sh start # or set KEYS_OVERLAY=1 in config/native.env
```

- **Multi-host TP bootstrap key:** latest TensorFold requires a shared `0600` rank key (`TF_RANK_SECRET_FILE`) across
  hosts. `scripts/stage.sh start` creates `$STATE_DIR/rank-secret` automatically on first launch and copies it (`0600`)
  to the worker.
- **When it is ready:** `/health` returns 200 and rank 0's log (`/tmp/dsv41-r0.log`) prints the serving banner. First
  boot writes ~99 GB of prepared weights per node (~8 minutes); subsequent boots load from prepared cache in ~2-5 minutes
  including graph capture and calibration.
- **Stopping:** `scripts/stage.sh stop` lets rank 0 drain cleanly, then stops rank 1.
- **Switching between stock and Keys:** `KEYS_OVERLAY=1` uses `${MODEL_DIR}-keys`, `${PREPARED_DIR}-keys`, and
  `${STATE_DIR}-keys`, leaving your stock directories untouched so switching back is just `KEYS_OVERLAY=0 scripts/stage.sh start`.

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

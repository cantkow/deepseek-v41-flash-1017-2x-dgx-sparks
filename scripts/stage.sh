#!/usr/bin/env bash
# Stage and serve DeepSeek-V4.1-Flash-1017 on native TensorFold for two DGX Sparks (TP=2), from the head node.
#
#   scripts/stage.sh setup     init submodule; write config/native.env from config/native.env.example
#   scripts/stage.sh weights   download the 1017 EXL3 2.9 bpw pack (EAQ v1 default) onto both nodes (~197 GB)
#   scripts/stage.sh engram    pack 1017 Engram halves from base shards 47+48 (~190 GB), sync rank 1 to worker
#   scripts/stage.sh engine    build patched TensorFold main tree + Docker image (with grammar, vision, video), load on worker
#   scripts/stage.sh assets    generate engram-token-map.bin, rope.bin, sigs.json, and Triton sm_121 AOT cubins (4K + 2K), sync to worker
#   scripts/stage.sh cache     copy dense-prefill table and create state/prepared/session directories on both nodes
#   scripts/stage.sh all       run every staging step above in order
#   scripts/stage.sh start     launch rank 1 on worker, then rank 0 on head
#   scripts/stage.sh stop      stop rank 0 cleanly, then wait for rank 1
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
recipe=$here/vendor/deepseek-v41-tensorfold-spark
config=${CONFIG:-$here/config/native.env}
log() { printf '[stage] %s\n' "$*"; }

# Default pack: Mia-AiLab EAQ v1 2.9 bpw (lowest measured KL vs unquantized 1017; embeds gate.bias_vl and chat_template.jinja).
# LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw and jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw also work via PACK_REPO.
PACK_REPO=${PACK_REPO:-Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw}
BASE_REPO=${BASE_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1017}
TRITON_IMAGE=${TRITON_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}

env_file() {
    [[ -f $config ]] || { log "no $config: run 'scripts/stage.sh setup' and edit it"; exit 1; }
    grep -qE '^[A-Z_]+=.*<' "$config" && { log "$config still has <placeholders>"; exit 1; }
    set -a; source "$config"; set +a
}
wssh() { ssh -o BatchMode=yes "$WORKER_SSH" "$@"; }

# Collect engine/transport env flags from the sourced config
env_flags() {
    local exclude=${1:-NONE}
    env | grep -E '^(TF_EXPERIMENTAL|TF_DSV41_|TF_TP_|TF_COMM_|TENSORFOLD_|NCCL_)' \
        | grep -vE "^TF_DSV41_(ASSETS|ENGRAM_DIR|PREPARED|SESSION_DISK|THINKING|DEFAULT_EFFORT|${exclude})=" \
        | grep -vE "^TF_TP_(RANK|WORLD|DEVICE)=" \
        | sed 's/^/-e /' | tr '\n' ' '
}

setup() {
    git -C "$here" submodule update --init
    [[ -f $config ]] || { cp "$here/config/native.env.example" "$config"; log "edit $config: every <placeholder>"; }
}

weights() {
    env_file
    mkdir -p "$MODEL_DIR"
    hf download "$PACK_REPO" --local-dir "$MODEL_DIR" --max-workers 8
    python3 - "$MODEL_DIR" <<'PY'
import json, os, sys
d = sys.argv[1]; idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
miss = sorted({f for f in idx["weight_map"].values() if not os.path.exists(os.path.join(d, f))})
sys.exit(f"missing shards: {miss}") if miss else print(f"[stage] {len(set(idx['weight_map'].values()))} shards present")
PY
    wssh "mkdir -p '$MODEL_DIR'"
    rsync -a --info=progress2 --exclude .cache "$MODEL_DIR/" "$WORKER_SSH:$MODEL_DIR/"
}

engram() {
    env_file
    local src=${ENGRAM_SRC:-$(dirname "$ENGRAM_DIR")/engram-src}
    local r1
    r1=$(mktemp -d "$(dirname "$ENGRAM_DIR")/engram-r1.XXXX")
    trap 'rm -rf "$r1"' RETURN
    mkdir -p "$src" "$ENGRAM_DIR"
    if [[ ! -f "$src/model-00047-of-00048.safetensors" || ! -f "$src/model-00048-of-00048.safetensors" ]]; then
        hf download "$BASE_REPO" model.safetensors.index.json config.json --local-dir "$src"
        # shellcheck disable=SC2046
        hf download "$BASE_REPO" $(python3 -I "$recipe/scripts/pack_engram.py" --src "$src" --list) --local-dir "$src" --max-workers 4
    fi
    python3 -I "$recipe/scripts/pack_engram.py" --src "$src" --config "$MODEL_DIR/config.json" --out "$ENGRAM_DIR" --rank 0 &
    python3 -I "$recipe/scripts/pack_engram.py" --src "$src" --config "$MODEL_DIR/config.json" --out "$r1" --rank 1 &
    wait
    python3 -I "$recipe/scripts/pack_engram.py" --src "$src" --config "$MODEL_DIR/config.json" --check "$ENGRAM_DIR" --rank 0
    python3 -I "$recipe/scripts/pack_engram.py" --src "$src" --config "$MODEL_DIR/config.json" --check "$r1" --rank 1
    wssh "mkdir -p '$ENGRAM_DIR'"
    rsync -a --info=progress2 "$r1/" "$WORKER_SSH:$ENGRAM_DIR/"
    log "done; $src (the base shards) can be removed once verified"
}

engine() {
    env_file
    local tree=$here/build/engine
    if [[ ! -d "$tree/.git" ]]; then
        mkdir -p "$here/build"
        "$here/engine/engine.sh" "$tree"
    fi
    local commit rev treehash
    commit=$(git -C "$tree" rev-parse --short HEAD)
    rev=$(sed -n 's/^MAIN=//p' "$here/engine/engine.sh")
    treehash=$(git -C "$tree" rev-parse HEAD^{tree})
    # TensorFold's root .dockerignore excludes the source tree; replace it for this context build only
    printf '.git\n.zig-cache\nzig-out\n' > "$tree/.dockerignore"
    docker build -f "$here/docker/Dockerfile" \
        --build-arg ZIG_COMMIT="$commit" \
        --build-arg TENSORFOLD_REV="$rev" \
        --build-arg TENSORFOLD_TREE="$treehash" \
        -t "$IMAGE" "$tree"
    docker save "$IMAGE" | wssh docker load
}

assets() {
    env_file
    local refdir=$here/build/reference-py
    if [[ ! -f "$refdir/src/tensorfold/families/deepseek_v41/cuda/rope.py" ]]; then
        rm -rf "$refdir"
        mkdir -p "$here/build"
        bash "$recipe/scripts/fetch-reference.sh" "$refdir"
    fi
    mkdir -p "$ASSETS_DIR/aot"
    # 1. Native DSENGR01 token map (tf-dsv41-token-map inside $IMAGE)
    docker run --rm -v "$MODEL_DIR:/model:ro" -v "$ASSETS_DIR:/assets" "$IMAGE" \
        tf-dsv41-token-map --tokenizer /model/tokenizer.json --config /model/config.json --output /assets/engram-token-map.bin

    local tools=/r/engine/zig/tools/zig
    local py="docker run --rm -v $recipe:/r:ro -v $refdir:/ref:ro -v $MODEL_DIR:/model:ro -v $ASSETS_DIR:/assets -w /r/engine/zig"
    # 2. Triton signatures and RoPE table (CONTEXT + 2048 rows)
    $py "$TRITON_IMAGE" python3 "$tools/triton_fill.py" sigs --py /ref/src --out /assets/sigs.json
    $py -e PYTHONPATH=/ref/src -e TF_DSV41_CONTEXT="$TF_DSV41_CONTEXT" "$TRITON_IMAGE" \
        python3 "$tools/dsv41_rope_tables.py" --config /model/config.json --rows $(( TF_DSV41_CONTEXT + 2048 )) --out /assets/rope.bin

    # 3. Enumerate AOT Triton variants for both 4K prefill and 2K fallback using the native image
    # shellcheck disable=SC2046
    docker run --rm -v "$ASSETS_DIR:/assets" $(env_flags "PF_4K|PREFILL_CHUNK|PREFILL_ROWS") \
        -e TF_DSV41_PF_4K=1 -e TF_DSV41_PREFILL_CHUNK=4096 -e TF_DSV41_PREFILL_ROWS=4096 \
        -e TF_DSV41_ASSETS=/assets -e TF_TP_WORLD=2 -e TF_TP_RANK=0 -e TF_TP_DEVICE=0 \
        "$IMAGE" tf-dsv41 aot-needs /assets/sigs.json /assets/needs-4k.json
    # shellcheck disable=SC2046
    docker run --rm -v "$ASSETS_DIR:/assets" $(env_flags "PF_4K|PREFILL_CHUNK|PREFILL_ROWS") \
        -e TF_DSV41_PF_4K=0 -e TF_DSV41_PREFILL_CHUNK=2048 -e TF_DSV41_PREFILL_ROWS=2048 \
        -e TF_DSV41_ASSETS=/assets -e TF_TP_WORLD=2 -e TF_TP_RANK=0 -e TF_TP_DEVICE=0 \
        "$IMAGE" tf-dsv41 aot-needs /assets/sigs.json /assets/needs-2k.json

    # 4. Compile missing sm_121 cubins with Triton 3.7.1
    for n in needs-4k needs-2k; do
        $py --gpus all -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas -e TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas \
            "$TRITON_IMAGE" python3 "$tools/triton_fill.py" compile --py /ref/src --needs "/assets/$n.json" \
            --options "$tools/dsv41_triton_options.json" --arch 121 --have /assets/aot --out /assets/aot
    done
    wssh "mkdir -p '$ASSETS_DIR'"
    rsync -a "$ASSETS_DIR/" "$WORKER_SSH:$ASSETS_DIR/"
}

cache() {
    env_file
    mkdir -p "$CACHE_DIR" "$STATE_DIR/sessions" "$PREPARED_DIR"
    cp "$recipe/config/pfdense-table.json" "$CACHE_DIR/"
    wssh "mkdir -p '$CACHE_DIR' '$STATE_DIR/sessions' '$PREPARED_DIR'"
    rsync -a "$CACHE_DIR/" "$WORKER_SSH:$CACHE_DIR/"
}

run_rank() {
    local rank=$1
    env_file
    local prefix=${CONTAINER_PREFIX:-tensorfold-zig}
    local extra_env
    extra_env=$(env_flags)
    mkdir -p "$PREPARED_DIR" "$STATE_DIR/sessions" "$CACHE_DIR"
    local cmd=(docker run --rm --init --name "${prefix}-r${rank}" --gpus all --ipc=host --network host
        --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK
        -v "$MODEL_DIR:/model:ro" -v "$ENGRAM_DIR:/engram:ro" -v "$ASSETS_DIR:/assets:ro"
        -v "$PREPARED_DIR:/prepared" -v "$STATE_DIR:/state" -v "$STATE_DIR/sessions:/sessions"
        -v "$CACHE_DIR:/cache")
    # shellcheck disable=SC2206
    cmd+=($extra_env)
    cmd+=(-e TF_TP_WORLD=2 -e "TF_TP_RANK=$rank" -e TF_TP_DEVICE=0
          -e TF_DSV41_ASSETS=/assets -e TF_DSV41_ENGRAM_DIR=/engram
          -e TF_DSV41_PREPARED=/prepared -e TF_DSV41_SESSION_DISK=/sessions
          -e TF_RANK_SECRET_FILE=/state/rank-secret
          -e TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin
          "$IMAGE")
    if [[ "$rank" == 0 ]]; then
        cmd+=(tensorfold-dsv41 serve /model
              --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
              --parallel "${TF_DSV41_SLOTS:-8}" --context "${TF_DSV41_CONTEXT:-1048576}"
              --name "${SERVED_NAME:-DeepSeek-V4.1-Flash-TF}" --max-tokens 32768)
        if [[ "${TF_DSV41_IMAGES:-0}" == native ]]; then
            cmd+=(--vision --vision-image-tokens 8192 --vision-max-images "${TF_DSV41_VISION_MAX_IMAGES:-8}" --vision-video-tokens 8192)
        fi
        [[ "${TF_DSV41_THINKING:-1}" != 0 ]] || cmd+=(--no-thinking)
        [[ -z "${TF_DSV41_DEFAULT_EFFORT:-}" ]] || cmd+=(--reasoning-effort "$TF_DSV41_DEFAULT_EFFORT")
    else
        cmd+=(tf-dsv41 follow /model /assets)
    fi
    exec "${cmd[@]}"
}

start() {
    env_file
    local cfg secret
    cfg=$(realpath "$config")
    mkdir -p "$STATE_DIR"
    secret="$STATE_DIR/rank-secret"
    if [[ ! -s "$secret" ]]; then
        (umask 077; head -c 32 /dev/urandom | base64 > "$secret")
    fi
    chmod 600 "$secret"
    wssh "mkdir -p '$(dirname "$cfg")' '$here' '$STATE_DIR'"
    scp -q "$cfg" "$WORKER_SSH:$cfg"
    scp -q "$secret" "$WORKER_SSH:$secret"
    wssh "chmod 600 '$secret'"
    rsync -a --exclude build --exclude .git "$here/" "$WORKER_SSH:$here/"
    wssh "CONFIG='$cfg' nohup '$here/scripts/stage.sh' run-rank 1 > /tmp/dsv41-r1.log 2>&1 < /dev/null &"
    sleep 2
    CONFIG="$cfg" nohup "$here/scripts/stage.sh" run-rank 0 > /tmp/dsv41-r0.log 2>&1 < /dev/null &
    log "starting; check /tmp/dsv41-r0.log (about 2 minutes once prepared, ~8 minutes on first boot)"
}

stop() {
    env_file
    local prefix=${CONTAINER_PREFIX:-tensorfold-zig}
    docker stop -t 80 "${prefix}-r0" >/dev/null 2>&1 || true
    wssh "docker stop -t 30 '${prefix}-r1' >/dev/null 2>&1 || true"
    log stopped
}

case "${1:-}" in
setup) setup ;; weights) weights ;; engram) engram ;; engine) engine ;; assets) assets ;; cache) cache ;;
all) setup; weights; engram; engine; assets; cache ;;
run-rank) shift; run_rank "$@" ;;
start) start ;; stop) stop ;;
*) sed -n '2,14p' "$0"; exit 2 ;;
esac

#!/usr/bin/env bash
# Assemble the native engine source tree: upstream TensorFold main at the pinned commit plus this repo's seven patches
# (TF_DSV41_BIAS_VL path validation, CUDA vision tower + image decoder hardening, sm_121 x3gm v3 + RoCE polling,
# video_url frame sampling via libtfvideo, calibration suspect-row retiming + draft overhead, IDX_IOTA / ROT_FOLD /
# KV_MIRROR decode speedups, and zero-spill sm_121 x3ld + dense3 DSpark fusion).
#   engine/engine.sh DIR      writes the patched git repository into DIR
# Set TENSORFOLD_SOURCE to an existing local TensorFold clone to skip cloning from GitHub.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:?usage: engine/engine.sh DIR}
MAIN=e31eeb976d41246214247f8ce962fbec9783f844
EXPECTED_TREE=ba71ec8c58eaf702d40752d9056b2f925fc997a0
REPO=${TENSORFOLD_REPO:-https://github.com/ashhart/TensorFold.git}

if [[ -n "${TENSORFOLD_SOURCE:-}" && -d "$TENSORFOLD_SOURCE/.git" ]]; then
    git clone -q --no-checkout "$TENSORFOLD_SOURCE" "$dir"
    if ! git -C "$dir" cat-file -e "$MAIN^{commit}" 2>/dev/null; then
        git -C "$dir" fetch -q "$REPO" "$MAIN"
    fi
else
    git clone -q --no-checkout "$REPO" "$dir"
    if ! git -C "$dir" cat-file -e "$MAIN^{commit}" 2>/dev/null; then
        git -C "$dir" fetch -q origin "$MAIN"
    fi
fi

cd "$dir"
git -c advice.detachedHead=false checkout -q "$MAIN"
id=(-c user.name=recipe -c user.email=recipe@localhost)
git "${id[@]}" am -q --3way "$here"/patches/*.patch
got=$(git rev-parse HEAD^{tree})
if [[ "$got" != "$EXPECTED_TREE" ]]; then
    echo "warning: engine tree $got differs from expected $EXPECTED_TREE" >&2
fi
echo "engine tree at $got (base ${MAIN:0:9}) in $dir"

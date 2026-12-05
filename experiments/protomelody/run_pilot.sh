#!/usr/bin/env bash
# ProtoMelody pilot (HSN + UHH): SAE -> melody head (labels) -> melody head (imitate Perch v2).
#
# Each stage writes result/pilot/<stage>.done when it finishes; re-running the script skips
# finished stages, so it can be restarted after a crash.
#
# Usage (from the repository root, with BirdSet prepared under data/BirdSet):
#   nohup experiments/protomelody/run_pilot.sh > logs/run_pilot.log 2>&1 &
set -euo pipefail

VENV=${VENV:-/tmp/uv-venv}
CABRNET="$VENV/bin/cabrnet"
PY="$VENV/bin/python"
OUT=${OUT:-result/pilot}
DEVICE=${DEVICE:-cuda:0}
mkdir -p "$OUT"

stage() {  # stage <name> <command...>
    local name=$1
    shift
    if [[ -f "$OUT/$name.done" ]]; then
        echo "[$(date -Is)] skip $name (done)"
        return
    fi
    echo "[$(date -Is)] START $name: $*"
    local t0=$SECONDS
    "$@"
    echo "[$(date -Is)] DONE $name in $((SECONDS - t0)) s"
    touch "$OUT/$name.done"
}

# 1a. Focal Perch feature pairs for the SAE (pink noise applied at extraction, as in the repo).
stage sae_features \
    "$PY" src/cabrnet/archs/protomelody/extract_features.py \
    --config-dir configs/protomelody_pilot/sae --output-dir "$OUT/sae_features" --device "$DEVICE" --overwrite

# 1b. Sparse autoencoder.
stage sae_train \
    "$CABRNET" train_autoencoder \
    --config-dir configs/protomelody_pilot/sae --input-dir "$OUT/sae_features" --output-dir "$OUT/sae_run" \
    --device "$DEVICE" --overwrite

SAE_STATE="$OUT/sae_run/final/model_state.pth"

# 2. Melody head on BirdSet labels (frozen Perch + SAE encoder, on-the-fly pink noise).
stage head_labels \
    "$CABRNET" train \
    --config-dir configs/protomelody_pilot --output-dir "$OUT/head_labels" \
    --load-weights "extractor.add_on.sae=$SAE_STATE" --no-save-best --device "$DEVICE" --overwrite

# 3. Melody head imitating Perch v2 (BCE on sigmoid(Perch logits)).
stage head_distill \
    "$CABRNET" train \
    --config-dir configs/protomelody_pilot_distill --output-dir "$OUT/head_distill" \
    --load-weights "extractor.add_on.sae=$SAE_STATE" --no-save-best --device "$DEVICE" --overwrite

echo "[$(date -Is)] PIPELINE FINISHED"

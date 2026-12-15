#!/usr/bin/env bash
# Runs inside a job pod (started by claude_code_runpod.py from the repository root).
#
# Fetches the public files of the paper's 4-layer decomposition and of its target model,
# installs the reference repository at the paper tag, compares the VPD components with the
# closed-form sRSPD (COALA) on one transformer layer, and repeats the comparison on every layer
# only if the closed form has the lower loss on that layer. With LAYERS set (for example
# LAYERS=all) that comparison is run directly. No secret is read or printed here.
set -euo pipefail
export PYTHONUNBUFFERED=1

LAYER=${LAYER:-1}
FIT_BATCHES=${FIT_BATCHES:-24}
EVAL_BATCHES=${EVAL_BATCHES:-24}
MICROBATCH=${MICROBATCH:-8}
ROOT=${JOB_ROOT:-/root/delta-leakage-job}
HERE=$(cd "$(dirname "$0")/.." && pwd)          # experiments/delta-leakage
DECOMP_RUN=s-55ea3f9b
TARGET_RUN=t-9d2b8f02
TARGET_SHA=155e0e9ee8f899ab100bdb84224751308ae86ed57f746dbea403b93276a96552
DATA_URL=https://huggingface.co/datasets/danbraunai/pile-uncopyrighted-tok-shuffled/resolve/6f141f6e4edc32fea842f2ece0d3477b15c3dc90/data/val-00000-of-00012.parquet

mkdir -p "$ROOT/decomp" "$ROOT/target" "$ROOT/data" "$ROOT/out"
say() { echo "[job $(date -u +%H:%M:%S)] $*"; }

# ---- 0. is the model already on a mounted volume? (reported; used when the checksum matches)
for v in /vol/*; do
  [ -d "$v" ] || continue
  say "searching $v"
  timeout 300 find "$v" -maxdepth 8 \( -name 'model_step_99999*' -o -name 'model_400000.pth' \) -printf '[found] %p %s bytes\n' 2>/dev/null || true
done
FOUND=$(timeout 300 find /vol -maxdepth 8 -name 'model_step_99999.safetensors' 2>/dev/null | head -1 || true)
if [ -n "$FOUND" ] && [ "$(sha256sum "$FOUND" | cut -d' ' -f1)" = "$TARGET_SHA" ]; then
  say "target weights taken from the volume: $FOUND"
  cp "$FOUND" "$ROOT/target/model_step_99999.safetensors"
fi

# ---- 1. files of the two runs (public; fetched without credentials)
fetch() {  # fetch <run> <file> <destination>; tries both addresses of the file store
  local run=$1 file=$2 dest=$3 base
  [ -s "$dest" ] && return 0
  for base in https://api.wandb.ai/files/goodfire/spd https://forge.coreweave.com/files/goodfire/spd; do
    if curl -fsSL --retry 4 --retry-delay 5 -o "$dest.part" "$base/$run/$file"; then
      mv "$dest.part" "$dest"; say "fetched $run/$file ($(stat -c %s "$dest") bytes) from ${base#https://}"; return 0
    fi
  done
  rm -f "$dest.part"; return 1
}
fetch $DECOMP_RUN final_config.yaml "$ROOT/decomp/final_config.yaml"
fetch $DECOMP_RUN model_400000.pth "$ROOT/decomp/model_400000.pth"
fetch $TARGET_RUN model_config.yaml "$ROOT/target/model_config.yaml"
if [ ! -s "$ROOT/target/model_step_99999.safetensors" ]; then
  fetch $TARGET_RUN model_step_99999.pt "$ROOT/target/model_step_99999.pt" \
    || fetch $TARGET_RUN model_step_99999.safetensors "$ROOT/target/model_step_99999.safetensors"
fi
if [ -s "$ROOT/target/model_step_99999.safetensors" ]; then
  echo "$TARGET_SHA  $ROOT/target/model_step_99999.safetensors" | sha256sum -c - \
    || say "WARNING: the target weights differ from the checksum recorded earlier for this file name"
fi
curl -fsSL --retry 4 --retry-delay 5 -o "$ROOT/data/val-00000-of-00012.parquet" "$DATA_URL"
ls -l "$ROOT/decomp" "$ROOT/target" "$ROOT/data"
say "final_config.yaml of the decomposition run:"; cat "$ROOT/decomp/final_config.yaml"
say "model_config.yaml of the target run:"; cat "$ROOT/target/model_config.yaml"

# ---- 2. the reference repository at the paper tag, with its locked dependencies
python3 -m pip install -q --root-user-action=ignore uv
git clone --quiet --depth 1 --branch vpd-paper https://github.com/goodfire-ai/param-decomp "$ROOT/param-decomp"
git -C "$ROOT/param-decomp" log -1 --format='[upstream] %H %cd'
(cd "$ROOT/param-decomp" && uv venv -q --python 3.13 "$ROOT/venv" \
  && UV_PROJECT_ENVIRONMENT="$ROOT/venv" uv sync -q --frozen)
PY="$ROOT/venv/bin/python"
"$PY" -c "import torch, param_decomp, pyarrow, safetensors; print('[env] torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'threads', torch.get_num_threads())"

# ---- 3. one layer; then every layer only if the closed form has the lower loss there
cd "$HERE"
compare() {  # compare <layers> <output directory>
  PYTHONPATH="$HERE" "$PY" -m delta_leakage.layer_compare --decomp-dir "$ROOT/decomp" --target-dir "$ROOT/target" \
    --layers "$1" --out "$2" --data "parquet:$ROOT/data/val-00000-of-00012.parquet" \
    --microbatch "$MICROBATCH" --fit-batches "$FIT_BATCHES" --eval-batches "$EVAL_BATCHES"
}
if [ -n "${LAYERS:-}" ]; then  # the layers are given: no one-layer stage, no decision
  say "comparison on layers: $LAYERS"
  compare "$LAYERS" "$ROOT/out/$LAYERS"
  say "done"
  exit 0
fi
say "comparison on layer $LAYER"
compare "$LAYER" "$ROOT/out/layer$LAYER"
DECISION=$("$PY" - "$ROOT/out/layer$LAYER/layer_compare.json" <<'PYEOF'
import json, sys
v = json.load(open(sys.argv[1]))["verdict"]
wins = v["closed_form_lower_leakage_than_alive_vpd_components_at_equal_count"]
better = 2 * wins > v["matrices"] or v["closed_form_lower_cross_entropy_than_alive_vpd_components_at_equal_count"]
print("all" if better else "stop")
PYEOF
)
say "decision after layer $LAYER: $DECISION (closed form better = lower leakage than the alive VPD components at equal count in most matrices, or lower cross-entropy)"
if [ "$DECISION" = all ]; then
  say "comparison on every layer"
  compare all "$ROOT/out/all"
fi
say "done"

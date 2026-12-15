#!/usr/bin/env bash
# Runs inside a job pod with a graphics card (started by claude_code_runpod.py from the
# repository root).
#
# Fetches the public files of the paper's 4-layer decomposition and of its target model,
# installs the reference repository at the paper tag, and measures what the delta matrix
# contributes: cross-entropy and KL to the target under every mask mode with the delta removed,
# at its upstream default, and held at causal importance 1; the leakage of each term per matrix;
# and the random rank-1 baseline. One short trial precedes the evaluation. Results are written
# after every group to the results volume when one is mounted, and printed into the job log as
# tagged lines (delta_leakage.collect reads them back). No secret is read or printed here.
set -euo pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled
# a pod reports every core of its host; linear algebra on the processor stalls when it starts a thread for each
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}

ROOT=${JOB_ROOT:-/root/delta-leakage-job}
HERE=$(cd "$(dirname "$0")/.." && pwd)          # experiments/delta-leakage
VOLUME=${RESULTS_VOLUME:-/vol/results}
GROUP_SEQUENCES=${GROUP_SEQUENCES:-128}
MIN_GROUPS=${MIN_GROUPS:-4}
MAX_GROUPS=${MAX_GROUPS:-12}
STOCH_SAMPLES=${STOCH_SAMPLES:-4}
PGD_RESTARTS=${PGD_RESTARTS:-2}
RANDOM_K=${RANDOM_K:-1 10 100 alive max}
RANDOM_GROUPS=${RANDOM_GROUPS:-2}
DECOMP_RUN=s-55ea3f9b
TARGET_RUN=t-9d2b8f02
DECOMP_SHA=fdd794abda8ca79e98f4644590c0c6e696261d9b84b34c8e83f94a2cc3607a93
TARGET_SHA=650f2eb603fe9fe649671c0c89b86746655bc49c96aa1ad00fbb4c1bf3c6c3b6
DATA_URL=https://huggingface.co/datasets/danbraunai/pile-uncopyrighted-tok-shuffled/resolve/6f141f6e4edc32fea842f2ece0d3477b15c3dc90/data/val-00000-of-00012.parquet
say() { echo "[job $(date -u +%H:%M:%S)] $*"; }

if [ -d "$VOLUME" ]; then
  FILES=$VOLUME/delta-leakage/models; OUT=$VOLUME/delta-leakage/real_eval
  say "results volume: $OUT; model files kept in $FILES"
else
  FILES=$ROOT/files; OUT=$ROOT/out
  say "no results volume mounted"
fi
mkdir -p "$FILES/decomp" "$FILES/target" "$FILES/data" "$OUT" "$ROOT"

# ---- 1. files of the two runs (public; fetched without credentials; kept on the volume)
fetch() {  # fetch <run> <file> <destination>; tries both addresses of the file store
  local run=$1 file=$2 dest=$3 base
  [ -s "$dest" ] && { say "present: $dest"; return 0; }
  for base in https://api.wandb.ai/files/goodfire/spd https://forge.coreweave.com/files/goodfire/spd; do
    if curl -fsSL --retry 4 --retry-delay 5 -o "$dest.part" "$base/$run/$file"; then
      mv "$dest.part" "$dest"; say "fetched $run/$file ($(stat -c %s "$dest") bytes) from ${base#https://}"; return 0
    fi
  done
  rm -f "$dest.part"; return 1
}
fetch $DECOMP_RUN final_config.yaml "$FILES/decomp/final_config.yaml"
fetch $DECOMP_RUN model_400000.pth "$FILES/decomp/model_400000.pth"
fetch $TARGET_RUN model_config.yaml "$FILES/target/model_config.yaml"
fetch $TARGET_RUN model_step_99999.pt "$FILES/target/model_step_99999.pt"
[ -s "$FILES/data/val-00000-of-00012.parquet" ] \
  || { curl -fsSL --retry 4 --retry-delay 5 -o "$FILES/data/val.part" "$DATA_URL" && mv "$FILES/data/val.part" "$FILES/data/val-00000-of-00012.parquet"; }
echo "$DECOMP_SHA  $FILES/decomp/model_400000.pth" | sha256sum -c -
echo "$TARGET_SHA  $FILES/target/model_step_99999.pt" | sha256sum -c -

# ---- 2. the reference repository at the paper tag, with its locked dependencies
python3 -m pip install -q --root-user-action=ignore uv
git clone --quiet --depth 1 --branch vpd-paper https://github.com/goodfire-ai/param-decomp "$ROOT/param-decomp"
git -C "$ROOT/param-decomp" log -1 --format='[upstream] %H %cd'
(cd "$ROOT/param-decomp" && uv venv -q --python 3.13 "$ROOT/venv" \
  && UV_PROJECT_ENVIRONMENT="$ROOT/venv" uv sync -q --frozen)
PY="$ROOT/venv/bin/python"
"$PY" - <<'PYEOF'
import torch
print("[env] torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "no CUDA device is visible in this image"
print("[env] card", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30), "GB")
PYEOF

cd "$HERE"
export PYTHONPATH="$HERE"
evaluate() {  # evaluate <output directory> <run name> <microbatch> <further arguments...>
  local out=$1 name=$2 mb=$3; shift 3
  "$PY" -m delta_leakage.real_eval --decomp-dir "$FILES/decomp" --target-dir "$FILES/target" --out "$out" \
    --data "parquet:$FILES/data/val-00000-of-00012.parquet" --emit-name "$name" --microbatch "$mb" "$@"
}

# ---- 3. trial: one microbatch through every step; the larger microbatch is kept if it fits
MICROBATCH=${MICROBATCH:-}
for mb in ${MICROBATCH:-32 16}; do
  say "trial with microbatches of $mb sequences"
  T0=$(date +%s)
  if evaluate "$ROOT/trial$mb" real_eval_trial "$mb" --group-sequences "$mb" --min-groups 1 --max-groups 1 \
       --n-stoch-samples 1 --n-pgd-restarts 1 --random-k 10 --random-groups 1 > "$ROOT/trial$mb.log" 2>&1; then
    grep -E '^\[(load|gate|group|random)' "$ROOT/trial$mb.log" | cut -c1-400
    say "trial finished in $(( $(date +%s) - T0 )) s"; MICROBATCH=$mb; break
  fi
  tail -25 "$ROOT/trial$mb.log"; say "trial with microbatches of $mb failed"; MICROBATCH=
done
[ -n "$MICROBATCH" ] || { say "no trial succeeded"; exit 1; }

# ---- 4. the evaluation
say "evaluation: groups of $GROUP_SEQUENCES sequences in microbatches of $MICROBATCH; $MIN_GROUPS to $MAX_GROUPS groups"
# shellcheck disable=SC2086
evaluate "$OUT" real_eval "$MICROBATCH" --group-sequences "$GROUP_SEQUENCES" --min-groups "$MIN_GROUPS" \
  --max-groups "$MAX_GROUPS" --n-stoch-samples "$STOCH_SAMPLES" --n-pgd-restarts "$PGD_RESTARTS" \
  --random-k $RANDOM_K --random-groups "$RANDOM_GROUPS"
say "done"

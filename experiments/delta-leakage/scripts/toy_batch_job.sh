#!/usr/bin/env bash
# Runs inside a job pod with a graphics card (started by claude_code_runpod.py from the
# repository root). Trains and evaluates the toy runs listed in RUN_LIST (one per line: name,
# then the arguments of delta_leakage.toy), several at a time. Each finished run is printed into
# the job log as tagged lines (delta_leakage.collect reads them back) and copied to the results
# volume when one is mounted; a run already on the volume is not trained again, so a relaunch
# resumes. No secret is read or printed here.
set -euo pipefail
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled

ROOT=${JOB_ROOT:-/root/delta-leakage-job}
HERE=$(cd "$(dirname "$0")/.." && pwd)          # experiments/delta-leakage
RUN_LIST=${RUN_LIST:-$HERE/scripts/toy_runs_noise_sweep.txt}
VOLUME=${RESULTS_VOLUME:-/vol/results}
STORE=$VOLUME/delta-leakage/toy
DEVICE=${DEVICE:-cuda}
mkdir -p "$ROOT/runs"
say() { echo "[job $(date -u +%H:%M:%S)] $*"; }

if [ -d "$VOLUME" ]; then mkdir -p "$STORE"; say "results volume: $STORE ($(ls "$STORE" | wc -l) runs present)"; else STORE=; say "no results volume mounted"; fi

# ---- the reference repository at the paper tag, with its locked dependencies
python3 -m pip install -q --root-user-action=ignore uv
git clone --quiet --depth 1 --branch vpd-paper https://github.com/goodfire-ai/param-decomp "$ROOT/param-decomp"
git -C "$ROOT/param-decomp" log -1 --format='[upstream] %H %cd'
(cd "$ROOT/param-decomp" && uv venv -q --python 3.13 "$ROOT/venv" \
  && UV_PROJECT_ENVIRONMENT="$ROOT/venv" uv sync -q --frozen)
PY="$ROOT/venv/bin/python"
"$PY" - "$DEVICE" <<'PYEOF'
import sys, torch
print("[env] torch", torch.__version__, "cuda", torch.cuda.is_available(), "processors", torch.get_num_threads())
if sys.argv[1].startswith("cuda"):
    assert torch.cuda.is_available(), "no CUDA device is visible in this image"
    print("[env] card", torch.cuda.get_device_name(0))
PYEOF

cd "$HERE"
export PYTHONPATH="$HERE"
PARALLEL=${PARALLEL:-$(( $(nproc) > 13 ? 12 : ($(nproc) > 2 ? $(nproc) - 1 : 2) ))}
say "$(grep -c . "$RUN_LIST") runs listed, $PARALLEL at a time, training on $DEVICE"

# ---- one short trial before the batch
"$PY" -m delta_leakage.toy --out "$ROOT/runs/_trial" --batch-size 1024 --threads 1 --device "$DEVICE" --steps 200 \
  --n-groups 1 --n-pgd-restarts 1 --n-stoch-samples 1 --n-random-groups 1 --random-k 300 > "$ROOT/runs/_trial.log" 2>&1 \
  || { tail -40 "$ROOT/runs/_trial.log"; say "trial run failed"; exit 1; }
say "trial run finished ($("$PY" -c "import json,sys; print(round(json.load(open(sys.argv[1]))['train_seconds'],1))" "$ROOT/runs/_trial/results.json") s for 200 steps)"

cat > "$ROOT/run_one.sh" <<RUNEOF
#!/usr/bin/env bash
# usage: run_one.sh <name> <toy arguments...>
name=\$1; shift
out=$ROOT/runs/\$name
if [ -n "$STORE" ] && [ -s "$STORE/\$name/results.json" ]; then
  mkdir -p "\$out"; cp "$STORE/\$name/results.json" "$STORE/\$name/metrics.jsonl" "\$out/"
  echo "[job \$(date -u +%H:%M:%S)] \$name: taken from the results volume"
else
  mkdir -p "\$out"
  if ! "$PY" -m delta_leakage.toy --out "\$out" --batch-size 1024 --threads 1 --device "$DEVICE" "\$@" > "\$out/log.txt" 2>&1; then
    echo "[job \$(date -u +%H:%M:%S)] \$name: FAILED"; tail -15 "\$out/log.txt"; exit 0
  fi
  if [ -n "$STORE" ]; then mkdir -p "$STORE/\$name" && cp "\$out/results.json" "\$out/metrics.jsonl" "\$out"/model_*.pth "$STORE/\$name/"; fi
  echo "[job \$(date -u +%H:%M:%S)] \$name: done"
fi
"$PY" -m delta_leakage.collect --emit "\$name" "\$out/results.json" "\$out/metrics.jsonl"
RUNEOF
chmod +x "$ROOT/run_one.sh"

grep . "$RUN_LIST" | xargs -P "$PARALLEL" -L 1 bash "$ROOT/run_one.sh"
FINISHED=$(ls "$ROOT"/runs/*/results.json | grep -vc _trial || true)
say "finished: $FINISHED of $(grep -c . "$RUN_LIST") runs"
[ "$FINISHED" = "$(grep -c . "$RUN_LIST")" ]

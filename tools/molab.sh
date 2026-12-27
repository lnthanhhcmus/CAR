#!/usr/bin/env bash
# Launcher for the CAR revision experiments on Molab. Usage: bash tools/molab.sh <command> [args]
# It finds the work directory from its own location and the interpreter of the native Molab
# environment. It never creates a virtual environment and never reinstalls torch.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(dirname "$HERE")"
WORK="$(dirname "$SRC")"
export CAR_WORK="$WORK"
export HF_HOME="${HF_HOME:-$WORK/hf_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$WORK/logs" "$WORK/runs" "$WORK/data" "$WORK/provenance"

if [ -n "${CAR_PY:-}" ]; then PY="$CAR_PY"
elif [ -x /tmp/uv-venv/bin/python ]; then PY=/tmp/uv-venv/bin/python
else PY="$(command -v python3)"; fi

run_py() { (cd "$SRC" && "$PY" -m r1.cli "$@"); }

# a finished background job can remain as a zombie: treat it as not running
alive() { [ -d "/proc/$1" ] && ! grep -q '^State:[[:space:]]*Z' "/proc/$1/status" 2>/dev/null; }

# start a job in the background: bg <name> <cli args...>
bg() {
  local name="$1"; shift
  local log="$WORK/logs/$name.log" pid="$WORK/logs/$name.pid"
  if [ -f "$pid" ] && alive "$(cat "$pid")"; then
    echo "ALREADY_RUNNING $name pid $(cat "$pid")"; exit 1
  fi
  (cd "$SRC" && nohup setsid "$PY" -m r1.cli "$@" >>"$log" 2>&1 </dev/null & echo $! >"$pid")
  sleep 2
  if alive "$(cat "$pid")"; then echo "STARTED $name pid $(cat "$pid") log $log"
  else echo "FAILED_TO_START $name"; tail -n 30 "$log"; exit 1; fi
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  env)
    echo "interpreter: $PY"; run_py env; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true
    df -h "$WORK" | tail -n 1 ;;
  setup)
    # install only what is missing; torch is left untouched
    missing="$("$PY" - <<'PYEOF'
import importlib.util as u
need = {"transformers": "transformers", "datasets": "datasets", "accelerate": "accelerate",
        "pandas": "pandas", "PIL": "pillow", "numpy": "numpy", "torchvision": "torchvision"}
print(" ".join(p for m, p in need.items() if u.find_spec(m) is None))
PYEOF
)"
    echo "missing packages: ${missing:-none}"
    if echo " $missing " | grep -q " torchvision "; then
      echo "torchvision is missing: install the build matching the native torch by hand, see RUNBOOK"; exit 1; fi
    if [ -n "$missing" ]; then
      if command -v uv >/dev/null; then uv pip install --no-deps --python "$PY" $missing
      else "$PY" -m pip install --no-deps $missing; fi
    fi
    "$PY" -m pip freeze >"$WORK/provenance/pip_freeze.txt" 2>/dev/null || uv pip freeze --python "$PY" >"$WORK/provenance/pip_freeze.txt"
    run_py env | tee "$WORK/provenance/env.txt"
    (cd "$SRC" && "$PY" -m unittest discover -s tests -p test_r1.py 2>&1 | tail -n 4)
    echo SETUP_DONE ;;
  atomic)        bg atomic atomic "$@" ;;
  encode)        ds="$1"; shift; bg "encode_$ds" encode -d "$ds" "$@" ;;
  retrieve)      ds="$1"; shift; bg "retrieve_$ds" retrieve -d "$ds" -c "$@" ;;
  infer)         ds="$1"; model="$2"; shift 2; bg "infer_${ds}_${model}" infer -d "$ds" -m "$model" -c "$@" ;;
  batch)
    # run the command lines of tools/jobs/<name>.txt one after another in the background
    f="$SRC/tools/jobs/$1.txt"; [ -f "$f" ] || { echo "no job file $f"; exit 1; }
    name="batch_$1"; log="$WORK/logs/$name.log"; pid="$WORK/logs/$name.pid"
    if [ -f "$pid" ] && alive "$(cat "$pid")"; then echo "ALREADY_RUNNING $name pid $(cat "$pid")"; exit 1; fi
    (cd "$SRC" && nohup setsid bash "$SRC/tools/run_batch.sh" "$PY" "$f" >>"$log" 2>&1 </dev/null & echo $! >"$pid")
    sleep 2
    if alive "$(cat "$pid")"; then echo "STARTED $name pid $(cat "$pid") log $log"; else echo "FAILED_TO_START $name"; tail -n 30 "$log"; exit 1; fi ;;
  show)          run_py show "$@" ;;
  compare)       run_py compare "$@" ;;
  table)         run_py table "$@" ;;
  drift)         run_py drift "$@" ;;
  smoke)
    # real models on 8 questions: encoders, retrieval, VLM generation, scoring, resume
    run_py encode -d mmmu --limit 8
    run_py retrieve -d mmmu -c car flat
    run_py infer -d mmmu -m "${1:-qwen}" -c none car --limit 8
    run_py infer -d mmmu -m "${1:-qwen}" -c none car --limit 8
    echo SMOKE_PASS ;;
  status)
    for p in "$WORK"/logs/*.pid; do [ -e "$p" ] || continue
      n="$(basename "$p" .pid)"
      if alive "$(cat "$p")"; then s=RUNNING; else s=stopped; fi
      echo "$s $n: $(tail -n 1 "$WORK/logs/$n.log" 2>/dev/null)"; done
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader || true ;;
  stop)
    p="$WORK/logs/$1.pid"; kill "$(cat "$p")" && echo "STOPPED $1" ;;
  *)
    echo "commands: env | setup | atomic | encode <ds> | retrieve <ds> <cond...> | infer <ds> <model> <cond...> [--options]"
    echo "          batch <job file name> | smoke [model] | show | compare | table | drift | status | stop <job>" ;;
esac

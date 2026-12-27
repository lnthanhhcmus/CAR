#!/usr/bin/env bash
# Run the r1.cli command lines of a job file one after another. Used by `molab.sh batch`.
# A line "wait <path relative to the work directory>" blocks until that file exists.
PY="$1"; FILE="$2"
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ""|\#*) continue ;; esac
  case "$line" in
    wait\ *)
      target="${CAR_WORK}/${line#wait }"
      echo "BATCH_WAIT $(date -u +%H:%M:%S) $target"
      while [ ! -e "$target" ]; do sleep 30; done
      continue ;;
  esac
  echo "BATCH_STEP $(date -u +%H:%M:%S) $line"
  "$PY" -m r1.cli $line </dev/null || echo "BATCH_STEP_FAILED $line"
done < "$FILE"
echo "BATCH_DONE $(date -u +%H:%M:%S)"

#!/usr/bin/env bash
# Start COPIES independent `strands-decider serve` processes on one instance, each on its own CORES
# consecutive NeuronCores (copy i: cores CORE_OFFSET+i*CORES .. +CORES-1) and port BASE_PORT+i, bound to
# 127.0.0.1; wait until every /health answers. CPUSETS (optional, ';'-separated, one per copy) pins each
# copy's server and workers with taskset. Writes the pids to $OUT/pids.
#
#   CKPT=<hub id or dir> CORES=8 COPIES=8 BASE_PORT=8100 OUT=dir [STAGGER_S=3] tools/neuron/serve_copies.sh
set -uo pipefail
: "${CKPT:?}" "${CORES:?}" "${COPIES:?}" "${OUT:?}"
BASE_PORT=${BASE_PORT:-8100}; CORE_OFFSET=${CORE_OFFSET:-0}; ROOT_PORT_BASE=${ROOT_PORT_BASE:-$((BASE_PORT + 10000))}
PG_PORT_BASE=${PG_PORT_BASE:-$((BASE_PORT + 11000))}
mkdir -p "$OUT"; : > "$OUT/pids"
IFS=';' read -r -a SETS <<< "${CPUSETS:-}"
for i in $(seq 0 $((COPIES - 1))); do
  lo=$((CORE_OFFSET + i * CORES)); hi=$((lo + CORES - 1)); port=$((BASE_PORT + i))
  pin=(); [ -n "${SETS[$i]:-}" ] && pin=(taskset -c "${SETS[$i]}")
  # Each copy's collectives root and its workers' process group get their own ports (below the
  # ephemeral range): left to pick a free port each, 32 copies starting at once can race for one.
  NEURON_RT_ROOT_COMM_ID=${NEURON_RT_ROOT_COMM_ID:-127.0.0.1:$((ROOT_PORT_BASE + i))} \
  STRANDS_NEURON_PORT=$((PG_PORT_BASE + i)) \
  STRANDS_NEURON_TP=$CORES STRANDS_NEURON_CORES=$lo-$hi "${pin[@]}" \
    strands-decider serve "$CKPT" --device neuron --host 127.0.0.1 --port "$port" > "$OUT/serve_$i.log" 2>&1 &
  echo $! >> "$OUT/pids"
  # Starts STAGGER_S apart, so that copies don't compile and load at the same moment.
  sleep "${STAGGER_S:-3}"
done
t0=$(date +%s)
for i in $(seq 0 $((COPIES - 1))); do
  until curl -sf -m 5 "http://127.0.0.1:$((BASE_PORT + i))/health" > /dev/null; do
    kill -0 "$(sed -n "$((i + 1))p" "$OUT/pids")" 2>/dev/null || { echo "copy $i exited"; tail -5 "$OUT/serve_$i.log"; exit 1; }
    sleep 5
  done
done
echo "all $COPIES copies ready after $(( $(date +%s) - t0 )) s"

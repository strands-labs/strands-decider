#!/usr/bin/env bash
# One throughput configuration: COPIES copies of CORES NeuronCores each (serve_copies.sh, pinned to
# their NUMA nodes' vCPUs), then throughput.py with 1 and with Q30 questions per request, then stop.
#
#   CKPT=<hub id or dir> CORES=8 COPIES=8 REQUESTS=reqs.jsonl OUT=dir [CLIENTS=1] tools/neuron/tput_run.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CKPT:?}" "${CORES:?}" "${COPIES:?}" "${REQUESTS:?}" "${OUT:?}"
CLIENTS=${CLIENTS:-1}; Q30=${Q30:-30}; BASE_PORT=${BASE_PORT:-8100}
export STRANDS_NEURON_WARM=${STRANDS_NEURON_WARM:-none}
mkdir -p "$OUT"
export CPUSETS=${CPUSETS-$(python "$HERE/cpusets.py" "$CORES" "$COPIES")}
CKPT=$CKPT CORES=$CORES COPIES=$COPIES OUT=$OUT BASE_PORT=$BASE_PORT bash "$HERE/serve_copies.sh" || { kill $(cat "$OUT/pids") 2>/dev/null; exit 1; }
PORTS=$(seq -s, "$BASE_PORT" $((BASE_PORT + COPIES - 1)))
for q in 1 "$Q30"; do
  python "$HERE/throughput.py" --requests "$REQUESTS" --ports "$PORTS" --questions "$q" --clients "$CLIENTS" \
    --out "$OUT/q$q.json" || echo "q$q failed"
done
kill $(cat "$OUT/pids") 2>/dev/null; sleep 20
echo "TPUT_DONE $OUT"

#!/usr/bin/env bash
# Start Raon-SpeechChat's own worker and gateway on this machine.
#
#   bash scripts/serve_raon.sh <gpu ids> [gateway port]
#   bash scripts/serve_raon.sh 0          # one session: cross-play
#   bash scripts/serve_raon.sh 0,1        # two sessions: Raon self-play
#
# Run inside the raon environment (docs/models.md). Each GPU hosts one session.
# Self-play needs two GPUs behind ONE gateway: both seats connect to the same
# port and the router places each session on its own GPU.
#
# The script starts a private Ray head on its own ports and temp directory, so
# it does not touch another Ray cluster on the machine, and on exit it stops
# only the processes it started.
#
# RAON_BUNDLE         exported SGLang bundle (default models/raon-sglang-bundle)
# RAON_MEM_FRACTION   share of GPU memory SGLang reserves (its default is 0.75)
# RAON_RAY_PORT       Ray head port (default 6479). Change it to run two stacks.
# Logs go to runs/_servers/raon_*.log. Stop with Ctrl-C.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
GPUS=${1:?usage: serve_raon.sh <gpu ids, e.g. 0 or 0,1> [gateway port]}
PORT=${2:-8082}
BUNDLE=${RAON_BUNDLE:-$ROOT/models/raon-sglang-bundle}
GCS=${RAON_RAY_PORT:-6479}
RAY_TMP=/tmp/ray_dyafdb_$GCS
DEMO=$ROOT/third_party/Raon-SpeechChat-Demo
LOGS=$ROOT/runs/_servers
mkdir -p "$LOGS"
[ -d "$BUNDLE" ] || { echo "no bundle at $BUNDLE (see docs/models.md)"; exit 1; }
[ -f "$DEMO/launch_worker.py" ] || { echo "run scripts/setup_third_party.sh first"; exit 1; }
NGPU=$(awk -F, '{print NF}' <<<"$GPUS")
# The --gpu-ids values below are labels. Ray assigns devices from the visible
# set in order, so the visible set must be exactly the same list.
export CUDA_VISIBLE_DEVICES=$GPUS

cleanup() {
  kill ${WORKER:-} ${GATEWAY:-} 2>/dev/null || true
  # the Ray head's own processes all carry the temp directory in their arguments
  pkill -f "ray_dyafdb_${GCS}[/ ]" 2>/dev/null || true
}
trap cleanup EXIT

cd "$DEMO"
rm -rf "$RAY_TMP" && mkdir -p "$RAY_TMP"
ray start --head --port "$GCS" --ray-client-server-port $((GCS + 35000)) \
  --dashboard-port $((GCS + 1800)) --min-worker-port 62000 --max-worker-port 62499 \
  --temp-dir "$RAY_TMP" --num-gpus "$NGPU" --disable-usage-stats \
  > "$LOGS/raon_ray.log" 2>&1 || { echo "ray head failed, see $LOGS/raon_ray.log"; exit 1; }

# The session router, as a detached actor the worker and the gateway both find.
python - > "$LOGS/raon_router.log" 2>&1 <<PY || { echo "router failed, see $LOGS/raon_router.log"; exit 1; }
import ray
ray.init(address="127.0.0.1:$GCS", namespace="default")
from router.actor import make_router_actor_cls
make_router_actor_cls().options(name="fd_router", lifetime="detached").remote(
    health_interval=5.0, reconcile_interval=5.0, health_timeout=15.0, reserved_ttl_sec=30.0)
PY

FD_GPU_IDS=$GPUS python launch_worker.py --role worker-node \
  --ray-address "127.0.0.1:$GCS" --gpu-ids "$GPUS" --max-sessions-per-gpu 1 \
  --model-path "$BUNDLE" ${RAON_MEM_FRACTION:+--mem-fraction "$RAON_MEM_FRACTION"} \
  > "$LOGS/raon_worker.log" 2>&1 &
WORKER=$!

echo "loading Raon on GPU $GPUS (log: $LOGS/raon_worker.log) ..."
loaded() { local n; n=$(grep -ac 'model loaded gpu_id' "$LOGS/raon_worker.log" 2>/dev/null) || true; echo "${n:-0}"; }
until [ "$(loaded)" -ge "$NGPU" ]; do
  kill -0 $WORKER 2>/dev/null || { echo "worker exited, see the log"; exit 1; }
  sleep 10
done

# Without the speaker-embedding model the worker still runs, with a different
# voice setup than the paper's. Stop here instead of recording that.
grep -aq "default speaker ready source=silence-fallback has_embeds=True" "$LOGS/raon_worker.log" \
  || { echo "no default speaker embedding (see docs/models.md, Raon)"; exit 1; }

# The gateway refuses to start without the demo's built web frontend. The
# recorder never uses it, so an empty placeholder stands in for the build.
if [ ! -d frontend-next/out ]; then
  mkdir -p frontend-next/out && echo "dyafdb placeholder" > frontend-next/out/index.html
fi

# The gateway joins the head by its plain address. Ray's client-mode address
# breaks session start, so do not use that form here.
python launch_gateway.py --http --port "$PORT" --ray-address "127.0.0.1:$GCS" \
  > "$LOGS/raon_gateway.log" 2>&1 &
GATEWAY=$!
healthy() {
  curl -s --max-time 2 "http://localhost:$PORT/health" 2>/dev/null \
    | python -c 'import json,sys; print(json.load(sys.stdin)["router"]["healthy_worker_count"])' 2>/dev/null
}
until [ "$(healthy)" = "$NGPU" ]; do
  kill -0 $GATEWAY 2>/dev/null || { echo "gateway exited, see the log"; exit 1; }
  sleep 3
done
echo "Raon ready: ws://localhost:$PORT  ($NGPU session(s))"
wait

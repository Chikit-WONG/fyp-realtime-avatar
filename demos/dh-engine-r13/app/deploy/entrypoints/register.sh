#!/usr/bin/env bash
# Register this engine instance with the platform so the console lists it
# without manual entry. Registration is best effort: the engine still serves
# media when the platform is unreachable, and the platform keeps the last row.
set -uo pipefail

base="${DH_PLATFORM_BASE_URL:-}"
key="${DH_PLATFORM_API_KEY:-}"
if [[ -z "$base" || -z "$key" ]]; then
  echo "platform registration skipped: DH_PLATFORM_BASE_URL / DH_PLATFORM_API_KEY are not set"
  exit 0
fi

engine_id="${DH_ENGINE_ID:-${HOSTNAME:-$(hostname)}}"
name="${DH_ENGINE_NAME:-$engine_id}"
public_ip="${DH_PUBLIC_IP:-}"
internal_ip="${DH_INTERNAL_IP:-}"
# The application image ships VERSION at /app/VERSION; commit that file when
# the version changes so the heartbeat carries a real value.
version="${DH_ENGINE_VERSION:-$(cat /app/VERSION 2>/dev/null || echo unknown)}"
capacity="${DH_ENGINE_CAPACITY:-1}"
services="${DH_ENGINE_SERVICES:-engine,llm,voxcpm-tts,liveact}"

# The platform retains the last engine row across gateway restarts. Publishing a
# fresh heartbeat before uvicorn finishes its lifespan makes that stale row look
# usable while ASR and the parked LiveAct run are still warming. Wait for the
# application's real health endpoint: it only starts serving after the parked
# run has produced enough video.
ready_timeout="${DH_PLATFORM_REGISTER_READY_TIMEOUT_SEC:-300}"
if ! [[ "$ready_timeout" =~ ^[0-9]+$ ]]; then
  ready_timeout=300
fi
ready_url="http://127.0.0.1:${DH_ENGINE_PORT:-8080}/healthz"
ready_deadline=$((SECONDS + ready_timeout))
while ! curl -fsS --max-time 2 "$ready_url" >/dev/null 2>&1; do
  if (( SECONDS >= ready_deadline )); then
    echo "platform registration skipped: engine was not ready after ${ready_timeout}s"
    exit 0
  fi
  sleep 1
done

gpu_model=""
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_model="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | sed 's/[[:space:]]*$//')"
fi

payload="$(/opt/engine/bin/python - "$engine_id" "$name" "$internal_ip" "$public_ip" "$gpu_model" "$version" "$capacity" "$services" <<'PY'
import json
import sys

engine_id, name, internal_ip, public_ip, gpu_model, version, capacity, services = sys.argv[1:9]
print(json.dumps({
    "id": engine_id,
    "name": name,
    "internal_ip": internal_ip,
    "public_ip": public_ip,
    "gpu_model": gpu_model,
    "engine_version": version,
    "capacity": int(capacity) if capacity.isdigit() else 1,
    "services": [item for item in services.split(",") if item],
}))
PY
)" || exit 0

url="${base%/}/internal/engines/heartbeat"
# The platform may still be starting; a short retry loop avoids a restart just
# to register a row the console does not strictly need for media.
for attempt in 1 2 3 4 5; do
  code="$(curl -sS -o /tmp/dh-engine-heartbeat.json -w '%{http_code}' \
    -X POST "$url" \
    -H "Authorization: Bearer $key" \
    -H 'Content-Type: application/json' \
    --max-time 10 \
    -d "$payload" 2>/dev/null)"
  if [[ "$code" == "200" ]]; then
    echo "platform registration ok: ${engine_id} -> ${url}"
    exit 0
  fi
  echo "platform registration attempt ${attempt} failed (http ${code:-none})"
  sleep $((attempt * 2))
done

echo "platform registration failed after retries; continuing without it"
exit 0

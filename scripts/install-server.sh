#!/usr/bin/env bash
# One-command install of the always-on local memory: AlloyDB Omni + the memory service.
#
#   scripts/install-server.sh --project GCP_PROJECT --key /path/to/service-account.json
#
# Options: --port 8765 (service port), --bind 0.0.0.0 (127.0.0.1 = this machine only),
#          --ranking ai.rank|rrf (rrf when the key cannot call the Vertex ranker),
#          --default-memory NAME (used by MCP clients that send no memory name).
# Re-running keeps the existing database password and token. Writes deploy/local/.env (mode 600).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dir="$here/deploy/local"
env_file="$dir/.env"
project="" key="" port="" bind="" ranking="" default_memory=""
while [ $# -gt 0 ]; do
  case "$1" in
    --project) project="$2"; shift 2 ;;
    --key) key="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --bind) bind="$2"; shift 2 ;;
    --ranking) ranking="$2"; shift 2 ;;
    --default-memory) default_memory="$2"; shift 2 ;;
    -h|--help) sed -n 2,10p "$0"; exit 0 ;;
    *) echo "Unknown option $1" >&2; exit 2 ;;
  esac
done
command -v docker >/dev/null || { echo "Install Docker first" >&2; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "Install the docker compose plugin" >&2; exit 1; }

get() { [ -f "$env_file" ] && sed -n "s/^$1=//p" "$env_file" | tail -1 || true; }
random() { head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 32; }
project="${project:-$(get PROJECT_ID)}"
key="${key:-$(get GOOGLE_KEY_FILE)}"
[ -n "$project" ] || { echo "Pass --project (the Google Cloud project for Gemini and embeddings)" >&2; exit 2; }
[ -n "$key" ] && [ -f "$key" ] || { echo "Pass --key with a service-account JSON key file" >&2; exit 2; }
key="$(cd "$(dirname "$key")" && pwd)/$(basename "$key")"

umask 077
cat > "$env_file.tmp" <<CONF
PROJECT_ID=$project
GOOGLE_KEY_FILE=$key
POSTGRES_PASSWORD=$(get POSTGRES_PASSWORD | grep . || random)
MEMORY_SERVICE_TOKEN=$(get MEMORY_SERVICE_TOKEN | grep . || random)
MEMORY_PORT=${port:-$(get MEMORY_PORT | grep . || echo 8765)}
MEMORY_BIND=${bind:-$(get MEMORY_BIND | grep . || echo 0.0.0.0)}
MEMORY_RANKING=${ranking:-$(get MEMORY_RANKING | grep . || echo ai.rank)}
MEMORY_DEFAULT_NAME=${default_memory:-$(get MEMORY_DEFAULT_NAME)}
HOST_UID=$(id -u)
HOST_GID=$(id -g)
CONF
for extra in REGION GENAI_LOCATION LLM_PROVIDER LLM_MODEL MEMORY_MAINTENANCE_MODEL ANTHROPIC_API_KEY OPENAI_API_KEY OPENAI_BASE_URL \
  MEMORY_IDLE_SECONDS MEMORY_MEM_LIMIT OMNI_PORT OMNI_MEM_LIMIT OMNI_SHARED_BUFFERS OMNI_MAX_CONNECTIONS; do
  value="$(get $extra)"; [ -n "$value" ] && echo "$extra=$value" >> "$env_file.tmp"
done
mv "$env_file.tmp" "$env_file"

cd "$dir"
docker compose up -d --build
port="$(get MEMORY_PORT)"
host="$(get MEMORY_BIND)"; [ "$host" = 0.0.0.0 ] && host=127.0.0.1
echo -n "Waiting for the memory service"
for _ in $(seq 1 90); do
  if curl -fsS "http://$host:$port/health" >/dev/null 2>&1; then
    echo; echo "Memory service is up: http://$(hostname):$port"
    echo "Token: in $env_file (MEMORY_SERVICE_TOKEN). Connect a client with scripts/connect.mjs."
    exit 0
  fi
  echo -n .; sleep 2
done
echo; echo "The service did not become healthy; see: docker compose -f $dir/docker-compose.yml logs memory" >&2
exit 1

#!/bin/bash
# Starts AlloyDB Omni. With a Google service-account key mounted at /run/gkey.json, Omni's ML
# agent is enabled so ai.rank (the Vertex semantic ranker) works; without one, the memory
# service ranks with RRF (MEMORY_RANKING=rrf).
set -euo pipefail
args=(-c shared_buffers="${OMNI_SHARED_BUFFERS:-256MB}" -c max_connections="${OMNI_MAX_CONNECTIONS:-50}")
if [ -s /run/gkey.json ]; then
  install -o postgres -g postgres -m 600 /run/gkey.json /var/lib/postgresql/gkey.json
  args+=(-c omni_enable_ml_agent_process=on
         -c omni_google_cloud_private_key_file_path=/var/lib/postgresql/gkey.json)
fi
exec docker-entrypoint.sh postgres "${args[@]}"

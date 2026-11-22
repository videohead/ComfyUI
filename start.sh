#!/bin/sh
# Start ComfyUI (GPU) + the API v2 proxy + the comfy MCP service.
# Requires .env with COMFY_API_PROXY_TOKEN (already present in this repo).
# GPU: reserves all NVIDIA devices per the compose file's deploy section.
set -eu
DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PROJECT=comfyui
COMPOSE="$DIR/docker-compose.yml"
HEALTH="http://127.0.0.1:${COMFYUI_PORT:-8188}/system_stats"
HEALTH_TRIES=90
export COMFYUI_PORT="${COMFYUI_PORT:-8188}"
. "/opt/dev-projects/_lib.sh"
dc_up "$@"

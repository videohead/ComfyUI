#!/bin/sh
# Stop ComfyUI and its proxy/MCP services.
set -eu
DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PROJECT=comfyui
COMPOSE="$DIR/docker-compose.yml"
. "/opt/dev-projects/_lib.sh"
dc_down "$@"

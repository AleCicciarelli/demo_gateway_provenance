#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OLLAMA_HOST_URL="${OLLAMA_HOST:-http://ollama:11434}"

echo "[startup] Waiting for Ollama API at ${OLLAMA_HOST_URL}..."
for i in $(seq 1 60); do
  if curl -fsS "${OLLAMA_HOST_URL}/api/tags" >/dev/null 2>&1; then
    echo "[startup] Ollama is ready"
    break
  fi
  sleep 1
done

if ! curl -fsS "${OLLAMA_HOST_URL}/api/tags" >/dev/null 2>&1; then
  echo "[startup] Ollama API did not become ready"
  exit 1
fi

echo "[startup] Launching gateway..."
exec uvicorn gateway_provenance.api.app:app --host 0.0.0.0 --port 9000 --access-log

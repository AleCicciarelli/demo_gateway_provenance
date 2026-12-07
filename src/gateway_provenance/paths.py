"""Resolve repository assets for local development and the /app container."""
import os
from pathlib import Path

# Launch from the repository root, or set GATEWAY_ROOT for an installed package.
PROJECT_ROOT = Path(os.getenv("GATEWAY_ROOT", Path.cwd())).resolve()

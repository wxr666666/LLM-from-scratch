#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python -m src.train.train --config "$ROOT/configs/smoke.yaml"

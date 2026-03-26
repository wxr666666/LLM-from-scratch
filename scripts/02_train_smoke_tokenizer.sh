#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data/tokenizer"
cd "$ROOT"

python -m src.data.train_bpe \
  --input_files \
    "$ROOT/data/raw/TinyStoriesV2-GPT4-train.txt" \
    "$ROOT/data/raw/owt_train.txt" \
  --output_json "$ROOT/data/tokenizer/tokenizer_smoke.json" \
  --vocab_size 32768 \
  --min_frequency 2

#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data/tokenized"
cd "$ROOT"

cat "$ROOT/data/raw/TinyStoriesV2-GPT4-train.txt" "$ROOT/data/raw/owt_train.txt" > "$ROOT/data/raw/debug_train_merged.txt"
cat "$ROOT/data/raw/TinyStoriesV2-GPT4-valid.txt" "$ROOT/data/raw/owt_valid.txt" > "$ROOT/data/raw/debug_valid_merged.txt"

python -m src.data.tokenize_corpus \
  --tokenizer_json "$ROOT/data/tokenizer/tokenizer_smoke.json" \
  --input_txt "$ROOT/data/raw/debug_train_merged.txt" \
  --output_bin "$ROOT/data/tokenized/debug_train.bin"

python -m src.data.tokenize_corpus \
  --tokenizer_json "$ROOT/data/tokenizer/tokenizer_smoke.json" \
  --input_txt "$ROOT/data/raw/debug_valid_merged.txt" \
  --output_bin "$ROOT/data/tokenized/debug_valid.bin"

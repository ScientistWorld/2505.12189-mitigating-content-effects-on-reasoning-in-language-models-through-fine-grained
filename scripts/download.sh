#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 9.0 GB
# Estimated disk usage after extraction: 9.0 GB
#
# This portability script writes only to workspace-local paths so a future user
# with just this repository can repopulate the required model files.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

download_hf_file() {
  repo="$1"
  filename="$2"
  destination="$3"
  mkdir -p "$(dirname "$destination")"
  if [ ! -s "$destination" ]; then
    wget -q -O "$destination" "https://huggingface.co/${repo}/resolve/main/${filename}"
  fi
}

download_qwen25_1p5b() {
  local_dir="data/downloads/Qwen2.5-1.5B-Instruct"
  mkdir -p "$local_dir"
  for f in .gitattributes LICENSE README.md config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json; do
    download_hf_file "Qwen/Qwen2.5-1.5B-Instruct" "$f" "$local_dir/$f"
  done
}

download_qwen25_3b() {
  local_dir="data/downloads/Qwen2.5-3B-Instruct"
  mkdir -p "$local_dir"
  for f in .gitattributes LICENSE README.md config.json generation_config.json merges.txt model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json; do
    download_hf_file "Qwen/Qwen2.5-3B-Instruct" "$f" "$local_dir/$f"
  done
}

download_qwen25_1p5b
download_qwen25_3b

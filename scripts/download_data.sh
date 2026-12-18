#!/usr/bin/env bash
# Download the public benchmarks used by the intent and CIFAR-100 studies into
# data/. MovieLens, DermaMNIST, and Civil Comments are downloaded by
# their trace scripts; the BFCL data ship with the bfcl-eval package.
set -euo pipefail

DATA="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$DATA/cifar100"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

download() {
  if command -v curl >/dev/null; then curl -fsSL "$1" -o "$2"; else wget -q -O "$2" "$1"; fi
}

fetch() {  # url destination [expected-sha256]
  if [ ! -f "$2" ]; then
    echo "downloading $(basename "$2")"
    download "$1" "$2.part"
    mv "$2.part" "$2"
  fi
  if [ -n "${3:-}" ] && [ "$(sha256 "$2")" != "$3" ]; then
    echo "checksum mismatch for $2" >&2; exit 1
  fi
}

# Intent classification: CLINC150, BANKING77, HWU64.
fetch https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json \
  "$DATA/clinc150.json" 36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0
fetch https://raw.githubusercontent.com/clinc/oos-eval/master/data/domains.json \
  "$DATA/clinc_domains.json" b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a
fetch https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv \
  "$DATA/banking_train.csv" b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b
fetch https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv \
  "$DATA/banking_test.csv" d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d
fetch https://raw.githubusercontent.com/xliuhw/NLU-Evaluation-Data/master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv \
  "$DATA/hwu_raw.csv" 5f6dbf6d38fc111217924945ac59c554e0b926d5aa836ecdd0d089d2ca48e1d9

# CIFAR-100, official binary release (168 MB).
fetch https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz \
  "$DATA/cifar100/cifar-100-binary.tar.gz"

echo "data ready in $DATA"

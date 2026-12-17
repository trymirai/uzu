#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="$PROJECT_DIR/deps/tensorfold"

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "TensorFold benchmarks require macOS on Apple Silicon" >&2
    exit 1
fi

source "$PROJECT_DIR/../sources.sh"
benchmark_source tensorfold "$SOURCE_DIR"

export ZIG_GLOBAL_CACHE_DIR="$PROJECT_DIR/.zig-cache/global"
(cd "$SOURCE_DIR" && zig build native -Doptimize=ReleaseFast) >&2

# Qwen4's tokenizer and chat template are distributed in the upstream release.
archive="$SOURCE_DIR/zig-out/qwen4-tokenizer.tar.gz"
read -r url sha256 < <(python3 - "$PROJECT_DIR/qwen4-tokenizer.json" <<'PY'
import json, sys
with open(sys.argv[1]) as file:
    pin = json.load(file)
print(pin["url"], pin["sha256"])
PY
)
if ! echo "$sha256  $archive" | shasum -a 256 -c --status 2>/dev/null; then
    curl -fLsS "$url" -o "$archive"
    echo "$sha256  $archive" | shasum -a 256 -c >&2
fi
tar -xf "$archive" -C "$SOURCE_DIR/zig-out/native" --strip-components=1 \
    "$(basename "$url" .tar.gz)/share/tensorfold/tokenizers"

# The shared environment of the adapter that runs the engine.
uv sync --no-active --project "$PROJECT_DIR/.." >&2

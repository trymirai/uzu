#!/bin/zsh
# Checks every proof and that it is about the code of this checkout.
#   check.sh           proofs, golden vectors, compiled Metal kernels, and the GPU and Rust tests against the model
#   check.sh --rust    also the proofs about the translated Rust; needs `charon` and `aeneas` in PATH, see README.md
set -euo pipefail
here=${0:A:h}
root=${here:h}
step() { print -P "\n%B== $1%b" }
command -v lake > /dev/null || { print -u2 "lake not found: install elan, see formal/README.md"; exit 1 }

cd "$here"
step "Proofs"
lake build
lake env lean Audit.lean

step "Golden vectors"
lake exe vectors | diff - vectors.txt
lake exe airvectors | diff - air_vectors.txt

step "The Lean kernels are what the Metal compiler emits"
metal=$(cd "$root" && cargo build --release -p uzu-engine --message-format=json | python3 -c '
import json, sys
for message in map(json.loads, sys.stdin):
    if message["reason"] == "build-script-executed" and "uzu-engine" in message["package_id"]:
        print(message["out_dir"] + "/metal")')
python3 UzuAir/extract.py "$metal" --check

step "Every projection kernel writes only inside its own columns"
python3 UzuAir/Footprint/footprint.py "$metal"
lake build Certificates

step "Kernels run in Lean against the golden vectors"
lake exe aircheck < vectors.txt

step "Engine and GPU against the model"
(cd "$root" && cargo test -p uzu-engine -p uzu --lib _matches_)

if [[ ${1:-} == --rust ]]; then
  step "Proofs about the translated Rust"
  cd "$here/engine"
  ./extract.sh --check
  lake exe cache get
  lake build
  lake env lean Audit.lean
fi
step "All checks passed"

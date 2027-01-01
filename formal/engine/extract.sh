#!/bin/zsh
# Translates the engine's Rust to Lean: writes Types.lean and Funs.lean in UzuEngine/ and its subfolders.
#   extract.sh           regenerate the files
#   extract.sh --check   fail if the committed files differ from what the current Rust gives
# Needs `charon` and `aeneas` in PATH, built from the revision in lakefile.toml. The crate is translated in a copy
# without rust-toolchain.toml, because Charon brings its own nightly.
set -euo pipefail
here=${0:A:h}
root=${here:h:h}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

git -C "$root" ls-files -z | (cd "$root" && xargs -0 ls -d 2>/dev/null) | rsync -a --files-from=- "$root/" "$work/uzu/"
rm -f "$work"/uzu/rust-toolchain*

state=uzu_engine::encodable_block::mixer::attention::state
matmul=uzu_engine::backends::metal::kernel::matmul
(
  cd "$work/uzu/crates/uzu-engine"
  CARGO_TARGET_DIR=${CHARON_TARGET_DIR:-$work/target} charon cargo --preset=aeneas \
    --start-from "${state}::_::new" \
    --start-from "${state}::_::accept" \
    --start-from "${state}::_::ring_params" \
    --start-from "${matmul}::gemm::selection::_::select_split_k" \
    --start-from "${matmul}::has_affine_kernels" \
    --start-from uzu_engine::trie::accepted_rows::accepted_rows \
    --start-from uzu_engine::engine::language_model::stream::stream::plan_ngram_prefill_chunks \
    --dest-file "$work/uzu_engine.llbc"
)
# Inside the whole crate Charon leaves array indexing in a form Aeneas rejects, so the allocator's bookkeeping, which
# needs only the standard library, is compiled alone from the same files.
block=$work/uzu/crates/uzu-engine/src/backends/common/allocator/block
cat > "$work/allocator.rs" <<END
#![crate_type = "lib"]
#![allow(dead_code)]
pub mod backends { pub mod common { pub mod allocator { pub mod block {
    #[path = "$block/region.rs"]
    pub mod region;
    #[path = "$block/state.rs"]
    pub mod state;
} } } }
END
cat > "$work/sampling.rs" <<END
#![crate_type = "lib"]
#[path = "$work/uzu/crates/legacy/uzu/src/engine/bridge/sampling_limits.rs"]
pub mod sampling_limits;
END
(
  cd "$work"
  charon rustc --preset=aeneas --dest-file allocator.llbc -- --edition 2024 --crate-name uzu_engine allocator.rs
  charon rustc --preset=aeneas --dest-file sampling.llbc -- --edition 2024 --crate-name uzu sampling.rs
  aeneas -backend lean -split-files -namespace UzuEngine -subdir UzuEngine uzu_engine.llbc -dest out
  aeneas -backend lean -split-files -namespace UzuEngine.Allocator -subdir UzuEngine/Allocator allocator.llbc -dest out
  aeneas -backend lean -split-files -namespace UzuEngine.Sampling -subdir UzuEngine/Sampling sampling.llbc -dest out
)

sed -i '' "s#'[^']*/uzu/crates/#'crates/#" "$work"/out/UzuEngine/{Allocator,Sampling}/*.lean

# The *External.lean files are written by hand; Aeneas only gives templates for them.
for file in {,Allocator/,Sampling/}{Types,Funs}; do
  if [[ ${1:-} == --check ]]; then
    # Line numbers in the comments move with unrelated edits.
    diff -u -I "^ *Source: '" "$here/UzuEngine/$file.lean" "$work/out/UzuEngine/$file.lean"
  else
    mkdir -p "$here/UzuEngine/${file:h}"
    cp "$work/out/UzuEngine/$file.lean" "$here/UzuEngine/$file.lean"
  fi
done

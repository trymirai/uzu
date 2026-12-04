#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${APP_DIR}/Generated"
LIB_DIR="${OUT_DIR}/lib"
mkdir -p "${OUT_DIR}" "${LIB_DIR}"

PROFILE="debug"
CARGO_PROFILE_ARGS=()
if [ "${CONFIGURATION:-Debug}" = "Release" ]; then
  PROFILE="release"
  CARGO_PROFILE_ARGS=(--release)
fi

case "${PLATFORM_NAME:-macosx}" in
  iphoneos)
    TARGET="aarch64-apple-ios"
    FEATURES="metal,cpu"
    ;;
  iphonesimulator)
    TARGET="aarch64-apple-ios-sim"
    FEATURES="metal,cpu"
    ;;
  *)
    TARGET="aarch64-apple-darwin"
    FEATURES="metal,cpu"
    ;;
esac

export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-26.4}"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-26.4}"

cd "${ROOT_DIR}"
cargo build "${CARGO_PROFILE_ARGS[@]}" -p uzu-app-ffi --target "${TARGET}" --no-default-features --features "${FEATURES}"

STATIC_LIB="${ROOT_DIR}/target/${TARGET}/${PROFILE}/libuzu_app_ffi.a"
cp "${STATIC_LIB}" "${LIB_DIR}/libuzu_app_ffi.a"

# Generate Swift UniFFI bindings from the compiled static/cdylib library artifact.
cargo build "${CARGO_PROFILE_ARGS[@]}" -p uzu-app-ffi --target aarch64-apple-darwin --no-default-features --features "${FEATURES}"
HOST_DYLIB="${ROOT_DIR}/target/aarch64-apple-darwin/${PROFILE}/libuzu_app_ffi.dylib"
cargo run -p uzu-app-ffi --features bindgen-cli --bin uniffi-bindgen -- swift "${HOST_DYLIB}" "${OUT_DIR}"

cat > "${OUT_DIR}/module.modulemap" <<'EOF'
module uzu_app_ffiFFI {
    header "uzu_app_ffiFFI.h"
    export *
}
EOF

echo "Prepared uzu-app-ffi (${TARGET}, ${PROFILE}) into ${OUT_DIR}"

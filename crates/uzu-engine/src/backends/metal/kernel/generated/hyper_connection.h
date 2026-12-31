// Auto-generated from gpu_types/hyper_connection - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::hyper_connection {
static constant constexpr uint32_t HYPER_CONNECTION_STREAMS = 2;

// Router outputs per row: a read and a write weight per stream, then the row-major stream mixing matrix.
static constant constexpr uint32_t HYPER_CONNECTION_ROUTES = 8;
} // namespace uzu::hyper_connection

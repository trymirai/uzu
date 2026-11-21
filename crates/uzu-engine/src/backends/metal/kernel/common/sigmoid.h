#pragma once

#include <metal_stdlib>

#include "defines.h"

METAL_FUNC float sigmoid(const float x) { return 1.0f / (1.0f + metal::exp(-x)); }

METAL_FUNC float sigmoid_gate(const float value, const float gate) { return value * sigmoid(gate); }

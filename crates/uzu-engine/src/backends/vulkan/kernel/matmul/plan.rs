use crate::{
    backends::{
        common::{
            gpu_types::quantization_method::QuantizationMethod,
            kernel::{
                ActivationQuantization,
                activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
                matmul::{
                    ActivationFormat, AffineFormat, Int8CodeLayout, MatmulShape, OpenTrellisLayout, QuantParamsLayout,
                    TrellisLayout, WeightFormat,
                },
            },
        },
        vulkan::{
            VkDeviceCapabilities, VkPhysicalDevice,
            gpu_types::gemm::{GEMV_INPUT_ROW_TILE, GemmBLayout, GemmTiling, INT8_FOLD_ENTRIES},
        },
    },
    data_type::DataType,
};

const FP_K_BLOCK: u32 = 128;
const DEFAULT_RESULTS_PER_SIMDGROUP: u32 = 4;
const DEFAULT_NUM_SIMDGROUPS: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VkGemvTile {
    pub input_aligned: bool,
    pub full_tile: bool,
    pub num_simdgroups: u32,
    pub results_per_simdgroup: u32,
    pub input_row_tile: u32,
    pub group_lanes: u32,
}

impl VkGemvTile {
    const fn new(
        num_simdgroups: u32,
        results_per_simdgroup: u32,
        group_lanes: u32,
    ) -> Self {
        Self {
            input_aligned: false,
            full_tile: false,
            num_simdgroups,
            results_per_simdgroup,
            input_row_tile: 1,
            group_lanes,
        }
    }

    pub const fn output_row_tile(self) -> u32 {
        self.num_simdgroups * self.results_per_simdgroup
    }

    pub fn dense(
        m: u32,
        n: u32,
        k: u32,
        bf16_io: bool,
        gathered: bool,
    ) -> Self {
        let mut selected = Self::new(DEFAULT_NUM_SIMDGROUPS, DEFAULT_RESULTS_PER_SIMDGROUP, 1);
        if bf16_io && !gathered && (2..=4).contains(&m) {
            selected.input_row_tile = m.next_power_of_two();
        }
        selected.input_aligned = k.is_multiple_of(FP_K_BLOCK);
        selected.full_tile = n.is_multiple_of(selected.output_row_tile());
        selected
    }

    pub fn quantized(
        shape: &MatmulShape,
        q: AffineFormat,
        b_layout: GemmBLayout,
        bf16_io: bool,
    ) -> Self {
        let MatmulShape {
            m,
            n,
            k,
            gathered,
            ..
        } = *shape;
        let bits = q.bits;
        let group = q.group_size;
        let lane_run = match bits {
            2 => 32,
            4 => 16,
            _ => 8,
        };
        let lanes = matches!(group, 16 | 32 | 64 | 128)
            && group.is_multiple_of(lane_run)
            && k.is_multiple_of(8 / bits)
            && (!gathered || (m <= 8 && n >= DEFAULT_RESULTS_PER_SIMDGROUP));
        let mut tile = if !lanes {
            Self::new(8, 1, 1)
        } else if bf16_io
            && m == 1
            && b_layout == GemmBLayout::Tiled
            && !gathered
            && (group / 2).is_multiple_of(lane_run)
        {
            Self::new(4, 2, 2)
        } else {
            let mut tile = Self::new(DEFAULT_NUM_SIMDGROUPS, DEFAULT_RESULTS_PER_SIMDGROUP, group / lane_run);
            if bf16_io && !gathered && (2..=GEMV_INPUT_ROW_TILE).contains(&m) {
                // The kernel compiles power-of-two input tiles only; the shader clamps out-of-range rows.
                tile.input_row_tile = m.next_power_of_two();
                tile.results_per_simdgroup = (16 / tile.input_row_tile).min(4);
            }
            tile
        };
        tile.input_aligned = lanes && k.is_multiple_of(group);
        tile.full_tile = lanes && n.is_multiple_of(tile.output_row_tile());
        tile
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VkMatmulPlan {
    Gemv(VkGemvTile),
    GemvInt8 {
        rows: u32,
        input_rows: u32,
    },
    GemvInt8Qcom {
        input_rows: u32,
    },
    GemvFp16Qcom {
        input_rows: u32,
    },
    GemmInt8 {
        element_fold: bool,
        row_block: u32,
        simdgroups: u32,
        stage_depth: u32,
        prefetch: u32,
        splits: u32,
        k_slices: u32,
    },
    GemmInt8Qcom {
        row_block: u32,
        subgroups: u32,
        splits: u32,
    },
    GemmFpQcom {
        row_block: u32,
        subgroups: u32,
        splits: u32,
    },
    GemmTensor(GemmTiling),
    Gemm(GemmTiling),
}

impl VkMatmulPlan {
    pub fn baseline(
        shape: &MatmulShape,
        b_layout: GemmBLayout,
        data_types: [DataType; 3],
        device: &VkPhysicalDevice,
    ) -> Self {
        let MatmulShape {
            m,
            n,
            k,
            ..
        } = *shape;
        let [weights, input, output] = data_types;
        let capabilities = device.capabilities;
        let units = device.gpu_core_count;
        let max_shared = device.limits.max_shared_memory_size;
        let qcom_gemv_int8 =
            capabilities.contains(VkDeviceCapabilities::QCOM_COOPMAT_INT8 | VkDeviceCapabilities::SIGNED_DOT_PRODUCT);
        if shape.a == ActivationFormat::Bf16
            && m <= 8
            && Self::a8_quantization(shape, data_types, capabilities).is_some()
        {
            if shape.gathered && qcom_gemv_int8 {
                return Self::GemvInt8Qcom {
                    input_rows: 1,
                };
            }
            if capabilities.contains(VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT) {
                return Self::gemv_int8(m, shape.gathered, device.limits.subgroup_size);
            }
        }
        if shape.a == ActivationFormat::Bf16 {
            let affine = match shape.b {
                WeightFormat::FullPrecision => None,
                WeightFormat::Affine(q) => Some(q),
                WeightFormat::Trellis(TrellisLayout::TailBiting(_)) => {
                    return if m <= 8 {
                        Self::Gemv(VkGemvTile::new(8, 1, 1))
                    } else {
                        Self::Gemm(scalar_tiling(m, n, k, None, units))
                    };
                },
                WeightFormat::Trellis(TrellisLayout::Open(_)) => {
                    unreachable!("open trellises require prepared input")
                },
            };
            // 2-bit codes have no bf16 GEMM: with bf16 activations every batch runs on the GEMV.
            let gemm_rows = b_layout == GemmBLayout::RowMajor
                && affine.is_none_or(|q| {
                    q.bits != 2 && (q.bits != 4 || k.is_multiple_of(2)) && q.group_size.is_multiple_of(16)
                });
            let qcom_fp_dense = affine.is_none()
                && capabilities.contains(VkDeviceCapabilities::QCOM_COOPMAT_FP)
                && [weights, input, output] == [DataType::BF16; 3];
            if qcom_fp_dense
                && (b_layout == GemmBLayout::Tiled64
                    || (!shape.gathered && (m > 4 || (k.is_multiple_of(16) && n >= 64))))
            {
                if shape.gathered || m <= 4 {
                    return Self::GemvFp16Qcom {
                        input_rows: if shape.gathered {
                            1
                        } else {
                            m.next_power_of_two().min(4)
                        },
                    };
                }
                let row_block = if m <= 16 {
                    16
                } else if m <= 32 {
                    32
                } else {
                    64
                };
                let subgroups = qcom_subgroups(n);
                let tiles = n.div_ceil(64 * subgroups) * m.div_ceil(row_block);
                return Self::GemmFpQcom {
                    row_block,
                    subgroups,
                    splits: qcom_splits(tiles, k, 64),
                };
            }
            return if shape.gathered || m <= 8 || !gemm_rows {
                Self::Gemv(if let Some(q) = affine {
                    VkGemvTile::quantized(shape, q, b_layout, input == DataType::BF16 && output == input)
                } else {
                    VkGemvTile::dense(m, n, k, input == DataType::BF16 && output == input, shape.gathered)
                })
            } else if capabilities.contains(VkDeviceCapabilities::SUBGROUP_SIZE_32)
                && capabilities
                    .intersects(VkDeviceCapabilities::BF16_TENSOR_CORES | VkDeviceCapabilities::FP16_TENSOR_CORES)
                && [input, weights] == [DataType::BF16; 2]
                && let Some(tiling) = tensor_tiling(m, n, units, max_shared)
            {
                Self::GemmTensor(tiling)
            } else {
                Self::Gemm(scalar_tiling(m, n, k, affine.map(|q| q.group_size), units))
            };
        }
        if capabilities.contains(VkDeviceCapabilities::QCOM_COOPMAT_INT8)
            && (shape.is_open_trellis() || k.is_multiple_of(ACTIVATION_SCALE_GROUP_SIZE))
        {
            if shape.gathered || m <= 2 {
                if qcom_gemv_int8 {
                    return Self::GemvInt8Qcom {
                        input_rows: if shape.gathered {
                            1
                        } else {
                            m
                        },
                    };
                }
                return Self::gemv_int8(m, shape.gathered, device.limits.subgroup_size);
            }
            let row_block = if m <= 16 {
                16
            } else {
                32
            };
            let subgroups = qcom_subgroups(n);
            let tiles = n.div_ceil(64 * subgroups) * m.div_ceil(row_block);
            let step = if shape.is_open_trellis() {
                32
            } else {
                ACTIVATION_SCALE_GROUP_SIZE
            };
            return Self::GemmInt8Qcom {
                row_block,
                subgroups,
                splits: qcom_splits(tiles * subgroups, k, step),
            };
        }
        let element_fold = capabilities.contains(VkDeviceCapabilities::INT8_ELEMENT_FOLD);
        // The GEMV's int8 dot products, not DRAM, bound it from 2 rows; only the element-fold GEMM is faster there.
        let gemv_rows = if element_fold {
            1
        } else {
            8
        };
        if m <= gemv_rows
            || shape.gathered
            || !int8_gemm(capabilities)
            || !k.is_multiple_of(ACTIVATION_SCALE_GROUP_SIZE)
        {
            return Self::gemv_int8(m, shape.gathered, device.limits.subgroup_size);
        }
        let core = |row_block: u32, stage_depth: u32, prefetch: u32, splits: u32, k_slices: u32| Self::GemmInt8 {
            element_fold,
            row_block,
            simdgroups: if row_block == 64 || (row_block == 32 && element_fold) {
                8
            } else {
                4
            },
            stage_depth,
            prefetch,
            splits,
            k_slices,
        };
        let row_block = match m {
            0..=16 => 16,
            17..=32 => 32,
            _ if core(64, 64, 1, 1, 1).int8_shared_bytes(shape) <= max_shared => 64,
            _ => 32,
        };
        let tiles = n.div_ceil(64) * m.div_ceil(row_block);
        let deep_residency = if row_block == 64 {
            2
        } else {
            3
        };
        let w4 = matches!(shape.b, WeightFormat::Affine(q) if q.bits == 4);
        let deep = element_fold
            && (row_block != 64 || w4)
            && core(row_block, 128, 1, 1, 1).int8_shared_bytes(shape) <= max_shared
            && units.is_some_and(|units| tiles <= deep_residency * units);
        let stage_depth = if deep {
            128
        } else {
            64
        };
        let residency = if deep {
            deep_residency
        } else {
            5
        };
        let ring = deep && w4 && row_block <= 32;
        if ring && units.is_some_and(|units| tiles <= units) {
            let sliced = core(16, 64, 4, 1, 4);
            if row_block == 16 && k.is_multiple_of(512) && sliced.int8_shared_bytes(shape) <= max_shared {
                return sliced;
            }
            if k.is_multiple_of(256) {
                return core(row_block, stage_depth, 4, 2, 1);
            }
        }
        let prefetch = if ring && row_block == 16 && !matches!(shape.b, WeightFormat::Affine(q) if q.group_size == 32) {
            4
        } else {
            1
        };
        core(row_block, stage_depth, prefetch, units.map_or(1, |units| int8_splits(tiles, k, residency, units)), 1)
    }

    pub fn check(
        &self,
        shape: &MatmulShape,
        b_layout: GemmBLayout,
        data_types: [DataType; 3],
        device: &VkPhysicalDevice,
    ) -> Result<(), &'static str> {
        let [weights, input, output] = data_types;
        let MatmulShape {
            m,
            n,
            k,
            ..
        } = *shape;
        let limits = &device.limits;
        let require = |met: bool, reason: &'static str| met.then_some(()).ok_or(reason);
        require(m > 0 && n > 0 && k > 0, "matmul dimensions must be positive")?;
        if let WeightFormat::Affine(q) = shape.b {
            require(matches!(q.bits, 2 | 4 | 8), "quantized B has 2-, 4- or 8-bit codes")?;
            require(
                q.bits != 2
                    || (q.method == QuantizationMethod::ScaleBias
                        && !q.signed_codes
                        && (matches!(self, Self::Gemv(_)) || self.is_a8())),
                "2-bit codes are unsigned ScaleBias weights on the GEMV and the A8 kernels",
            )?;
        }
        require(
            shape.b_transpose && shape.b_leading_dimension.is_none(),
            "B is transposed, without a leading dimension",
        )?;
        let gemm = matches!(self, Self::GemmTensor(_) | Self::Gemm(_));
        let a8 = self.is_a8();
        require(
            shape.is_open_trellis() == (shape.a == ActivationFormat::OpenTrellis),
            "open trellis weights and Kronecker-prepared input must be used together",
        )?;
        require(!shape.is_open_trellis() || a8, "open trellis weights require int8 kernels")?;
        require(
            !a8 || shape.is_open_trellis()
                || Self::a8_quantization(shape, data_types, device.capabilities).is_some_and(|quantization| {
                    [ActivationFormat::Bf16, ActivationFormat::Int8(quantization)].contains(&shape.a)
                }),
            "A8 takes U2 ScaleBias groups of 128, U4, or U8 symmetric, groups of 32 to 128 over whole 128-value K blocks, with A quantized to match",
        )?;
        require(
            match b_layout {
                GemmBLayout::RowMajor => true,
                GemmBLayout::Tiled => {
                    !gemm
                        && !matches!(self, Self::GemvFp16Qcom { .. } | Self::GemmFpQcom { .. })
                        && shape.is_affine()
                        && k.is_multiple_of(128)
                },
                GemmBLayout::Tiled64 => {
                    (!gemm && shape.is_affine() && k.is_multiple_of(128))
                        || (matches!(self, Self::GemvFp16Qcom { .. } | Self::GemmFpQcom { .. })
                            && matches!(shape.b, WeightFormat::FullPrecision)
                            && [weights, input, output] == [DataType::BF16; 3]
                            && k.is_multiple_of(16))
                },
            },
            "tiled B is whole tiles of quantized codes or dense FP16 weights for the kernels that read it",
        )?;
        let shared = match *self {
            Self::GemmInt8 {
                ..
            } => self.int8_shared_bytes(shape),
            Self::GemmTensor(tiling) => 16 * tiling.tensor_staging(),
            Self::Gemm(tiling) => {
                let bytes = |left: bool, size: u32| tiling.scalar_staging(left, size) * size;
                bytes(true, input.size_in_bytes() as u32) + bytes(false, weights.size_in_bytes() as u32)
            },
            _ => 0,
        };
        require(shared <= limits.max_shared_memory_size, "the staging exceeds the device's shared memory")
    }

    pub fn is_a8(&self) -> bool {
        matches!(
            self,
            Self::GemvInt8 { .. } | Self::GemvInt8Qcom { .. } | Self::GemmInt8 { .. } | Self::GemmInt8Qcom { .. }
        )
    }

    pub fn splits(&self) -> u32 {
        match *self {
            Self::GemmInt8 {
                splits,
                ..
            }
            | Self::GemmInt8Qcom {
                splits,
                ..
            }
            | Self::GemmFpQcom {
                splits,
                ..
            } => splits,
            _ => 1,
        }
    }

    /// The formats the kernels decode: 4-wide states with 1 to 16 transition bits, or 2-wide with 1 to 7. Restart
    /// blocks must be whole 8-column (4-wide) or 16-column (2-wide) windows.
    pub fn decodes_open_trellis(format: OpenTrellisLayout) -> bool {
        let restarts_align = format.restart_columns.is_none_or(|columns| columns > 0 && columns % 8 == 0);
        restarts_align
            && match format.vector_width {
                4 => (1..=16).contains(&format.transition_bits),
                2 => (1..=7).contains(&format.transition_bits) && format.restart_columns.is_none_or(|c| c % 16 == 0),
                _ => false,
            }
    }

    pub fn fuses_output_rht(
        &self,
        gathered: bool,
    ) -> bool {
        if gathered {
            return false;
        }
        match *self {
            Self::GemmInt8 {
                ..
            }
            | Self::GemmInt8Qcom {
                ..
            }
            | Self::GemvInt8Qcom {
                ..
            } => true,
            Self::GemvInt8 {
                rows,
                input_rows,
            } => input_rows == 1 && rows >= 4,
            _ => false,
        }
    }

    pub fn int8_shared_words(&self) -> u32 {
        match *self {
            Self::GemmInt8 {
                element_fold,
                row_block,
                stage_depth,
                k_slices,
                ..
            } => match element_fold {
                true => k_slices * 2 * (row_block + int8_block_n(k_slices)) * (stage_depth / 16 + 1),
                false => 2 * (row_block + 64) * 5 + 4 * 64 * (row_block / 16),
            },
            _ => 0,
        }
    }

    fn int8_shared_bytes(
        &self,
        shape: &MatmulShape,
    ) -> u32 {
        let group32 = matches!(shape.b, WeightFormat::Affine(q) if q.group_size == 32);
        let parts = match *self {
            Self::GemmInt8 {
                element_fold: false,
                ..
            } => 0,
            Self::GemmInt8 {
                k_slices,
                ..
            } if k_slices > 1 => k_slices * (1 + u32::from(group32)),
            Self::GemmInt8 {
                stage_depth: 128,
                ..
            } if group32 => 4,
            _ => 2,
        };
        16 * self.int8_shared_words() + 4 * 2 * INT8_FOLD_ENTRIES * 2 * parts
    }

    pub fn a8_quantization(
        shape: &MatmulShape,
        [_, input, output]: [DataType; 3],
        capabilities: VkDeviceCapabilities,
    ) -> Option<ActivationQuantization> {
        let WeightFormat::Affine(q) = shape.b else {
            return None;
        };
        let scale_bias = q.method == QuantizationMethod::ScaleBias;
        let scheme = match q.bits {
            2 => scale_bias && q.group_size == 128,
            4 => true,
            8 => q.method == QuantizationMethod::ScaleSymmetric,
            _ => false,
        };
        if !scheme || !matches!(q.group_size, 32 | 64 | 128) || !shape.k.is_multiple_of(ACTIVATION_SCALE_GROUP_SIZE) {
            return None;
        }
        let code_layout = Int8CodeLayout::for_right_bits(q.bits)?;
        let quantization =
            ActivationQuantization::new(ACTIVATION_SCALE_GROUP_SIZE, q.group_size, scale_bias, code_layout)?;
        (input == DataType::BF16
            && output == input
            && match q.params_layout {
                QuantParamsLayout::GroupOutput => true,
                QuantParamsLayout::OutputGroup => capabilities.intersects(
                    VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT
                        | VkDeviceCapabilities::SIGNED_DOT_PRODUCT
                        | VkDeviceCapabilities::INT8_TENSOR_CORES
                        | VkDeviceCapabilities::QCOM_COOPMAT_INT8,
                ),
            }
            && shape.b_transpose
            && shape.b_leading_dimension.is_none())
        .then_some(quantization)
    }

    pub fn a8_rows(
        m: u32,
        capabilities: VkDeviceCapabilities,
    ) -> bool {
        match m {
            0 => false,
            1 => capabilities.intersects(
                VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT
                    | VkDeviceCapabilities::SIGNED_DOT_PRODUCT
                    | VkDeviceCapabilities::QCOM_COOPMAT_INT8,
            ),
            2..=8 => true,
            _ => {
                capabilities.intersects(
                    VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT
                        | VkDeviceCapabilities::SIGNED_DOT_PRODUCT
                        | VkDeviceCapabilities::QCOM_COOPMAT_INT8,
                ) || int8_gemm(capabilities)
            },
        }
    }

    pub fn tiled_layout(
        n: u32,
        capabilities: VkDeviceCapabilities,
    ) -> GemmBLayout {
        if capabilities.contains(VkDeviceCapabilities::QCOM_COOPMAT_INT8) && n.is_multiple_of(64) {
            GemmBLayout::Tiled64
        } else if int8_gemm(capabilities) && n.is_multiple_of(32) {
            GemmBLayout::Tiled
        } else {
            GemmBLayout::RowMajor
        }
    }

    fn gemv_int8(
        m: u32,
        gathered: bool,
        subgroup_size: u32,
    ) -> Self {
        let input_rows = if gathered {
            1
        } else {
            m.min(8)
        };
        // Each lane streams ROWS weight rows at once; batches keep 4 in flight to hide DRAM latency within the
        // non-split reduction's INPUT_ROWS * ROWS <= 32 lanes.
        Self::GemvInt8 {
            rows: if subgroup_size > 64 || input_rows == 1 {
                8
            } else {
                4
            },
            input_rows,
        }
    }
}

// Unsigned-only dot product devices run A8 through the GEMV's udot path at every row count.
fn int8_gemm(capabilities: VkDeviceCapabilities) -> bool {
    capabilities.contains(VkDeviceCapabilities::SUBGROUP_SIZE_32)
        && capabilities.intersects(VkDeviceCapabilities::INT8_TENSOR_CORES)
        && !capabilities.contains(VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT)
}

fn int8_block_n(k_slices: u32) -> u32 {
    if k_slices > 1 {
        32
    } else {
        64
    }
}

fn tensor_tiling(
    m: u32,
    n: u32,
    units: Option<u32>,
    max_shared: u32,
) -> Option<GemmTiling> {
    let candidates: &[GemmTiling] = match m {
        0..=16 => &[GemmTiling::Tile16x64x64Simdgroups1x4x2],
        17..=32 => &[GemmTiling::Tile32x64x64Simdgroups1x4x2, GemmTiling::Tile16x64x64Simdgroups1x4x2],
        33..=64 => &[
            GemmTiling::Tile64x128x32Simdgroups2x4x1,
            GemmTiling::Tile32x64x64Simdgroups1x4x2,
            GemmTiling::Tile16x64x64Simdgroups1x4x2,
        ],
        _ => &[
            GemmTiling::Tile128x128x32Simdgroups2x4x1,
            GemmTiling::Tile64x128x32Simdgroups2x4x1,
            GemmTiling::Tile32x64x64Simdgroups1x4x2,
            GemmTiling::Tile16x64x64Simdgroups1x4x2,
        ],
    };
    let fits = |tiling: &&GemmTiling| 16 * tiling.tensor_staging() <= max_shared;
    let target = units.unwrap_or(0);
    candidates
        .iter()
        .copied()
        .filter(|t| fits(&t))
        .find(|t| m.div_ceil(t.block_m()) * n.div_ceil(t.block_n()) >= target)
        .or_else(|| candidates.iter().copied().rev().find(|t| fits(&t)))
}

fn scalar_tiling(
    m: u32,
    n: u32,
    k: u32,
    group: Option<u32>,
    units: Option<u32>,
) -> GemmTiling {
    const SIMDGROUP_QUANT_SMALL_M_MAX: u32 = 32;
    const SIMDGROUP_QUANT_NARROW_BLOCK_M: u32 = 8;
    const SIMDGROUP_QUANT_LARGE_M_MIN: u32 = 64;
    const SIMDGROUP_QUANT_WIDE_N_MIN: u32 = 6144;
    let fills =
        |tiling: GemmTiling| units.is_none_or(|u| m.div_ceil(tiling.block_m()) * n.div_ceil(tiling.block_n()) >= u);
    let tiling = match group {
        None if 2 * m.max(n) > k => {
            if fills(GemmTiling::Tile64x64x16Simdgroups2x2) {
                GemmTiling::Tile64x64x16Simdgroups2x2
            } else {
                GemmTiling::Tile32x32x32Simdgroups2x2
            }
        },
        None => {
            if fills(GemmTiling::Tile64x32x32Simdgroups2x2) {
                GemmTiling::Tile64x32x32Simdgroups2x2
            } else {
                GemmTiling::Tile32x32x32Simdgroups2x2
            }
        },
        Some(_) if m < SIMDGROUP_QUANT_SMALL_M_MAX => {
            if m.is_multiple_of(SIMDGROUP_QUANT_NARROW_BLOCK_M) {
                GemmTiling::Tile8x32x32Simdgroups1x1
            } else {
                GemmTiling::Tile32x32x32Simdgroups2x2
            }
        },
        Some(_)
            if m >= SIMDGROUP_QUANT_LARGE_M_MIN
                && n >= SIMDGROUP_QUANT_WIDE_N_MIN
                && n.is_multiple_of(64)
                && fills(GemmTiling::Tile64x64x32Simdgroups2x2) =>
        {
            GemmTiling::Tile64x64x32Simdgroups2x2
        },
        Some(_) => GemmTiling::Tile32x32x32Simdgroups2x2,
    };
    match group {
        Some(group) if !group.is_multiple_of(tiling.block_k()) => GemmTiling::Tile64x64x16Simdgroups2x2,
        _ => tiling,
    }
}

fn qcom_subgroups(n: u32) -> u32 {
    if n >= 256 {
        4
    } else if n >= 128 {
        2
    } else {
        1
    }
}

fn qcom_splits(
    tiles: u32,
    k: u32,
    step: u32,
) -> u32 {
    if tiles >= 32 {
        return 1;
    }
    [4, 2]
        .into_iter()
        .find(|&splits| tiles * splits <= 64 && k.is_multiple_of(step * splits) && k / splits >= 1024)
        .unwrap_or(1)
}

fn int8_splits(
    tiles: u32,
    k: u32,
    residency: u32,
    units: u32,
) -> u32 {
    const COLUMNS: u32 = 1536;
    const SHORT_COLUMNS: u32 = 512;
    let fits = |splits: u32| {
        let workgroups = tiles * splits;
        let columns = if workgroups / 2 <= units {
            SHORT_COLUMNS
        } else {
            COLUMNS
        };
        workgroups <= residency * units && k.is_multiple_of(128 * splits) && k / splits >= columns
    };
    [8, 4, 2].into_iter().find(|&splits| fits(splits)).unwrap_or(1)
}

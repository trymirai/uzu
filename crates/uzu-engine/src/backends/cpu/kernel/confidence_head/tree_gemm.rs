use half::bf16;
use uzu_engine_macros::kernel;

/// A dense layer of the tree block: output = bf16(input . weights^T + biases); with PARTITIONS = 2 each half of the
/// inputs is summed separately and rounded to bf16, and the halves and the bias are added in f32 (the Gemm's split-K
/// plan with its bf16 partial buffer).
#[kernel(ConfidenceHeadTreeGemm)]
#[variants(PARTITIONS, 1, 2)]
pub fn confidence_head_tree_gemm<const PARTITIONS: u32>(
    input: *const bf16,
    weights: *const bf16,
    biases: *const bf16,
    output: *mut bf16,
    rows: u32,
    outputs: u32,
    inputs: u32,
) {
    let (rows, outputs, inputs, partitions) = (rows as usize, outputs as usize, inputs as usize, PARTITIONS as usize);
    let partition_k = inputs / partitions;
    for row in 0..rows {
        for unit in 0..outputs {
            let partial = |partition: usize| {
                (partition * partition_k..(partition + 1) * partition_k)
                    .map(|column| unsafe {
                        (*input.add(row * inputs + column)).to_f32() * (*weights.add(unit * inputs + column)).to_f32()
                    })
                    .sum::<f32>()
            };
            let total = if partitions == 1 {
                partial(0)
            } else {
                (0..partitions).fold(0.0f32, |sum, partition| sum + bf16::from_f32(partial(partition)).to_f32())
            };
            unsafe { *output.add(row * outputs + unit) = bf16::from_f32(total + (*biases.add(unit)).to_f32()) };
        }
    }
}

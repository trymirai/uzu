#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationTransformOp {
    InputRht,
    OutputRht,
    Quantize,
    QuantizeWithGroupSums,
    PackHalf,
    PairRows,
}

pub const PAIRED_ROWS_SUM_COLUMNS: u32 = 512;

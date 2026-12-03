import definitions;
import common.workgroup_reduction;
import matmul.gemv.common.tile;

public struct Reduce {
  public static void run<let INPUT_ROWS : uint, let ROWS_PER_LANE : uint>(
    inout float result[INPUT_ROWS][ROWS_PER_LANE]
  ) {
    [unroll]
    for (uint I = 0; I < INPUT_ROWS; I++) {
      [unroll]
      for (uint R = 0; R < ROWS_PER_LANE; R++) {
        result[I][R] = segment_reduce<Sum<float>, GEMV_MAX_SIMDGROUPS * SIMD_SIZE>(result[I][R], SIMD_SIZE);
      }
    }
  }
}

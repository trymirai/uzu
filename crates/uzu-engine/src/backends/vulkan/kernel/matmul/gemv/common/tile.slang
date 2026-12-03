import definitions;
import generated.gemm;

public static const uint GEMV_MAX_INPUT_ROWS = GEMV_INPUT_ROW_TILE;
public static const uint GEMV_MAX_SIMDGROUPS = 8;

public struct GemvTile {
  public uint OUTPUT_ROWS;
  public uint GROUP_LANES;
  public uint GROUPS_PER_STEP;

  public __init(uint output_row_tile, uint group_lanes) {
    OUTPUT_ROWS = output_row_tile;
    GROUP_LANES = group_lanes;
    GROUPS_PER_STEP = SIMD_SIZE / GROUP_LANES;
  }
}

public struct OutputTile {
  public uint reduction_lane;
  public uint input_row;
  public uint tile_row;
  public uint local_row;
  public uint row0;

  public static OutputTile make<let INPUT_ROWS : uint, let ROWS_PER_LANE : uint>(
    GemvTile Tile,
    bool FULL_TILE,
    uint output_tile_idx,
    uint input_tile_idx,
    uint out_vec_size
  ) {
    let invocation = subgroup_invocation();
    let local_row = invocation / SIMD_SIZE * ROWS_PER_LANE;
    let unclamped = output_tile_idx * Tile.OUTPUT_ROWS + local_row;
    let last = out_vec_size > ROWS_PER_LANE ? out_vec_size - ROWS_PER_LANE : 0;
    OutputTile tile;
    tile.reduction_lane = invocation % SIMD_SIZE;
    tile.input_row = input_tile_idx * INPUT_ROWS;
    tile.tile_row = output_tile_idx * Tile.OUTPUT_ROWS;
    tile.local_row = local_row;
    tile.row0 = FULL_TILE ? unclamped : min(unclamped, last);
    return tile;
  }

  public static bool row_in_range(bool FULL_TILE, uint row, uint out_vec_size) {
    return FULL_TILE || row < out_vec_size;
  }
}

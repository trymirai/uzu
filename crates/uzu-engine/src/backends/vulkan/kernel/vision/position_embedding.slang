import definitions;
import generated.vision;
import vision.patch_grid;

[[Variants("T", "bf16")]]
[[Kernel]]
[[Public]]
func VisionPositionEmbedding<T : IStorageFloat>(
    Ptr<T, Access.Read> table,
    Ptr<T, Access.ReadWrite> stream,
    Ptr<BilinearTap, Access.Read> x_taps,
    Ptr<BilinearTap, Access.Read> y_taps,
    uint side,
    uint grid_width,
    uint grid_height,
    uint merge_size,
    uint model_dim,
    uint length,
    [[Specialize]] bool width_height_order,
    [[Axis("length / 4", "256")]] uint output_index,
) {
  // Each thread adds 4 consecutive channels; model_dim must be a multiple of 4
  let first_element = output_index * 4;
  var patch = vision_patch_coordinates(first_element / model_dim, grid_width, merge_size);
  if (width_height_order) {
    let raster_index = patch.y * grid_width + patch.x;
    patch = uint2(raster_index % grid_height, raster_index / grid_height);
  }
  let x_tap = x_taps[patch.x];
  let y_tap = y_taps[patch.y];

  let channel = first_element % model_dim;
  // Accumulated in float, rounded to T once when added to the stream
  float4 embedding = float4(0.0f);
  let vector = (model_dim & 3u) == 0u;
  [unroll]
  for (uint i = 0; i < 4; ++i) {
    let table_row = y_tap.cells[i / 2] * side + x_tap.cells[i % 2];
    let weight = y_tap.weights[i / 2] * x_tap.weights[i % 2];
    let offset = table_row * model_dim + channel;
    let sample = vector ? load_float4_aligned(table, offset) : load_float4(table, offset);
    embedding += sample * weight;
  }
  let current = load_float4_aligned(stream, first_element);
  store_float4_aligned(stream, first_element, current + embedding);
}

public struct ResizeTaps {
  public uint first;
  public uint end;
  public float center;
  public float scale;
  public float weight_sum;
};

float catmull_rom(float x) {
  let a = abs(x);
  var k = 0.0;
  if (a < 1.0) {
    k = 9.0 * (a * a * a) - 15.0 * (a * a) + 6.0;
  } else if (a < 2.0) {
    k = -3.0 * (a * a * a) + 15.0 * (a * a) - 24.0 * a + 12.0;
  }
  return k / 6.0;
}

public ResizeTaps resize_taps(uint target, uint source_size, uint target_size) {
  let ratio = float(source_size) / float(target_size);
  let scale = max(ratio, 1.0);
  let support = 2.0 * scale;
  let input = (float(target) + 0.5) * ratio;

  ResizeTaps taps;
  taps.first = uint(clamp(int(floor(input - support)), 0, int(source_size) - 1));
  taps.end = uint(clamp(int(ceil(input + support)), int(taps.first) + 1, int(source_size)));
  taps.center = input - 0.5;
  taps.scale = scale;
  taps.weight_sum = 0.0;
  for (uint source = taps.first; source < taps.end; ++source) {
    taps.weight_sum += catmull_rom((float(source) - taps.center) / scale);
  }
  return taps;
}

public float resize_weight(ResizeTaps taps, uint source) {
  return catmull_rom((float(source) - taps.center) / taps.scale) / taps.weight_sum;
}

import generated.vision;

public enum ColorChannel : uint8_t {
  Red = 0,
  Green = 1,
  Blue = 2,
  Alpha = 3,
};

public uint pixel_size(PixelLayout pixel_layout) {
  switch (pixel_layout) {
  case PixelLayout.RGB:
    return 3;
  case PixelLayout.RGBA:
    return 4;
  }
  return 0;
}

public uint get_channel(Ptr<uint8_t, Access.Read> pixels, PixelLayout pixel_layout, ColorChannel channel) {
  switch (pixel_layout) {
  case PixelLayout.RGB:
    switch (channel) {
    case ColorChannel.Red:
      return uint(pixels[0]);
    case ColorChannel.Green:
      return uint(pixels[1]);
    case ColorChannel.Blue:
      return uint(pixels[2]);
    case ColorChannel.Alpha:
      return MAX_CHANNEL_VALUE;
    }
  case PixelLayout.RGBA:
    switch (channel) {
    case ColorChannel.Red:
      return uint(pixels[0]);
    case ColorChannel.Green:
      return uint(pixels[1]);
    case ColorChannel.Blue:
      return uint(pixels[2]);
    case ColorChannel.Alpha:
      return uint(pixels[3]);
    }
  }
  return 0;
}

public uint background_alpha(uint x, uint y, AlphaBackground alpha_background) {
  let cell_size = alpha_background.cell_size;
  if (cell_size == 0 || (x / cell_size + y / cell_size) % 2 == 0) {
    return alpha_background.light;
  }
  return alpha_background.dark;
}

public uint blend_alpha(uint color, uint alpha, uint background) {
  return (color * alpha + background * (MAX_CHANNEL_VALUE - alpha) + MAX_CHANNEL_VALUE / 2) / MAX_CHANNEL_VALUE;
}

import generated.vision;

public uint pixel_size(PixelLayout pixel_layout) {
  switch (pixel_layout) {
  case PixelLayout.RGB:
    return 3;
  case PixelLayout.RGBA:
    return 4;
  }
  return 0;
}

public uint8_t get_channel(Ptr<uint8_t, Access.Read> pixels, PixelLayout pixel_layout, ColorChannel channel) {
  switch (pixel_layout) {
  case PixelLayout.RGB:
    switch (channel) {
    case ColorChannel.Red:
      return pixels[0];
    case ColorChannel.Green:
      return pixels[1];
    case ColorChannel.Blue:
      return pixels[2];
    case ColorChannel.Alpha:
      return uint8_t(MAX_CHANNEL_VALUE);
    }
  case PixelLayout.RGBA:
    switch (channel) {
    case ColorChannel.Red:
      return pixels[0];
    case ColorChannel.Green:
      return pixels[1];
    case ColorChannel.Blue:
      return pixels[2];
    case ColorChannel.Alpha:
      return pixels[3];
    }
  }
  return 0;
}

public uint8_t3 background_alpha(uint x, uint y, AlphaBackground alpha_background) {
  let cell_size = alpha_background.cell_size;
  if (cell_size == 0 || (x / cell_size + y / cell_size) % 2 == 0) {
    return uint8_t3(uint3(alpha_background.light[0], alpha_background.light[1], alpha_background.light[2]));
  }
  return uint8_t3(uint3(alpha_background.dark[0], alpha_background.dark[1], alpha_background.dark[2]));
}

public uint8_t3 blend_alpha(uint8_t3 color, uint8_t alpha, uint8_t3 background) {
  // The products don't fit into 8 bits
  let weighted = uint3(color) * uint(alpha) + uint3(background) * (MAX_CHANNEL_VALUE - uint(alpha));
  return uint8_t3((weighted + MAX_CHANNEL_VALUE / 2) / MAX_CHANNEL_VALUE);
}

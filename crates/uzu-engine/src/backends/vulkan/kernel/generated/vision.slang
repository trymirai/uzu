// Color channels of a vision encoder input image (RGB)
static const uint ENCODER_IMAGE_CHANNELS = 3;

static const uint MAX_CHANNEL_VALUE = 255;

struct AlphaBackground {
  uint cell_size;
  uint light;
  uint dark;
};

enum PixelLayout : uint32_t {
  RGB = 0,
  RGBA = 1,
};
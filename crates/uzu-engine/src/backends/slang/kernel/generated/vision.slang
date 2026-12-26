// Color channels of a vision encoder input image (RGB)
static const uint ENCODER_IMAGE_CHANNELS = 3;

static const uint MAX_CHANNEL_VALUE = 255;

struct AlphaBackground {
  uint cell_size;
  uint light[3];
  uint dark[3];
};

struct BilinearTap {
  uint cells[2];
  float weights[2];
};

enum ColorChannel : uint32_t {
  Red = 0,
  Green = 1,
  Blue = 2,
  Alpha = 3,
};

enum PixelLayout : uint32_t {
  RGB = 0,
  RGBA = 1,
};
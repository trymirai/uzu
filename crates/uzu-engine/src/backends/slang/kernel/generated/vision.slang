// Color channels of a vision encoder input image (RGB)
static const uint CHANNELS = 3;

static const float MAX_CHANNEL_VALUE = 255.0;

static const uint SOURCE_CHANNELS = 4;

static const float MAX_CHANNEL_VALUE = 255.0;

struct AlphaBackground {
  uint cell_size;
  uint light;
  uint dark;
};

enum PixelLayout : uint32_t {
  RGBA = 0,
};

implementing definitions;

public struct bf16 : IStorageFloat {
    uint16_t bits;

    public float toFloat() {
        return asfloat(uint(bits) << 16);
    }

    public static bf16 fromFloat(float value) {
        uint x = asuint(value);
        uint round_bit = 0x8000u;
        if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
            return fromStorageBits((x >> 16) | 0x40u);
        } else if ((x & round_bit) != 0 && (x & (3 * round_bit - 1)) != 0) {
            return fromStorageBits((x >> 16) + 1);
        }
        return fromStorageBits(x >> 16);
    }

    public uint storageBits() {
        return uint(bits);
    }

    public static bf16 fromStorageBits(uint bits) {
        bf16 result;
        result.bits = uint16_t(bits);
        return result;
    }
}

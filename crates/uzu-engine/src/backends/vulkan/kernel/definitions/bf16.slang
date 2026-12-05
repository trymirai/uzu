implementing definitions;

public struct bf16 : IStorageFloat {
    uint16_t bits;

#ifdef NATIVE_BF16
    public float toFloat() {
        return float(bit_cast<BFloat16>(bits));
    }

    public static bf16 fromFloat(float value) {
        return fromStorageBits(bit_cast<uint16_t>(BFloat16(value)));
    }
#else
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
#endif

    public uint storageBits() {
        return uint(bits);
    }

    public static bf16 fromStorageBits(uint bits) {
        bf16 result;
        result.bits = uint16_t(bits);
        return result;
    }
}

public uint bf16_word_to_f16(uint word) {
    let lo = half(asfloat(word << 16u)).storageBits();
    let hi = half(asfloat(word & 0xffff0000u)).storageBits();
    return (lo & 0xffffu) | (hi << 16u);
}

public uint4 bf16_word_to_f16(uint4 word) {
    return uint4(
        bf16_word_to_f16(word.x),
        bf16_word_to_f16(word.y),
        bf16_word_to_f16(word.z),
        bf16_word_to_f16(word.w),
    );
}

#pragma once

#define UZU_STR(X) #X
#define UZU_XSTR(X) UZU_STR(X)
#define UZU_CAT(A, B) A##B
#define UZU_XCAT(A, B) UZU_CAT(A, B)
#define UZU_SECOND(A, B, ...) B
#define UZU_XSECOND(...) UZU_SECOND(__VA_ARGS__)

#define UZU_UNROLL_DETAIL_full ~, _Pragma("clang loop unroll(full)")
#define UZU_UNROLL_DETAIL_disable ~, _Pragma("clang loop unroll(disable)")
#define UZU_UNROLL(ARG) UZU_XSECOND(UZU_XCAT(UZU_UNROLL_DETAIL_, ARG), _Pragma(UZU_XSTR(clang loop unroll_count(ARG))))

#define UZU_CONST static constant constexpr

#define METAL_PRAGMA_UNROLL UZU_UNROLL(full)
#define METAL_PRAGMA_NO_UNROLL UZU_UNROLL(disable)

#define METAL_SIMD_SIZE 32

constant constexpr int MTL_GPU_FAMILY_APPLE9 = 1009;
constant constexpr int MTL_GPU_FAMILY_APPLE11 = 1011;

// NOTE: this is equivalent to just:
// `for (TYPE INDEX = PHASE; INDEX < END; INDEX += STRIDE)`
// but compiler is stupid so we have to spell it out for it to realize that loop is constant iters and can be
// unrolled. PHASE has to be less than STRIDE. Only for an END that is specialized: with a runtime END the plain
// loop is faster.
#define SPECIALIZED_STRIDED_FOR(TYPE, INDEX, PHASE, STRIDE, END)                                                       \
  for (TYPE __uzu_specialized_strided_for_##INDEX##_offset = 0;                                                        \
       __uzu_specialized_strided_for_##INDEX##_offset < (END) &&                                                       \
       (__uzu_specialized_strided_for_##INDEX##_offset + (STRIDE) <= (END) ||                                          \
        (PHASE) + __uzu_specialized_strided_for_##INDEX##_offset < (END));                                             \
       __uzu_specialized_strided_for_##INDEX##_offset += (STRIDE))                                                     \
    if (const TYPE INDEX = (PHASE) + __uzu_specialized_strided_for_##INDEX##_offset; false) {                          \
    } else

template <typename T, typename U>
METAL_FUNC T div_ceil(T dividend, U divisor) {
  return (dividend + T(divisor) - T(1)) / T(divisor);
}

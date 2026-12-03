module qcom_coopmat;

import definitions;

using namespace linalg;

public Array<int8_t, 32> qcom_bitcast_u32x8_to_i8x32(Array<uint, 8> words) {
  return spirv_asm {
    OpExtension "SPV_QCOM_cooperative_matrix_conversion";
    OpCapability CooperativeMatrixKHR;
    OpCapability CooperativeMatrixConversionQCOM;
    result:$$Array<int8_t, 32> = OpBitCastArrayQCOM $words;
  };
}

public Array<half, 16> qcom_bitcast_u32x8_to_f16x16(Array<uint, 8> words) {
  return spirv_asm {
    OpExtension "SPV_QCOM_cooperative_matrix_conversion";
    OpCapability CooperativeMatrixKHR;
    OpCapability CooperativeMatrixConversionQCOM;
    result:$$Array<half, 16> = OpBitCastArrayQCOM $words;
  };
}

public CoopMat<T, MemoryScope.Subgroup, R, C, USE> qcom_construct_coopmat<
  T : ICoopElement,
  let R : int,
  let C : int,
  let USE : CoopMatMatrixUse,
  let N : int
>(Array<T, N> values) {
  return spirv_asm {
    OpExtension "SPV_QCOM_cooperative_matrix_conversion";
    OpCapability CooperativeMatrixKHR;
    OpCapability CooperativeMatrixConversionQCOM;
    result:$$CoopMat<T, MemoryScope.Subgroup, R, C, USE> = OpCompositeConstructCoopMatQCOM $values;
  };
}

public Array<T, N> qcom_extract_coopmat<
  T : ICoopElement,
  let R : int,
  let C : int,
  let USE : CoopMatMatrixUse,
  let N : int
>(CoopMat<T, MemoryScope.Subgroup, R, C, USE> mat) {
  return spirv_asm {
    OpExtension "SPV_QCOM_cooperative_matrix_conversion";
    OpCapability CooperativeMatrixKHR;
    OpCapability CooperativeMatrixConversionQCOM;
    result:$$Array<T, N> = OpCompositeExtractCoopMatQCOM $mat;
  };
}

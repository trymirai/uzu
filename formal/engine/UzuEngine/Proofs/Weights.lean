import UzuEngine.Funs
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine
open backends.metal.kernel.matmul backends.common.kernel.matmul.routing
open backends.common.gpu_types.quantization_method (QuantizationMethod)

/-- The weight formats the Metal library has kernels for, written out. `k` is the number of weights in
a row, so `k ≤ group_size` means one group per row. -/
def Compiled (q : AffineFormat) (k : U32) : Prop :=
  match q.method with
  | .ScaleBias =>
    (q.bits.val = 2 ∧ (q.group_size.val = 128 ∨ k.val ≤ q.group_size.val)) ∨
      ((q.bits.val = 4 ∨ q.bits.val = 8) ∧ (q.group_size.val = 32 ∨ q.group_size.val = 64))
  | .ScaleZeroPoint => q.bits.val = 4 ∧ (q.group_size.val = 32 ∨ q.group_size.val = 64)
  | .ScaleSymmetric =>
    (q.bits.val = 4 ∧ q.group_size.val = 64) ∨
      (q.bits.val = 8 ∧ (q.group_size.val = 32 ∨ q.group_size.val = 64))

/-- **The loader's check as written in Rust** accepts exactly the formats of `Compiled`. -/
theorem has_affine_kernels_spec (q : AffineFormat) (k : U32) :
    has_affine_kernels q k ⦃ r => r = true ↔ Compiled q k ⦄ := by
  obtain ⟨bits, group, sc, method, layout⟩ := q
  have val : ∀ b : BitVec UScalarTy.U32.numBits, (UScalar.mk b).val = b.toNat := fun _ => rfl
  unfold has_affine_kernels U2_BLOCK_K Compiled
  cases method <;> simp only [] <;> (repeat' split) <;>
    simp only [WP.spec_ok, UScalar.eq_equiv, UScalar.le_equiv, ge_iff_le, decide_eq_true_eq, val] at * <;>
    first | omega | (simp at *; done) | (simp at *; omega)

/-- The bug this check closed: 2-bit weights in groups of 32 or 64 have no kernel unless the row is a
single group, so the loader must turn them down. -/
theorem two_bit_small_groups_rejected (q : AffineFormat) (k : U32) (hb : q.bits.val = 2)
    (hg : q.group_size.val = 32 ∨ q.group_size.val = 64) (hk : 64 < k.val) :
    has_affine_kernels q k ⦃ r => r = false ⦄ := by
  refine WP.spec_mono (has_affine_kernels_spec q k) ?_
  intro r hr
  cases r with
  | false => rfl
  | true =>
    have := hr.mp rfl
    unfold Compiled at this
    cases hm : q.method <;> simp only [hm] at this <;> omega

end UzuEngine

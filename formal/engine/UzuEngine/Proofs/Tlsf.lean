import UzuEngine.Allocator.Funs
import UzuSpec.Tlsf
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine.Allocator
open backends.common.allocator.block.state

/-- **`free_list_index` as written in Rust** never panics from size 8 up, and equals the model. -/
theorem free_list_index_spec (size : Usize) (h : 8 ≤ size.val) :
    free_list_index size ⦃ r => r.val = UzuSpec.Tlsf.index size.val ⦄ := by
  unfold free_list_index SECOND_LEVEL_COUNT SECOND_LEVEL_INDEX_BITS
  have hm := UzuSpec.Tlsf.mantissa h
  have hlog : 3 ≤ size.val.log2 := (Nat.le_log2 (by omega)).mpr (by omega)
  have hw : size.val < 2 ^ UScalarTy.Usize.numBits := size.hBounds
  have hlt : size.val.log2 < UScalarTy.Usize.numBits := (Nat.log2_lt (by omega)).mpr hw
  have hnb : UScalarTy.Usize.numBits = 32 ∨ UScalarTy.Usize.numBits = 64 := by
    cases System.Platform.numBits_eq <;> simp [*]
  have h32 : size.val.log2 ≤ U32.max := by scalar_tac
  have hil : core.num.Usize.ilog2 size ⦃ r => r.val = size.val.log2 ⦄ := by
    unfold core.num.Usize.ilog2
    rw [ite_eq_right (by omega)]
    have hin : size.val.log2 < 4294967296 :=
      lt_of_lt_of_le hlt (by rcases hnb with e | e <;> rw [e] <;> decide)
    simp [UScalar.tryMk, UScalar.tryMkOpt, hin, Result.ofOption]
  refine WP.spec_bind hil ?_
  intro i2 hv
  have hc : (UScalar.cast .Usize i2).val = size.val.log2 := by
    rw [UScalar.cast_val_eq, hv]
    apply Nat.mod_eq_of_lt
    exact lt_trans hlt Nat.lt_two_pow_self
  simp only [lift, Std.bind_ok]
  step as ⟨sh, hsh⟩
  step as ⟨fl, hfl⟩
  step as ⟨i4, hi4⟩
  step as ⟨i5, hi5⟩
  step as ⟨i6, hi6⟩
  step as ⟨i7, hi7⟩
  have hsize : Usize.size = 2 ^ UScalarTy.Usize.numBits := by simp [Usize.size, Usize.numBits_eq]
  have h16 : 2 ^ 16 ≤ Usize.size := by
    rw [hsize]; exact Nat.pow_le_pow_right (by decide) (by omega)
  have e5 : i5.val = 8 := by rw [hi5]; exact Nat.mod_eq_of_lt (by omega)
  have e7 : i7.val = fl.val * 8 := by
    rw [hi7, Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  have hand : (i4 &&& i6).val = size.val / 2 ^ sh.val % 8 := by
    rw [UScalar.val_and, hi6, e5, hi4, Nat.shiftRight_eq_div_pow]
    exact Nat.and_two_pow_sub_one_eq_mod _ 3
  rw [UScalar.val_or, hand, e7]
  have hsh' : sh.val = size.val.log2 - 3 := by omega
  have hor : ∀ a b : Nat, b < 8 → a * 8 ||| b = a * 8 + b := by
    intro a b hb
    have := Nat.shiftLeft_add_eq_or_of_lt (i := 3) hb a
    rw [Nat.shiftLeft_eq] at this; exact this.symm
  rw [hor _ _ (Nat.mod_lt _ (by decide)), hfl, hsh']; rfl
end UzuEngine.Allocator

import UzuEngine.Sampling.Funs
import UzuSpec.Sampling
/-!
# The integer sampling parameters

What reaches the GPU from the translated conversion functions. The float parameters (`temperature`, `top_p`, `min_p`,
`repetition_penalty`) are checked in Rust only: Aeneas has no model for floats.
-/
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine.Sampling
open sampling_limits UzuSpec.Sampling

/-- `narrow_top_k` never panics, rejects exactly the values below 1, and otherwise gives the model's `saturate`. -/
theorem narrow_top_k_spec (x : I64) :
    narrow_top_k x ⦃ r => match r with | none => x.val < 1 | some k => accepted x.val ∧ k.val = saturate x.val ⦄ := by
  have hx : x.val < 2 ^ 63 := by have := x.hBounds; scalar_tac
  have hm : (UScalar.hcast .I64 core.num.U32.MAX : I64).val = 4294967295 := by
    simp [UScalar.hcast_val_eq, core.num.U32.MAX]; decide
  unfold narrow_top_k
  split
  · simp only [WP.spec_ok]; scalar_tac
  · rename_i h1
    have h1 : 1 ≤ x.val := by scalar_tac
    simp only [lift, Std.bind_ok]
    split
    · rename_i h2
      have h2 : 4294967295 < x.val := by rw [← hm]; exact h2
      simp only [WP.spec_ok]
      refine ⟨⟨h1, hx⟩, ?_⟩
      have : (core.num.U32.MAX : U32).val = 4294967295 := by decide
      rw [this]; unfold saturate; omega
    · rename_i h2
      have h2 : x.val ≤ 4294967295 := by rw [← hm]; exact Int.not_lt.mp h2
      simp only [WP.spec_ok]
      refine ⟨⟨h1, hx⟩, ?_⟩
      have := IScalar.hcast_val_eq .U32 x
      have e : (x.val % 2 ^ UScalarTy.U32.numBits) = x.val := Int.emod_eq_of_lt (by omega) (by simp; omega)
      unfold saturate; omega

/-- **No accepted `top_k` can empty the candidate list.** When the kernel rejects a token, one is above it. -/
theorem narrow_top_k_safe {x : I64} {k : U32} (h : narrow_top_k x = ok (some k)) {above : Nat}
    (hf : topKFails k.val above) : 0 < above := by
  have s := narrow_top_k_spec x
  rw [h] at s
  simp only [WP.spec_ok] at s
  refine topK_safe ?_ hf
  rw [s.2]; exact (saturate_ok s.1).1

/-- `narrow_suffix_length` never panics. What it accepts keeps its value, and the ring of that length with its two
header words still has a `u32` size. -/
theorem narrow_suffix_length_spec (x : I64) :
    narrow_suffix_length x ⦃ r => match r with
      | none => x.val < 1 ∨ 4294967293 < x.val
      | some k => 1 ≤ k.val ∧ (k.val : Int) = x.val ∧ k.val + 2 < 4294967296 ⦄ := by
  have hm : MAX_SUFFIX_REPETITION_LENGTH = ok 4294967293#i64 := by
    unfold MAX_SUFFIX_REPETITION_LENGTH
    simp only [lift, Std.bind_ok]; rfl
  unfold narrow_suffix_length
  split
  · simp only [WP.spec_ok]; scalar_tac
  · rename_i h1
    have h1 : 1 ≤ x.val := by scalar_tac
    rw [hm]; simp only [lift, Std.bind_ok]
    split
    · simp only [WP.spec_ok]; scalar_tac
    · have h2 : x.val ≤ 4294967293 := by scalar_tac
      simp only [WP.spec_ok]
      have := IScalar.hcast_val_eq .U32 x
      have e : (x.val % 2 ^ UScalarTy.U32.numBits) = x.val := Int.emod_eq_of_lt (by omega) (by simp; omega)
      omega

end UzuEngine.Sampling

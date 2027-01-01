import UzuEngine.Funs
import UzuSpec.Partition
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine
open backends.metal.kernel.matmul.gemm.selection UzuSpec.Partition

theorem settle_step (k align x : Nat) (h : 1 < x) :
    settle k align x = if k % (x * align) = 0 then x else settle k align (x - 1) := by
  obtain ⟨y, rfl⟩ : ∃ y, x = y + 2 := ⟨x - 2, by omega⟩
  rw [settle]; rfl

/-- The translated loop computes `settle`, and it neither overflows nor runs forever. -/
theorem largest_even_split_loop_spec (k align s : U32) (hs : 0 < s.val)
    (hm : s.val * align.val ≤ U32.max) :
    largest_even_split_loop k align s ⦃ r => r.val = settle k.val align.val s.val ⦄ := by
  unfold largest_even_split_loop
  apply loop.spec_decr_nat (measure := fun x : U32 => x.val)
    (inv := fun x => 0 < x.val ∧ x.val ≤ s.val ∧ settle k.val align.val x.val = settle k.val align.val s.val)
  · intro x ⟨h0, hle, he⟩
    have hmx : x.val * align.val ≤ U32.max := le_trans (Nat.mul_le_mul_right _ hle) hm
    unfold largest_even_split_loop.body core.num.U32.is_multiple_of
    by_cases h1 : x > 1#u32
    · simp only [h1, ite_true]
      have h1' : 1 < x.val := by scalar_tac
      have hstep := settle_step k.val align.val x.val h1'
      step as ⟨i, hi⟩
      simp only [UScalar.is_multiple_of, hi]
      by_cases hd : k.val % (x.val * align.val) = 0
      · simp [hd] at hstep ⊢; omega
      · simp [hd] at hstep ⊢
        step as ⟨y, hy⟩
        have hyv : y.val = x.val - 1 := by omega
        rw [hyv, ← hstep, he]
        refine ⟨?_, ?_, ?_, ?_⟩ <;> first | rfl | omega
    · simp only [h1, ite_false]
      have h1' : x.val = 1 := by scalar_tac
      simp; rw [← he, h1']; rfl
  · exact ⟨hs, le_refl _, rfl⟩

/-- **`largest_even_split` as written in Rust** neither overflows nor runs forever, and returns the
split the model settles on. -/
theorem largest_even_split_spec (k align s : U32) (hs : 0 < s.val) (hm : s.val * align.val ≤ U32.max) :
    largest_even_split k align s ⦃ r => r.val = settle k.val align.val s.val ⦄ :=
  largest_even_split_loop_spec k align s hs hm

/-- The overflow bound above holds for every argument `select_split_k` passes: it caps the split at
`max (k / align) 1`. -/
theorem split_bound (k align s : U32) (h : s.val ≤ max (k.val / align.val) 1) :
    s.val * align.val ≤ U32.max := by
  have hk : k.val ≤ U32.max := by scalar_tac
  have ha : align.val ≤ U32.max := by scalar_tac
  refine le_trans (Nat.mul_le_mul_right _ h) ?_
  rcases Nat.le_total (k.val / align.val) 1 with h | h
  · simp [Nat.max_eq_right h, ha]
  · rw [Nat.max_eq_left h]; exact le_trans (Nat.div_mul_le_self _ _) hk

end UzuEngine

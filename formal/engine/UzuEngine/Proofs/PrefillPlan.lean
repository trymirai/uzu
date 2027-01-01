import UzuEngine.Funs
import UzuSpec.PrefillPlan
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine
open engine.language_model.stream.stream UzuSpec.PrefillPlan

theorem ramp_congr {B t t' r : Nat} (ht : 0 < t ∧ t ≤ B) (ht' : 0 < t' ∧ t' ≤ B) (h : t = t') :
    ramp B t ht r = ramp B t' ht' r := by subst h; rfl

theorem body_spec (B : Usize) (chunks : alloc.vec.Vec Usize) (r t : Usize)
    (ht : 0 < t.val) (htB : t.val ≤ B.val) (hB : B.val * 11 ≤ Usize.max) (hr : r.val * 11 ≤ Usize.max)
    (hc : chunks.val.length < Usize.max) :
    plan_ngram_prefill_chunks_loop.body B chunks r t ⦃ x =>
      match x with
      | .done y => r.val = 0 ∧ y = chunks
      | .cont (c', r', t') => 0 < r.val ∧
          c'.val.map (·.val) = chunks.val.map (·.val) ++ [take B.val t.val r.val] ∧
          c'.val.length = chunks.val.length + 1 ∧
          r'.val = r.val - take B.val t.val r.val ∧
          t'.val = min (take B.val t.val r.val * 11 / 5) B.val ⦄ := by
  unfold plan_ngram_prefill_chunks_loop.body
  by_cases h0 : r > 0#usize
  · have h0' : 0 < r.val := by scalar_tac
    have tb := take_bounds ht htB h0'
    simp only [h0, ite_true, lift]
    step as ⟨i, hi⟩
    step as ⟨i1, hi1⟩
    have hT : (if r <= t then ok r else do
        let i2 ← t + core.cmp.impls.OrdUsize.min i1 B
        if r <= i2 then
          let i3 ← r * 11#usize
          let i4 ← i3 / 16#usize
          r - core.cmp.impls.OrdUsize.min i4 B
        else
          let i3 ← B * 2#usize
          if r <= i3 then if core.cmp.impls.OrdUsize.min i1 B >= B then r / 2#usize else ok t
          else ok t) ⦃ x => x.val = take B.val t.val r.val ⦄ := by
      unfold take
      simp only [UScalar.le_equiv, ge_iff_le]
      split
      · simp
      · step as ⟨i2, hi2⟩
        have hmin : (core.cmp.impls.OrdUsize.min i1 B).val = min (t.val * 11 / 5) B.val := by simp [hi1, hi]
        rw [hmin] at hi2 ⊢
        rw [← hi2]
        split
        · step as ⟨i3, hi3⟩
          step as ⟨i4, hi4⟩
          step as ⟨y, hy⟩
          simp [hy, hi4, hi3]
        · step as ⟨i3, hi3⟩
          rw [hi3]
          split
          · split
            · step as ⟨y, hy⟩
              simp [*]
            · simp [*]
          · simp [*]
    refine WP.spec_bind hT ?_
    intro tk htk
    step as ⟨c', hc'⟩
    step as ⟨r', hr'⟩
    have : tk.val * 11 ≤ Usize.max := le_trans (Nat.mul_le_mul_right _ (by omega)) hr
    step as ⟨a, ha⟩
    step as ⟨b, hb⟩
    simp [hc', htk, hr', hb, ha, h0']
  · simp only [h0, ite_false]
    have : r.val = 0 := by scalar_tac
    simp [this]

/-- The Rust loop appends `ramp` to what is already in `chunks`. -/
theorem loop_spec (B : Usize) (chunks : alloc.vec.Vec Usize) (r t : Usize)
    (ht : 0 < t.val ∧ t.val ≤ B.val) (hB : B.val * 11 ≤ Usize.max) (hr : r.val * 11 ≤ Usize.max)
    (hc : chunks.val.length + r.val < Usize.max) :
    plan_ngram_prefill_chunks_loop B chunks r t ⦃ y =>
      y.val.map (·.val) = chunks.val.map (·.val) ++ ramp B.val t.val ht r.val ⦄ := by
  unfold plan_ngram_prefill_chunks_loop
  apply loop.spec_decr_nat (measure := fun x : _ × Usize × Usize => x.2.1.val)
    (inv := fun (c, r', t') => r'.val * 11 ≤ Usize.max ∧ c.val.length + r'.val < Usize.max ∧
      ∃ h : 0 < t'.val ∧ t'.val ≤ B.val,
        c.val.map (·.val) ++ ramp B.val t'.val h r'.val = chunks.val.map (·.val) ++ ramp B.val t.val ht r.val)
  · rintro ⟨c, r1, t1⟩ ⟨h1, h2, h3, h4⟩
    have hb := body_spec B c r1 t1 h3.1 h3.2 hB h1 (by omega)
    apply WP.spec_mono hb
    intro x hx
    match x with
    | .done y =>
      obtain ⟨h0, rfl⟩ := hx
      rw [← h4, ramp]; simp [h0]
    | .cont (c', r', t') =>
      obtain ⟨h0, hc', hl, hr', ht'⟩ := hx
      have tb := take_bounds h3.1 h3.2 h0
      refine ⟨⟨by omega, by omega, by omega, ?_⟩, by show r'.val < r1.val; omega⟩
      rw [← h4, hc', List.append_assoc]
      congr 1
      conv => rhs; rw [ramp]
      rw [dite_eq_left h0, hr', List.singleton_append]
      congr 1; exact ramp_congr _ _ ht'
  · exact ⟨hr, hc, ht, rfl⟩

theorem into_vec_val (l : List Usize) (h : l.length ≤ Usize.max) :
    (alloc.slice.Slice.into_vec (Slice.from l h)).val = l := by
  simp [alloc.slice.Slice.into_vec, alloc.vec.Vec.val]

/-- **`plan_ngram_prefill_chunks` as written in Rust** returns the chunks of the model: it does not
overflow, does not panic and terminates. -/
theorem plan_spec (total B : Usize) (hB0 : 0 < B.val) (hB : B.val * 11 ≤ Usize.max)
    (hr : total.val * 11 ≤ Usize.max) :
    plan_ngram_prefill_chunks total B ⦃ y => y.val.map (·.val) = plan total.val B.val hB0 ⦄ := by
  have h16 : 65535 ≤ Usize.max := by scalar_tac
  unfold plan_ngram_prefill_chunks plan plan_ngram_prefill_chunks.MIN_SPLIT
    plan_ngram_prefill_chunks.TWO_CHUNK_MAX plan_ngram_prefill_chunks.FIRST_CHUNK
  simp only [lift, UScalar.le_equiv]
  have e1 : (core.cmp.impls.OrdUsize.min 512#usize B).val = min 512 B.val := by simp
  simp only [Std.bind_ok, e1]
  split
  · simp [Std.Array.to_slice, Array.make, into_vec_val]
  · step as ⟨i1, hi1⟩
    step as ⟨i2, hi2⟩
    step as ⟨i3, hi3⟩
    have e2 : (core.cmp.impls.OrdUsize.min 1600#usize i3).val = min 1600 (B.val + B.val * 2 / 5) := by
      simp [hi3, hi2, hi1]
    rw [e2]
    split
    · step as ⟨i5, hi5⟩
      step as ⟨i6, hi6⟩
      step as ⟨i7, hi7⟩
      simp [Std.Array.to_slice, Array.make, into_vec_val, hi7, hi6, hi5]
    · have e3 : (core.cmp.impls.OrdUsize.min 256#usize B).val = min 256 B.val := by simp
      have := loop_spec B (alloc.vec.Vec.new Usize) total (core.cmp.impls.OrdUsize.min 256#usize B)
        (by omega) hB hr (by simp; omega)
      apply WP.spec_mono this
      intro y hy
      rw [hy]; simp
end UzuEngine

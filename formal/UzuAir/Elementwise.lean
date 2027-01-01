import UzuAir.Wp
import UzuAir.Kernels.TensorAddBias
import UzuAir.Kernels.TensorAddScale
import UzuAir.Kernels.GatedResidualExpand
import UzuAir.Kernels.GatherVocabularyLogits
/-!
# Kernels that compute one number per thread

For every size and every order of the threads: no access outside a buffer, no race, and every output number is the
stated function of the inputs.
-/
namespace UzuAir
open Kernels

namespace TensorAddBias

def args (inPlace t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .ptr 4 0
  | 5 => .vec [t, 0, 0]
  | 9000 => .int inPlace
  | _ => .undef

/-- Output `t` is input `t` plus the bias of its column, for `n` numbers in rows of `c`. -/
theorem correct {size : Nat → Nat} {m : Mem} {inPlace n c : Nat} (hn : n ≤ 2 ^ 32) (hc : 0 < c) (hw : word m 3 0 = c)
    (s0 : inPlace = 0 → 4 * n ≤ size 0) (s1 : 4 * c ≤ size 1) (s2 : 4 * n ≤ size 2) (s3 : 4 ≤ size 3) :
    Good tensorAddBias size (n := n) (fun m' =>
        (∀ t, t < n → word m' 2 t = flt "fadd.32" [word m 1 (t % c), word m (if inPlace = 0 then 0 else 2) t]) ∧
        ∀ b o, (∀ t, t < n → ¬ own 2 (4 * ·) 4 t b o) → m' b o = m b o)
      (fun t => enter tensorAddBias (args inPlace t) 0 6) m := by
  refine Good.slots 2 (4 * ·) 4 (fun t u _ _ h => places 4 t u h)
    ?_ fun ⟨t, ht⟩ => ?_
  · intro t m m' _ h e; exact word_keep h e
  have hm := Nat.mod_lt t hc
  have := word_lt' hw
  by_cases hi : inPlace = 0
  · have := s0 hi
    air [tensorAddBias, args, hi, Bool.toNat_true, Nat.one_ne_zero]
    tidy [hw]
    accesses []
  · air [tensorAddBias, args, hi, Bool.toNat_false]
    tidy [hw]
    accesses []

end TensorAddBias

namespace TensorAddScale

def args (inPlace hasBias t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .ptr 4 0
  | 5 => .ptr 5 0
  | 6 => .vec [t, 0, 0]
  | 9000 => .int inPlace
  | 9001 => .int hasBias
  | _ => .undef

def value (m : Mem) (inPlace hasBias c i : Nat) : Nat :=
  let x := word m (if inPlace = 0 then 0 else 2) i
  flt "fmul.32" [word m 5 0, if hasBias = 0 then x else flt "fadd.32" [word m 1 (i % c), x]]

/-- Every number becomes `(x + bias) * scale`, four to a thread. Rows have a length `c` divisible by 4. -/
theorem correct {size : Nat → Nat} {m : Mem} {inPlace hasBias n c : Nat} (hn : 4 * n ≤ 2 ^ 32) (hc : 0 < c)
    (hc4 : c % 4 = 0) (hw : word m 3 0 = c) (s0 : inPlace = 0 → 4 * (4 * n) ≤ size 0)
    (s1 : hasBias ≠ 0 → 4 * c ≤ size 1) (s2 : 4 * (4 * n) ≤ size 2) (s3 : 4 ≤ size 3) (s5 : 4 ≤ size 5) :
    Good tensorAddScale size (n := n) (fun m' =>
        (∀ t, t < n → ∀ j, j < 4 → word m' 2 (4 * t + j) = value m inPlace hasBias c (4 * t + j)) ∧
        ∀ b o, (∀ t, t < n → ¬ own 2 (16 * ·) 16 t b o) → m' b o = m b o)
      (fun t => enter tensorAddScale (args inPlace hasBias t) 0 7) m := by
  refine Good.slots 2 (16 * ·) 16 (fun t u _ _ h => places 16 t u h)
    ?_ fun ⟨t, ht⟩ => ?_
  · intro t m m' _ h e j hj; exact word_keep (fun o h1 h2 => h o (by omega) (by omega)) (e j hj)
  have hm := Nat.mod_lt (4 * t) hc
  have hm4 : 4 * t % c % 4 = 0 := by rw [Nat.mod_mod_of_dvd _ (Nat.dvd_of_mod_eq_zero hc4)]; omega
  have hj : ∀ j, j < 4 → (4 * t + j) % c = 4 * t % c + j := fun j hj => by
    rw [Nat.add_mod, Nat.mod_eq_of_lt (a := j) (by omega), Nat.mod_eq_of_lt (by omega)]
  have := word_lt' hw
  have four : ∀ P : Nat → Prop, P 0 → P 1 → P 2 → P 3 → ∀ j, j < 4 → P j := by
    intro P h0 h1 h2 h3 j hj
    obtain rfl | rfl | rfl | rfl : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
    all_goals assumption
  have last : ∀ (x : Nat → Nat) (ρ : Nat → Val), (∀ i, x i < 2 ^ 32) → ρ 2 = .ptr 2 0 → ρ 5 = .ptr 5 0 →
      ρ 15 = .int (4 * t) → ρ 46 = .vec [x 0, x 1, x 2, x 3] →
      (∀ j, j < 4 → value m inPlace hasBias c (4 * t + j) = flt "fmul.32" [word m 5 0, x j]) →
      Goes tensorAddScale size (others 2 (16 * ·) 16 t) (own 2 (16 * ·) 16 t)
        (fun m' => ∀ j, j < 4 → word m' 2 (4 * t + j) = value m inPlace hasBias c (4 * t + j))
        (.run ⟨ρ, (tensorAddScale 45).body, (tensorAddScale 45).term, 45⟩) m := by
    intro x ρ _ h2 h5 h15 h46 hv
    air [tensorAddScale, h2, h5, h15, h46]
    tidy []
    accesses []
    refine four _ ?_ ?_ ?_ ?_ <;> rw [hv _ (by omega)] <;> tidy []
  by_cases hi : inPlace = 0
  · have := s0 hi
    subst hi
    air [tensorAddScale, args, Bool.toNat_true, Nat.one_ne_zero]
    tidy [hw, Nat.mul_comm t 4]
    accesses []
    · intro _
      refine last (fun j => word m 0 (4 * t + j)) _ (fun _ => word_lt _ _ _) (by rfl) (by rfl) (by rfl) (by rfl) fun j hj => ?_
      simp_all [value]
    · intro hb
      have hb : hasBias ≠ 0 := by rintro rfl; simp at hb
      have := s1 hb
      air [tensorAddScale, set, args]
      tidy [hw]
      accesses []
      refine last (fun j => flt "fadd.32" [word m 1 ((4 * t) % c + j), word m 0 (4 * t + j)]) _
        (fun _ => flt_lt _ _) (by rfl) (by rfl) (by rfl) (by rfl) fun j hj' => ?_
      simp [value, hb, hj j hj']
  · air [tensorAddScale, args, hi, Bool.toNat_false]
    tidy [hw, Nat.mul_comm t 4]
    accesses []
    · intro _
      refine last (fun j => word m 2 (4 * t + j)) _ (fun _ => word_lt _ _ _) (by rfl) (by rfl) (by rfl) (by rfl) fun j hj => ?_
      simp_all [value]
    · intro hb
      have hb : hasBias ≠ 0 := by rintro rfl; simp at hb
      have := s1 hb
      air [tensorAddScale, set, args]
      tidy [hw]
      accesses []
      refine last (fun j => flt "fadd.32" [word m 1 ((4 * t) % c + j), word m 2 (4 * t + j)]) _
        (fun _ => flt_lt _ _) (by rfl) (by rfl) (by rfl) (by rfl) fun j hj' => ?_
      simp [value, hi, hb, hj j hj']

end TensorAddScale

namespace GatedResidualExpand

def args (dim streams t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .vec [t, 0, 0]
  | 9000 => .int dim
  | 9001 => .int streams
  | _ => .undef

/-- Each of `tokens` rows of `dim` numbers is repeated `streams` times. -/
theorem correct {size : Nat → Nat} {m : Mem} {dim streams tokens : Nat} (hd : 0 < dim) (hs : 0 < streams)
    (hn : tokens * (streams * dim) ≤ 2 ^ 32) (hsd : streams * dim < 2 ^ 32) (s0 : 2 * (tokens * dim) ≤ size 0)
    (s1 : 2 * (tokens * (streams * dim)) ≤ size 1) :
    Good gatedResidualExpand size (n := tokens * (streams * dim)) (fun m' =>
        (∀ t, t < tokens * (streams * dim) → word16 m' 1 t = word16 m 0 (t / (streams * dim) * dim + t % dim)) ∧
        ∀ b o, (∀ t, t < tokens * (streams * dim) → ¬ own 1 (2 * ·) 2 t b o) → m' b o = m b o)
      (fun t => enter gatedResidualExpand (args dim streams t) 0 4) m := by
  refine Good.slots 1 (2 * ·) 2 (fun t u _ _ h => places 2 t u h) ?_ fun ⟨t, ht⟩ => ?_
  · intro t m m' _ h e; exact word16_keep h e
  have hm := Nat.mod_lt t hd
  have hq : t / (streams * dim) < tokens := (Nat.div_lt_iff_lt_mul (Nat.mul_pos hs hd)).2 ht
  have hr : t / (streams * dim) * dim + dim ≤ tokens * dim := by
    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hq
  have hdd : dim ≤ streams * dim := Nat.le_mul_of_pos_left _ hs
  have htd : tokens * dim ≤ tokens * (streams * dim) := Nat.mul_le_mul_left _ hdd
  have hz : streams * dim ≠ 0 := Nat.ne_of_gt (Nat.mul_pos hs hd)
  air [gatedResidualExpand, args]
  tidy []
  accesses []

end GatedResidualExpand

namespace GatherVocabularyLogits

def args (x y : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .ptr 4 0
  | 5 => .ptr 5 0
  | 6 => .vec [x, y, 0]
  | _ => .undef

/-- Output `x` of row `y` is the logit of token `tokens[x]`, with rows `inRow` apart in the input, `outRow` in the
output. -/
theorem correct {size : Nat → Nat} {m : Mem} {count rows inRow outRow vocabulary : Nat} (hi : word m 3 0 = inRow)
    (ho : word m 4 0 = outRow) (hf : count ≤ outRow) (hv : ∀ x, x < count → word m 1 x < vocabulary)
    (hvi : vocabulary ≤ inRow) (b0 : inRow * rows ≤ 2 ^ 32) (b1 : outRow * rows ≤ 2 ^ 32)
    (s0 : 4 * (inRow * rows) ≤ size 0) (s1 : 4 * count ≤ size 1) (s2 : 4 * (outRow * rows) ≤ size 2)
    (s3 : 4 ≤ size 3) (s4 : 4 ≤ size 4) :
    Good gatherVocabularyLogits size (n := count * rows) (fun m' =>
        (∀ t, t < count * rows →
          word m' 2 (outRow * (t / count) + t % count) = word m 0 (inRow * (t / count) + word m 1 (t % count))) ∧
        ∀ b o, (∀ t, t < count * rows → ¬ own 2 (fun t => 4 * (outRow * (t / count) + t % count)) 4 t b o) →
          m' b o = m b o)
      (fun t => enter gatherVocabularyLogits (args (t % count) (t / count)) 0 7) m := by
  have row : ∀ {t}, t < count * rows → t % count < count ∧ t / count < rows := fun {t} ht => by
    have hc : 0 < count := Nat.pos_of_mul_pos_right (Nat.zero_lt_of_lt ht)
    exact ⟨Nat.mod_lt _ hc, Nat.div_lt_of_lt_mul ht⟩
  have next : ∀ a b k, a < b → k * a + k ≤ k * b := fun a b k h => by
    rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ h
  refine Good.slots 2 (fun t => 4 * (outRow * (t / count) + t % count)) 4 ?_ ?_ fun ⟨t, ht⟩ => ?_
  · intro t u ht hu h
    have := row ht
    have := row hu
    rcases Nat.lt_trichotomy (t / count) (u / count) with h' | h' | h'
    · have := next _ _ outRow h'; omega
    · have : t % count ≠ u % count := fun e => h (by rw [← Nat.div_add_mod t count, ← Nat.div_add_mod u count, h', e])
      rw [h']; omega
    · have := next _ _ outRow h'; omega
  · intro t m m' _ h e; exact word_keep h e
  obtain ⟨hx, hy⟩ := row ht
  have h1 := next _ _ inRow hy
  have h2 := next _ _ outRow hy
  have := hv _ hx
  have := word_lt' hi
  have := word_lt' ho
  air [gatherVocabularyLogits, args]
  tidy [hi, ho]
  accesses []

end GatherVocabularyLogits

end UzuAir

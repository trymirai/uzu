import UzuAir.Wp
import UzuAir.Kernels.LogitTransform
import UzuAir.Kernels.MapTokenIds
import UzuAir.Kernels.PoolingMean
import UzuAir.Kernels.ShortConvPack
/-!
# More kernels that compute one number per thread

As in `Elementwise`: for every size and every order of the threads, no access outside a buffer, no race, and every
output number is the stated function of the inputs.
-/
namespace UzuAir
open Kernels

namespace MapTokenIds

def args (t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .ptr 4 0
  | 5 => .vec [t, 0, 0]
  | _ => .undef

/-- Ids below `vocabulary` are replaced through the table; the others stay, and do not reach into the table. -/
theorem correct {size : Nat → Nat} {m : Mem} {n vocabulary : Nat} (hn : n ≤ 2 ^ 32) (hw : word m 4 0 = vocabulary)
    (s0 : 4 * n ≤ size 0) (s1 : 4 * vocabulary ≤ size 1) (s2 : 4 * n ≤ size 2) (s4 : 4 ≤ size 4) :
    Good mapTokenIds size (n := n) (fun m' =>
        (∀ t, t < n → word m' 2 t = if word m 0 t < vocabulary then word m 1 (word m 0 t) else word m 0 t) ∧
        ∀ b o, (∀ t, t < n → ¬ own 2 (4 * ·) 4 t b o) → m' b o = m b o)
      (fun t => enter mapTokenIds (args t) 0 6) m := by
  refine Good.slots 2 (4 * ·) 4 (fun t u _ _ h => places 4 t u h) ?_ fun ⟨t, ht⟩ => ?_
  · intro t m m' _ h e; exact word_keep h e
  have b := word_lt m 0 t
  by_cases hi : word m 0 t < vocabulary
  · air [mapTokenIds, args]
    tidy [hw]
    accesses []
    · intro _
      air [mapTokenIds, args]
      tidy []
      accesses []
      air [mapTokenIds, args]
      tidy [hi]
      accesses []
    · intro h; simp [hi] at h
  · air [mapTokenIds, args]
    tidy [hw]
    accesses []
    · intro h; simp [hi] at h
    · intro _
      air [mapTokenIds, args]
      tidy [hi]
      accesses []

end MapTokenIds

namespace LogitTransform

def args (hasCap : Bool) (t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .vec [t, 0, 0]
  | 9000 => .int hasCap.toNat
  | _ => .undef

def value (m : Mem) (hasCap : Bool) (x : Nat) : Nat :=
  let y := flt "fmul.32" [word m 2 0, x]
  if hasCap then flt "fmul.32" [flt "fast_tanh.32" [flt "fdiv.32" [y, word m 3 0]], word m 3 0] else y

/-- Each of `n` logits is scaled, and capped when asked, in place. -/
theorem correct {size : Nat → Nat} {m : Mem} {hasCap : Bool} {n : Nat} (hn : n ≤ 2 ^ 32) (s0 : 4 * n ≤ size 0)
    (s2 : 4 ≤ size 2) (s3 : hasCap → 4 ≤ size 3) :
    Good logitTransform size (n := n) (fun m' =>
        (∀ t, t < n → word m' 0 t = value m hasCap (word m 0 t)) ∧
        ∀ b o, (∀ t, t < n → ¬ own 0 (4 * ·) 4 t b o) → m' b o = m b o)
      (fun t => enter logitTransform (args hasCap t) 0 5) m := by
  refine Good.slots 0 (4 * ·) 4 (fun t u _ _ h => places 4 t u h) ?_ fun ⟨t, ht⟩ => ?_
  · intro t m m' _ h e; exact word_keep h e
  cases hasCap with
  | false =>
    air [logitTransform, args]
    tidy []
    accesses []
    · intro _
      air [logitTransform, args]
      tidy []
      accesses []
    · intro h; exact absurd h (by decide)
  | true =>
    have := s3 rfl
    air [logitTransform, args]
    tidy []
    accesses []
    · intro h; exact absurd rfl h
    · intro _
      air [logitTransform, args]
      tidy []
      accesses []
      air [logitTransform, args]
      tidy []
      accesses []

end LogitTransform

namespace ShortConvPack

def args (x y : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .ptr 4 0
  | 5 => .ptr 5 0
  | 6 => .ptr 6 0
  | 7 => .vec [x, y, 0]
  | _ => .undef

/-- Number `x` of row `y`: the first `state` rows are the kept state, turned from channels first to rows first, and the
others are the gated input. -/
def value (m : Mem) (dim state stride x y : Nat) : Nat :=
  if y < state then word m 0 (state * x + y)
  else flt "fmul.32" [word m 1 (stride * (y - state) + x + dim * 2), word m 1 (stride * (y - state) + x)]

theorem correct {size : Nat → Nat} {m : Mem} {dim rows state stride : Nat} (hd : word m 6 0 = dim)
    (hs : word m 3 0 = state) (ht : word m 5 0 = stride) (fits : 3 * dim ≤ stride) (b0 : state * dim ≤ 2 ^ 32)
    (b1 : stride * (rows - state) ≤ 2 ^ 32) (b2 : dim * rows ≤ 2 ^ 32) (s0 : 4 * (state * dim) ≤ size 0)
    (s1 : 4 * (stride * (rows - state)) ≤ size 1) (s2 : 4 * (dim * rows) ≤ size 2) (s3 : 4 ≤ size 3) (s5 : 4 ≤ size 5)
    (s6 : 4 ≤ size 6) :
    Good shortConvPack size (n := dim * rows) (fun m' =>
        (∀ t, t < dim * rows → word m' 2 t = value m dim state stride (t % dim) (t / dim)) ∧
        ∀ b o, (∀ t, t < dim * rows → ¬ own 2 (4 * ·) 4 t b o) → m' b o = m b o)
      (fun t => enter shortConvPack (args (t % dim) (t / dim)) 0 8) m := by
  refine Good.slots 2 (4 * ·) 4 (fun t u _ _ h => places 4 t u h) ?_ fun ⟨t, tn⟩ => ?_
  · intro t m m' _ h e; exact word_keep h e
  have hc : 0 < dim := Nat.pos_of_mul_pos_right (Nat.zero_lt_of_lt tn)
  have hx := Nat.mod_lt t hc
  have hy : t / dim < rows := Nat.div_lt_of_lt_mul tn
  have e : dim * (t / dim) + t % dim = t := Nat.div_add_mod ..
  have ds := word_lt' hs
  have y32 : t / dim < 2 ^ 32 := Nat.lt_of_le_of_lt (Nat.div_le_self ..) (by omega)
  generalize t % dim = x at *
  generalize t / dim = y at *
  have row : dim * y ≤ t := by omega
  by_cases hi : y < state
  · have h1 : state * x + state ≤ state * dim := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hx
    have w1 : state * x < 4294967296 := by omega
    air [shortConvPack, args]
    tidy [hd, hs, e]
    accesses []
    · intro _
      air [shortConvPack, args]
      tidy []
      accesses []
      air [shortConvPack]
      simp only [value, hi, ite_true]; exact store_word ..
    · intro h; simp [hi] at h
  · obtain ⟨z, hz⟩ : ∃ z, y = state + z := ⟨y - state, by omega⟩
    have h1 : stride * z + stride ≤ stride * (rows - state) := by
      rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ (by omega)
    have sub : wrapSub 32 y state = z := by rw [wrapSub_of_le (by omega) y32]; omega
    have sub' : y - state = z := by omega
    have w1 : stride * z < 4294967296 := by omega
    have w2 : stride * z + x + dim * 2 < 4294967296 := by omega
    generalize stride * (rows - state) = total at *
    air [shortConvPack, args]
    tidy [hd, hs, e]
    accesses []
    · intro h; simp [hi] at h
    · intro _
      air [shortConvPack, args, sub]
      tidy [ht]
      accesses []
      air [shortConvPack]
      simp only [value, hi, ite_false, sub']; exact store_flt ..

end ShortConvPack

namespace PoolingMean

def args (x y : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .ptr 4 0
  | 5 => .vec [x, y, 0]
  | _ => .undef

/-- The sum of channel `x` over the first `k` tokens of sequence `y`, in order. -/
def sum (m : Mem) (len dim x y : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => flt "fadd.32" [word m 0 ((k + len * y) * dim + x), sum m len dim x y k]

theorem sum_lt (m : Mem) (len dim x y : Nat) : ∀ k, sum m len dim x y k < 2 ^ 32
  | 0 => by simp [sum]
  | _ + 1 => flt_lt _ _

def mean (m : Mem) (len dim x y : Nat) : Nat :=
  flt "fdiv.32" [sum m len dim x y len, flt "convert.u.i32.32" [len]]

section
variable {size : Nat → Nat} {m : Mem} {len dim batch x y t : Nat}

theorem last (e : dim * y + x = t) (t32 : t < 2 ^ 32) (s1 : 4 * (dim * batch) ≤ size 1)
    (tn : t < dim * batch) {ρ : Nat → Val} (r1 : ρ 1 = .ptr 1 0) (r7 : ρ 7 = .int x) (r8 : ρ 8 = .int y)
    (r9 : ρ 9 = .int len) (r29 : ρ 29 = .int dim) (r30 : ρ 30 = .int (sum m len dim x y len)) :
    Goes poolingMean size (others 1 (4 * ·) 4 t) (own 1 (4 * ·) 4 t) (fun m' => word m' 1 t = mean m len dim x y)
      (.run ⟨ρ, (poolingMean 28).body, (poolingMean 28).term, 28⟩) m := by
  air [poolingMean, r1, r7, r8, r9, r29, r30]
  tidy [e]
  accesses []

theorem loop (tx : x < dim) (ty : y < batch) (e : dim * y + x = t) (t32 : t < 2 ^ 32) (s1 : 4 * (dim * batch) ≤ size 1)
    (tn : t < dim * batch) (b0 : len * batch * dim ≤ 2 ^ 32) (s0 : 4 * (len * batch * dim) ≤ size 0)
    (l32 : len < 2 ^ 32) :
    ∀ n k ρ, len - k ≤ n → k < len → ρ 0 = .ptr 0 0 → ρ 1 = .ptr 1 0 → ρ 7 = .int x → ρ 8 = .int y → ρ 9 = .int len →
      ρ 14 = .int (len * y) → ρ 15 = .int dim → ρ 17 = .int k → ρ 18 = .int (sum m len dim x y k) →
      Goes poolingMean size (others 1 (4 * ·) 4 t) (own 1 (4 * ·) 4 t) (fun m' => word m' 1 t = mean m len dim x y)
        (.run ⟨ρ, (poolingMean 16).body, (poolingMean 16).term, 16⟩) m := by
  have h1 : len * y + len ≤ len * batch := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ ty
  have hd : 0 < dim := Nat.zero_lt_of_lt tx
  have h2 : len * batch ≤ len * batch * dim := Nat.le_mul_of_pos_right _ hd
  intro n
  induction n with
  | zero => omega
  | succ n ih =>
    intro k ρ hn hk r0 r1 r7 r8 r9 r14 r15 r17 r18
    have h3 : (k + len * y) * dim + dim ≤ len * batch * dim := by
      rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ (by omega)
    air [poolingMean, r0, r1, r7, r8, r9, r14, r15, r17, r18]
    tidy []
    accesses []
    · intro h
      have e' : k + 1 = len := by
        by_cases e : k + 1 = len
        · exact e
        · simp [e] at h
      refine last e t32 s1 tn (ρ := set _ _ _) ?_ ?_ ?_ ?_ ?_ ?_ <;> first | assumption | rfl | skip
      subst e'; rfl
    · intro h
      have e' : k + 1 ≠ len := by rintro e; simp [e] at h
      refine ih (k + 1) (set _ _ _) (by omega) (by omega) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> first | assumption | rfl

end

/-- The mean over `len` tokens of every channel of every sequence of the batch. -/
theorem correct {size : Nat → Nat} {m : Mem} {len dim batch : Nat} (w2 : word m 2 0 = len) (w3 : word m 3 0 = dim)
    (b0 : len * batch * dim ≤ 2 ^ 32) (b1 : dim * batch ≤ 2 ^ 32) (s0 : 4 * (len * batch * dim) ≤ size 0)
    (s1 : 4 * (dim * batch) ≤ size 1) (s2 : 4 ≤ size 2) (s3 : 4 ≤ size 3) :
    Good poolingMean size (n := dim * batch) (fun m' =>
        (∀ t, t < dim * batch → word m' 1 t = mean m len dim (t % dim) (t / dim)) ∧
        ∀ b o, (∀ t, t < dim * batch → ¬ own 1 (4 * ·) 4 t b o) → m' b o = m b o)
      (fun t => enter poolingMean (args (t % dim) (t / dim)) 0 6) m := by
  refine Good.slots 1 (4 * ·) 4 (fun t u _ _ h => places 4 t u h) ?_ fun ⟨t, tn⟩ => ?_
  · intro t m m' _ h e; exact word_keep h e
  have hc : 0 < dim := Nat.pos_of_mul_pos_right (Nat.zero_lt_of_lt tn)
  have hx := Nat.mod_lt t hc
  have hy : t / dim < batch := Nat.div_lt_of_lt_mul tn
  have e : dim * (t / dim) + t % dim = t := Nat.div_add_mod ..
  have t32 : t < 2 ^ 32 := by omega
  have l32 := word_lt' w2
  generalize t % dim = x at *
  generalize t / dim = y at *
  have h1 : len * y + len ≤ len * batch := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hy
  have h2 : len * batch ≤ len * batch * dim := Nat.le_mul_of_pos_right _ hc
  by_cases l0 : len = 0
  · subst l0
    air [poolingMean, args]
    tidy [w2]
    accesses []
    · intro _
      air [poolingMean, args]
      tidy [w3]
      accesses []
      exact last e t32 s1 tn (ρ := set _ _ _) rfl rfl rfl rfl rfl rfl
    · intro h; exact absurd h (by decide)
  · air [poolingMean, args]
    tidy [w2]
    accesses []
    · intro h; simp [l0] at h
    · intro _
      air [poolingMean, args]
      tidy [w3]
      accesses []
      exact loop hx hy e t32 s1 tn b0 s0 l32 len 0 (set _ _ _) (by omega) (by omega) rfl rfl rfl rfl rfl rfl rfl rfl rfl

end PoolingMean

end UzuAir

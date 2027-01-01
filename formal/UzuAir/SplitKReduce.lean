import UzuAir.Wp
import UzuAir.Kernels.GemmSplitKReduce
/-!
# `gemm_split_k_reduce`, as compiled

A matrix product whose inner dimension is split leaves `parts` partial products of `count` numbers each. The kernel adds
them, applies the scale, the bias and the soft cap when they are asked for, and writes the rows `stride` apart.

The Hadamard transform (`RHT`) is not covered: it exchanges data inside a simdgroup, which our AIR has no step for.
-/
namespace UzuAir.SplitKReduce
open Kernels

/-- The bits of `GemmDTransform`. -/
def flags (scale bias cap : Bool) : Nat := scale.toNat + 2 * bias.toNat + 8 * cap.toNat

/-- The sum of the first `k` partial products of element `e`, added in order. -/
def sum (m : Mem) (count e : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => flt "fadd.32" [word m 0 (k * count + e), sum m count e k]

def scaledSum (m : Mem) (scale : Bool) (x : Nat) : Nat := if scale then flt "fmul.32" [word m 9 0, x] else x

def biased (m : Mem) (bias : Bool) (col x : Nat) : Nat :=
  if bias then flt "fadd.32" [flt "convert.bf16.32" [word16 m 2 col], x] else x

def capped (m : Mem) (cap : Bool) (x : Nat) : Nat :=
  if cap then flt "fmul.32" [word m 10 0, flt "fast_tanh.32" [flt "fdiv.32" [x, word m 10 0]]] else x

/-- What is done to a sum in column `col`. -/
def finish (m : Mem) (scale bias cap : Bool) (col x : Nat) : Nat :=
  capped m cap (biased m bias col (scaledSum m scale x))

/-- Where element `e` goes. -/
def place (columns stride e : Nat) : Nat := stride * (e / columns) + e % columns

/-- The arrangements that the engine allows: no gaps between the rows, or rows of whole groups of four. -/
def Rows (columns stride : Nat) : Prop := stride = columns ∨ columns % 4 = 0 ∧ stride % 4 = 0 ∧ columns ≤ stride

theorem mod_four {c : Nat} (hc : c % 4 = 0) (v : Nat) {j : Nat} (hj : j < 4) :
    (4 * v + j) / c = 4 * v / c ∧ (4 * v + j) % c = 4 * v % c + j ∧ (4 * v) % c % 4 = 0 := by
  obtain ⟨d, rfl⟩ : ∃ d, c = 4 * d := ⟨c / 4, by omega⟩
  have h1 : 4 * v % (4 * d) = 4 * (v % d) := Nat.mul_mod_mul_left ..
  have h2 : 4 * v / (4 * d) = v / d := Nat.mul_div_mul_left _ _ (by decide)
  have h3 : (4 * v + j) / (4 * d) = v / d := by
    rw [← Nat.div_div_eq_div_mul]; congr 1; omega
  refine ⟨by rw [h2, h3], ?_, by omega⟩
  have a := Nat.div_add_mod (4 * v + j) (4 * d)
  have b := Nat.div_add_mod (4 * v) (4 * d)
  rw [h3] at a; rw [h2] at b
  omega

theorem contiguous (c e : Nat) : place c c e = e := Nat.div_add_mod ..

theorem place_lane {c s : Nat} (r : Rows c s) (v : Nat) {j : Nat} (hj : j < 4) :
    place c s (4 * v + j) = place c s (4 * v) + j := by
  rcases r with rfl | ⟨hc, _, _⟩
  · simp only [contiguous]
  · obtain ⟨a, b, _⟩ := mod_four hc v hj
    simp only [place, a, b]; omega

theorem place_aligned {c s : Nat} (r : Rows c s) (v : Nat) : place c s (4 * v) % 4 = 0 := by
  rcases r with rfl | ⟨hc, hs, _⟩
  · rw [contiguous]; omega
  · obtain ⟨_, _, b⟩ := mod_four hc v (j := 0) (by decide)
    obtain ⟨d, rfl⟩ : ∃ d, s = 4 * d := ⟨s / 4, by omega⟩
    simp only [place, Nat.mul_assoc]; omega

theorem place_apart {c s : Nat} (hc : 0 < c) (r : Rows c s) {t u : Nat} (h : t < u) :
    place c s (4 * t) + 4 ≤ place c s (4 * u) := by
  rcases r with rfl | ⟨hc4, _, hs⟩
  · simp only [contiguous]; omega
  · obtain ⟨_, _, b⟩ := mod_four hc4 t (j := 0) (by decide)
    obtain ⟨_, _, b'⟩ := mod_four hc4 u (j := 0) (by decide)
    have m := Nat.mod_lt (4 * t) hc
    have d := Nat.div_add_mod (4 * t) c
    have d' := Nat.div_add_mod (4 * u) c
    simp only [place]
    rcases Nat.lt_or_ge (4 * t / c) (4 * u / c) with q | q
    · have := Nat.mul_le_mul_left s q
      rw [Nat.mul_succ] at this; omega
    · have q' : 4 * u / c = 4 * t / c := Nat.le_antisymm q (Nat.div_le_div_right (by omega))
      rw [q'] at d' ⊢; omega

theorem four {P : Nat → Prop} (h0 : P 0) (h1 : P 1) (h2 : P 2) (h3 : P 3) : ∀ j, j < 4 → P j := by
  intro j hj
  rcases (by omega : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3) with rfl | rfl | rfl | rfl <;> assumption

/-- What the thread of vector `t` has to leave. -/
def Left (c s t : Nat) (x : Nat → Nat) (m' : Mem) : Prop := ∀ j, j < 4 → word m' 1 (place c s (4 * t) + j) = x j

/-- The thread's own four numbers. -/
abbrev Own (c s t : Nat) : Bytes := own 1 (fun t => 4 * place c s (4 * t)) 16 t
abbrev Others (c s t : Nat) : Bytes := others 1 (fun t => 4 * place c s (4 * t)) 16 t

/-- The registers that the last blocks read. -/
structure Regs (ρ : Nat → Val) (c t f : Nat) : Prop where
  r24 : ρ 24 = .ptr 1 0
  r25 : ρ 25 = .ptr 2 0
  r30 : ρ 30 = .ptr 7 0
  r31 : ρ 31 = .ptr 8 0
  r32 : ρ 32 = .ptr 9 0
  r33 : ρ 33 = .ptr 10 0
  r34 : ρ 34 = .int f
  r58 : ρ 58 = .int (4 * t)
  r60 : ρ 60 = .int (4 * t % c)

variable {size : Nat → Nat} {m : Mem} {c s t : Nat} {scale bias cap : Bool}

/-- What the kernel needs to know about one thread's output. -/
structure Slot (size : Nat → Nat) (m : Mem) (c s t : Nat) : Prop where
  columns : word m 7 0 = c
  stride : word m 8 0 = s
  positive : 0 < c
  rows : Rows c s
  fits : 4 * (place c s (4 * t) + 4) ≤ size 1
  small : place c s (4 * t) < 2 ^ 32
  s7 : 4 ≤ size 7
  s8 : 4 ≤ size 8

theorem store_block (k : Slot size m c s t) {ρ : Nat → Val} (r : Regs ρ c t (flags scale bias cap)) {x : Nat → Nat}
    (hx : ∀ j, x j < 2 ^ 32) (h : ρ 123 = .vec [x 0, x 1, x 2, x 3]) (h93 : ∃ v, ρ 93 = .int v ∧ v ≠ 6) :
    Goes gemmSplitKReduce size (Others c s t) (Own c s t) (Left c s t x)
      (.run ⟨ρ, (gemmSplitKReduce 122).body, (gemmSplitKReduce 122).term, 122⟩) m := by
  obtain ⟨r24, r25, r30, r31, r32, r33, r34, r58, r60⟩ := r
  obtain ⟨hc, hs, pos, rows, fits, small, s7, s8⟩ := k
  have f4 : flags scale bias cap &&& 4 = 0 := by cases scale <;> cases bias <;> cases cap <;> rfl
  obtain ⟨v, h93, hv⟩ := h93
  have f6 : (v == 6) = false := by simpa using hv
  have al := place_aligned rows t
  have hr : s * (4 * t / c) < 2 ^ 32 := by unfold place at small; omega
  have e : s * (4 * t / c) + 4 * t % c = place c s (4 * t) := rfl
  have hc0 : c ≠ 0 := Nat.ne_of_gt pos
  have hm : 4 * t % c < 2 ^ 32 := by unfold place at small; omega
  air [gemmSplitKReduce, r34, h, f4]
  refine ⟨fun _ => ?_, fun h => absurd h (by decide)⟩
  air [gemmSplitKReduce, h93, r60]
  refine ⟨fun h => absurd h (by simp [hv]), fun _ => ?_⟩
  have lc : load m 7 0 4 = c := hc
  have ls : load m 8 0 4 = s := hs
  -- The wrapping goes first: with it in the address, the kernel's check recurses too deeply.
  have row := wrap_of_lt hr
  have row' := signed_of_lt (show s * (4 * t / c) < 2 ^ 63 by omega)
  have col := signed_of_lt (show 4 * t % c < 2 ^ 63 by omega)
  air [gemmSplitKReduce, r24, r30, r31, r58, lc, ls, row, row', col]
  tidy [e]
  rw [storeVec_words]
  accesses []
  air [gemmSplitKReduce]
  refine four ?_ ?_ ?_ ?_ <;> (try tidy [Nat.add_zero]) <;> exact word_store _ _ _ _ (hx _)

/-- From the block that asks for the soft cap. -/
theorem cap_block (k : Slot size m c s t) (s10 : cap → 4 ≤ size 10) {ρ : Nat → Val} (r : Regs ρ c t (flags scale bias cap))
    {x : Nat → Nat} (hx : ∀ j, x j < 2 ^ 32) (h : ρ 112 = .vec [x 0, x 1, x 2, x 3]) (h93 : ∃ v, ρ 93 = .int v ∧ v ≠ 6) :
    Goes gemmSplitKReduce size (Others c s t) (Own c s t) (Left c s t fun j => capped m cap (x j))
      (.run ⟨ρ, (gemmSplitKReduce 111).body, (gemmSplitKReduce 111).term, 111⟩) m := by
  have f8 : flags scale bias cap &&& 8 = 8 * cap.toNat := by cases scale <;> cases bias <;> cases cap <;> rfl
  have r' := r
  obtain ⟨r24, r25, r30, r31, r32, r33, r34, r58, r60⟩ := r
  cases cap with
  | false =>
    air [gemmSplitKReduce, r34, h, f8]
    refine ⟨fun _ => ?_, fun h => absurd h (by decide)⟩
    exact store_block k (x := fun j => capped m false (x j)) (ρ := set _ _ _) (by constructor <;> assumption) hx rfl h93
  | true =>
    have := s10 rfl
    air [gemmSplitKReduce, r34, f8]
    refine ⟨fun h => absurd h (by decide), fun _ => ?_⟩
    air [gemmSplitKReduce, r33, h]
    tidy []
    accesses []
    exact store_block k (x := fun j => capped m true (x j)) (ρ := set _ _ _) (by constructor <;> assumption)
      (fun _ => flt_lt _ _) rfl h93

/-- From the block that has the sum. -/
theorem scale_block (k : Slot size m c s t) (s2 : bias → c % 4 = 0 ∧ 2 * c ≤ size 2) (s9 : 4 ≤ size 9)
    (s10 : cap → 4 ≤ size 10) {ρ : Nat → Val} (r : Regs ρ c t (flags scale bias cap)) {x : Nat → Nat}
    (hx : ∀ j, x j < 2 ^ 32) (h : ρ 85 = .vec [x 0, x 1, x 2, x 3]) :
    Goes gemmSplitKReduce size (Others c s t) (Own c s t)
      (Left c s t fun j => finish m scale bias cap (4 * t % c + j) (x j))
      (.run ⟨ρ, (gemmSplitKReduce 84).body, (gemmSplitKReduce 84).term, 84⟩) m := by
  have f1 : flags scale bias cap &&& 1 = scale.toNat := by cases scale <;> cases bias <;> cases cap <;> rfl
  have f6 : flags scale bias cap &&& 6 = 2 * bias.toNat := by cases scale <;> cases bias <;> cases cap <;> rfl
  have f6' : 2 * bias.toNat ≠ 6 := by cases bias <;> decide
  obtain ⟨r24, r25, r30, r31, r32, r33, r34, r58, r60⟩ := r
  have hm := Nat.mod_lt (4 * t) k.positive
  have hm' : 4 * t % c < 2 ^ 32 := by have := k.small; unfold place at this; omega
  have hy : ∀ j, scaledSum m scale (x j) < 2 ^ 32 := by
    intro j; cases scale
    · exact hx j
    · exact flt_lt _ _
  have pick : (if (decide (scale.toNat = 0)).toNat = 0 then
      Val.vec [flt "fmul.32" [word m 9 0, x 0], flt "fmul.32" [word m 9 0, x 1], flt "fmul.32" [word m 9 0, x 2],
        flt "fmul.32" [word m 9 0, x 3]] else Val.vec [x 0, x 1, x 2, x 3]) =
      Val.vec [scaledSum m scale (x 0), scaledSum m scale (x 1), scaledSum m scale (x 2), scaledSum m scale (x 3)] := by
    cases scale <;> rfl
  cases bias with
  | false =>
    air [gemmSplitKReduce, r32, r34, h, f1, f6]
    tidy []
    rw [pick]
    accesses []
    · intro h; exact absurd h (by decide)
    · intro _
      exact cap_block k s10 (x := fun j => biased m false (4 * t % c + j) (scaledSum m scale (x j))) (ρ := set _ _ _)
        (by constructor <;> assumption) hy rfl ⟨_, rfl, f6'⟩
  | true =>
    obtain ⟨c4, s2⟩ := s2 rfl
    obtain ⟨_, _, t4⟩ := mod_four c4 t (j := 0) (by decide)
    air [gemmSplitKReduce, r32, r34, h, f1, f6]
    tidy []
    rw [pick]
    accesses []
    · intro _
      air [gemmSplitKReduce, r25, r60]
      tidy []
      accesses []
      exact cap_block k s10 (x := fun j => biased m true (4 * t % c + j) (scaledSum m scale (x j))) (ρ := set _ _ _)
        (by constructor <;> assumption) (fun _ => flt_lt _ _) rfl ⟨_, rfl, f6'⟩
    · intro h; exact absurd h (by decide)

theorem sum_lt (m : Mem) (count e : Nat) : ∀ k, sum m count e k < 2 ^ 32
  | 0 => by simp [sum]
  | _ + 1 => flt_lt _ _

/-- The registers of the loop over the parts. -/
structure Loop (ρ : Nat → Val) (parts v t : Nat) : Prop where
  r49 : ρ 49 = .int v
  r54 : ρ 54 = .int t
  r57 : ρ 57 = .ptr 0 0
  r62 : ρ 62 = .int parts

theorem parts_loop {parts v : Nat} (k : Slot size m c s t) (s2 : bias → c % 4 = 0 ∧ 2 * c ≤ size 2) (s9 : 4 ≤ size 9)
    (s10 : cap → 4 ≤ size 10) (hv : t < v) (hp : parts * v ≤ 2 ^ 32) (hp' : parts < 2 ^ 32)
    (s0 : 16 * (parts * v) ≤ size 0) :
    ∀ n i ρ, parts - i ≤ n → i < parts → Regs ρ c t (flags scale bias cap) → Loop ρ parts v t → ρ 74 = .int i →
      ρ 75 = .vec [sum m (4 * v) (4 * t) i, sum m (4 * v) (4 * t + 1) i, sum m (4 * v) (4 * t + 2) i,
        sum m (4 * v) (4 * t + 3) i] →
      Goes gemmSplitKReduce size (Others c s t) (Own c s t)
        (Left c s t fun j => finish m scale bias cap (4 * t % c + j) (sum m (4 * v) (4 * t + j) parts))
        (.run ⟨ρ, (gemmSplitKReduce 73).body, (gemmSplitKReduce 73).term, 73⟩) m := by
  intro n
  induction n with
  | zero => omega
  | succ n ih =>
    intro i ρ hn hi r l r74 r75
    have hb : i * v + v ≤ parts * v := by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hi
    have lane : ∀ j, 4 * (i * v + t) + j = i * (4 * v) + (4 * t + j) := by
      intro j; rw [Nat.mul_left_comm i 4 v]; omega
    have next : ∀ j, flt "fadd.32" [word m 0 (i * (4 * v) + (4 * t + j)), sum m (4 * v) (4 * t + j) i] =
        sum m (4 * v) (4 * t + j) (i + 1) := fun _ => rfl
    have lane0 : 4 * (i * v + t) = i * (4 * v) + 4 * t := lane 0
    have next0 : flt "fadd.32" [word m 0 (i * (4 * v) + 4 * t), sum m (4 * v) (4 * t) i] =
        sum m (4 * v) (4 * t) (i + 1) := rfl
    obtain ⟨r49, r54, r57, r62⟩ := l
    obtain ⟨r24, r25, r30, r31, r32, r33, r34, r58, r60⟩ := r
    air [gemmSplitKReduce, r49, r54, r57, r62, r74, r75]
    tidy [loadVec_words, lane, lane0, next, next0]
    accesses []
    · intro h
      have e : i + 1 = parts := by
        by_cases e : i + 1 = parts
        · exact e
        · simp [e] at h
      subst e
      exact scale_block k s2 s9 s10 (ρ := set _ _ _) (x := fun j => sum m (4 * v) (4 * t + j) (i + 1))
        (by constructor <;> assumption) (fun _ => flt_lt _ _) rfl
    · intro h
      have e : i + 1 ≠ parts := by rintro e; simp [e] at h
      exact ih (i + 1) (set _ _ _) (by omega) (by omega) (by constructor <;> assumption) (by constructor <;> assumption)
        rfl rfl

/-- Thread `t` of a dispatch with `width` lanes in a simdgroup and `groups` simdgroups in a threadgroup. -/
def args (f : Nat) (two : Bool) (width groups t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .ptr 4 0
  | 5 => .ptr 5 0
  | 6 => .ptr 6 0
  | 7 => .ptr 7 0
  | 8 => .ptr 8 0
  | 9 => .ptr 9 0
  | 10 => .ptr 10 0
  | 11 => .vec [t / width / groups, 0, 0]
  | 12 => .vec [t % (groups * width), 0, 0]
  | 13 => .int (t % width)
  | 14 => .int (t / width % groups)
  | 15 => .int width
  | 16 => .int groups
  | 9000 => .int f
  | 9001 => .int two.toNat
  | _ => .undef

def total (m : Mem) (two : Bool) (parts count e : Nat) : Nat :=
  if two then flt "fadd.32" [word m 0 (count + e), word m 0 e] else sum m count e parts

/-- **For all sizes**, `4 * v` outputs, any number of parts and every combination of scale, bias and soft cap. Each
output is the sum of its partial products, in order, with the transforms applied; it is at its place; and nothing else
changes. Threads past the last output write nothing.

The scale is read even when it is not asked for, and then not used: the compiler hoisted the load. -/
theorem correct {two : Bool} {v parts width groups n : Nat} (hn : n ≤ 2 ^ 32) (hv : 4 * v < 2 ^ 32) (w4 : word m 4 0 = 4 * v)
    (w5 : word m 5 0 = parts) (w7 : word m 7 0 = c) (w8 : word m 8 0 = s) (pos : 0 < c) (rows : Rows c s)
    (two2 : two → parts = 2) (hp : parts * v ≤ 2 ^ 32) (s0 : 16 * (parts * v) ≤ size 0)
    (s1 : ∀ t, t < v → 4 * (place c s (4 * t) + 4) ≤ size 1 ∧ place c s (4 * t) < 2 ^ 32)
    (s2 : bias → c % 4 = 0 ∧ 2 * c ≤ size 2) (s4 : 4 ≤ size 4) (s5 : 4 ≤ size 5) (s7 : 4 ≤ size 7) (s8 : 4 ≤ size 8)
    (s9 : 4 ≤ size 9) (s10 : cap → 4 ≤ size 10) :
    Good gemmSplitKReduce size (n := n) (fun m' =>
        (∀ t, t < n → t < v → ∀ j, j < 4 → word m' 1 (place c s (4 * t + j)) =
          finish m scale bias cap ((4 * t + j) % c) (total m two parts (4 * v) (4 * t + j))) ∧
        ∀ b o, (∀ t, t < n → ¬ Own c s t b o) → m' b o = m b o)
      (fun t => enter gemmSplitKReduce (args (flags scale bias cap) two width groups t) 0 17) m := by
  refine Good.slots 1 (fun t => 4 * place c s (4 * t)) 16 ?_ ?_ fun ⟨t, ht⟩ => ?_
  · intro t u _ _ h
    rcases Nat.lt_or_gt_of_ne h with h | h
    · have := place_apart pos rows h; left; omega
    · have := place_apart pos rows h; right; omega
  · intro t m1 m2 _ h e htv j hj
    have p := place_lane rows t hj
    exact word_keep (fun o h1 h2 => h o (by omega) (by omega)) (e htv j hj)
  have e1 : t / width / groups * groups + t / width % groups = t / width := by rw [Nat.mul_comm]; exact Nat.div_add_mod ..
  have e2 : t / width * width + t % width = t := by rw [Nat.mul_comm]; exact Nat.div_add_mod ..
  have b1 : t / width ≤ t := Nat.div_le_self ..
  air [gemmSplitKReduce, args]
  air [gemmSplitKReduce, args]
  have v4 : 4 * v / 4 = v := Nat.mul_div_cancel_left _ (by decide)
  tidy [e1, e2, w4, v4]
  accesses []
  · intro h
    have tv : t < v := by
      by_cases tv : t < v
      · exact tv
      · simp [tv] at h
    obtain ⟨fits, small⟩ := s1 t tv
    have slot : Slot size m c s t := ⟨w7, w8, pos, rows, fits, small, s7, s8⟩
    have col : ∀ x j, j < 4 → finish m scale bias cap (4 * t % c + j) x = finish m scale bias cap ((4 * t + j) % c) x := by
      intro x j hj
      cases bias with
      | false => rfl
      | true => rw [(mod_four (s2 rfl).1 t hj).2.1]
    have done : ∀ {ρ : Nat → Val},
        Goes gemmSplitKReduce size (Others c s t) (Own c s t)
          (Left c s t fun j => finish m scale bias cap (4 * t % c + j) (total m two parts (4 * v) (4 * t + j)))
          (.run ⟨ρ, (gemmSplitKReduce 56).body, (gemmSplitKReduce 56).term, 56⟩) m →
        Goes gemmSplitKReduce size (Others c s t) (Own c s t) (fun m' => t < v → ∀ j, j < 4 →
            word m' 1 (place c s (4 * t + j)) =
              finish m scale bias cap ((4 * t + j) % c) (total m two parts (4 * v) (4 * t + j)))
          (.run ⟨ρ, (gemmSplitKReduce 56).body, (gemmSplitKReduce 56).term, 56⟩) m := by
      intro ρ g
      refine g.mono fun m' h _ j hj => ?_
      rw [place_lane rows t hj]; exact (h j hj).trans (col _ j hj)
    refine done ?_
    have hc0 : c ≠ 0 := Nat.ne_of_gt pos
    cases two with
    | true =>
      have := two2 rfl; subst this
      air [gemmSplitKReduce, args]
      tidy [w7, Nat.mul_comm t 4]
      accesses []
      · intro _
        air [gemmSplitKReduce, args]
        tidy [v4]
        have l0 : 4 * (v + t) = 4 * v + 4 * t := Nat.mul_add ..
        tidy [loadVec_words, l0]
        accesses []
        exact scale_block slot s2 s9 s10 (ρ := set _ _ _) (x := fun j => total m true 2 (4 * v) (4 * t + j))
          (by constructor <;> rfl) (fun _ => flt_lt _ _) rfl
      · intro h; exact absurd h (by decide)
    | false =>
      air [gemmSplitKReduce, args]
      tidy [w7, Nat.mul_comm t 4]
      accesses []
      · intro h; exact absurd rfl h
      · intro _
        air [gemmSplitKReduce, args]
        tidy [w5]
        accesses []
        · intro h
          have e : parts = 0 := by
            by_cases e : parts = 0
            · exact e
            · simp [e] at h
          subst e
          exact scale_block slot s2 s9 s10 (ρ := set _ _ _) (x := fun _ => 0) (by constructor <;> rfl)
            (fun _ => by decide) rfl
        · intro h
          have e : parts ≠ 0 := by rintro e; simp [e] at h
          exact parts_loop slot s2 s9 s10 tv hp (word_lt' w5) s0 parts 0 (set _ _ _) (by omega) (by omega)
            (by constructor <;> rfl) (by constructor <;> rfl) rfl rfl
  · intro h
    have tv : ¬ t < v := by intro tv; simp [tv] at h
    air [gemmSplitKReduce]
    intro h; exact absurd h tv

end UzuAir.SplitKReduce

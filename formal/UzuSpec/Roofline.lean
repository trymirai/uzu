/-!
# Roofline: lower bounds that no kernel can beat, and traffic of the ones we have

Three parts.

1. `gemv_reads_all`: a kernel that computes `W x` must read every weight whose input is non-zero. This
   makes "bytes of weights" a true lower bound on traffic, not a convention.
2. `passes`: how often a tiled GEMM streams the weights from memory, from its tile height.
3. `Roofline`: the resulting lower bound on time, and the batch size where compute takes over.

Measured bandwidth and compute peaks are inputs; the theorems hold for any machine.
-/
namespace UzuSpec.Roofline

/-! ## 1. Every weight must be read -/

/-- The output of `f` is determined by the weights in `S`: what a kernel that only reads `S` satisfies. -/
def ReadsOnly {α β : Type} (f : (Nat → α) → β) (S : Nat → Prop) : Prop :=
  ∀ w w', (∀ j, S j → w j = w' j) → f w = f w'

/-- If changing weight `j` alone can change the output, a correct kernel reads `j`. -/
theorem must_read {α β : Type} {f : (Nat → α) → β} {S : Nat → Prop} (hS : ReadsOnly f S) {j : Nat}
    (w w' : Nat → α) (same : ∀ i, i ≠ j → w i = w' i) (diff : f w ≠ f w') : S j := by
  refine Classical.byContradiction fun hj => diff (hS w w' ?_)
  intro i hi
  exact same i (fun e => hj (e ▸ hi))

/-- `∑ k < K, w (r * K + k) * x k` -/
def dot (K r : Nat) (x : Nat → Int) (w : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => dot K r x w k + w (r * K + k) * x k

def gemv (K : Nat) (x : Nat → Int) (w : Nat → Int) : Nat → Int := fun r => dot K r x w K

theorem dot_zero (K r : Nat) (x : Nat → Int) (n : Nat) : dot K r x (fun _ => 0) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [dot, ih]

theorem dot_single (K r : Nat) (x : Nat → Int) (k n : Nat) :
    dot K r x (fun i => if i = r * K + k then 1 else 0) n = if k < n then x k else 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [dot, ih]
    rcases Nat.lt_trichotomy k n with h | h | h
    · rw [ite_eq_left h, ite_eq_right (by omega), ite_eq_left (by omega)]; simp
    · subst h; simp
    · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]; simp

/-- **Lower bound on reads.** Any way of computing `W x` reads each weight with a non-zero input, so
with dense inputs the weight traffic is at least the size of the weights. -/
theorem gemv_reads_all {K : Nat} {x : Nat → Int} {S : Nat → Prop} (hS : ReadsOnly (gemv K x) S)
    {r k : Nat} (hk : k < K) (hx : x k ≠ 0) : S (r * K + k) := by
  refine must_read hS (fun _ => 0) (fun i => if i = r * K + k then 1 else 0) ?_ ?_
  · intro i hi; simp [hi]
  · intro h
    have := congrFun h r
    simp only [gemv, dot_zero, dot_single, ite_eq_left hk] at this
    exact hx this.symm

/-! ## 2. Weight passes of a tiled GEMM

Threadgroups of one tile row share nothing with those of another, so each row of tiles streams the
weights again unless a cache holds them. -/

def passes (m blockM : Nat) : Nat := (m + blockM - 1) / blockM

theorem one_pass_iff {m b : Nat} (hb : 0 < b) (hm : 0 < m) : passes m b = 1 ↔ m ≤ b := by
  unfold passes
  constructor
  · intro h
    have := Nat.lt_div_mul_add (a := m + b - 1) hb
    rw [h] at this; omega
  · intro h
    have h1 : 1 ≤ (m + b - 1) / b := (Nat.le_div_iff_mul_le hb).mpr (by omega)
    have h2 : (m + b - 1) / b < 2 := (Nat.div_lt_iff_lt_mul hb).mpr (by omega)
    omega

/-- A taller tile never streams the weights more often. -/
theorem passes_anti {m b b' : Nat} (hb : 0 < b) (h : b ≤ b') : passes m b' ≤ passes m b := by
  unfold passes
  have hb' : 0 < b' := by omega
  apply Nat.le_of_lt_succ
  rw [Nat.div_lt_iff_lt_mul hb']
  have h1 := Nat.lt_div_mul_add (a := m + b - 1) hb
  have h2 := Nat.mul_le_mul_left ((m + b - 1) / b) h
  rw [Nat.succ_mul]
  omega

/-! ## 3. Time

Units are free as long as they agree: `bytes ≤ bw * t` and `flops ≤ peak * t`. -/

structure Machine where
  bw : Nat
  peak : Nat
  bw_pos : 0 < bw
  peak_pos : 0 < peak

/-- A run of duration `t` that moved `bytes` and did `flops` is possible on the machine. -/
def Possible (M : Machine) (bytes flops t : Nat) : Prop := bytes ≤ M.bw * t ∧ flops ≤ M.peak * t

def roof (M : Machine) (bytes flops : Nat) : Nat :=
  max ((bytes + M.bw - 1) / M.bw) ((flops + M.peak - 1) / M.peak)

theorem ceil_le {a b t : Nat} (hb : 0 < b) : (a + b - 1) / b ≤ t ↔ a ≤ b * t := by
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hb, Nat.succ_mul, Nat.mul_comm t b]
  omega

/-- `roof` is the exact minimum: no run is faster, and the bound is not pessimistic. -/
theorem roof_iff (M : Machine) (bytes flops t : Nat) : roof M bytes flops ≤ t ↔ Possible M bytes flops t := by
  unfold roof Possible
  rw [Nat.max_le, ceil_le M.bw_pos, ceil_le M.peak_pos]

/-- Extra weight passes cost time exactly when memory is the limit. -/
theorem roof_mono_passes (M : Machine) {weights flops p p' : Nat} (h : p ≤ p') :
    roof M (p * weights) flops ≤ roof M (p' * weights) flops := by
  rw [roof_iff]
  have h' := (roof_iff M (p' * weights) flops _).mp (Nat.le_refl _)
  exact ⟨Nat.le_trans (Nat.mul_le_mul_right _ h) h'.1, h'.2⟩

/-- For `n` weights of `bits / 8` bytes and `m` input rows, memory is the binding limit exactly while
`m ≤ bits * peak / (16 * bw)`. Below it, only bytes matter; above it, only FLOPs do. -/
theorem memory_bound_iff (M : Machine) {n bits m : Nat} (hn : 0 < n) :
    (2 * m * n) * (8 * M.bw) ≤ (bits * n) * M.peak ↔ m ≤ bits * M.peak / (16 * M.bw) := by
  rw [Nat.le_div_iff_mul_le (by have := M.bw_pos; omega)]
  have e1 : (2 * m * n) * (8 * M.bw) = n * (m * (16 * M.bw)) := by
    rw [show (16 : Nat) * M.bw = 2 * (8 * M.bw) by omega]; ac_rfl
  have e2 : (bits * n) * M.peak = n * (bits * M.peak) := by ac_rfl
  rw [e1, e2]
  exact Nat.mul_le_mul_left_iff hn

/-! ## 4. The tile heights in use

`simdgroup_quant_tile` (`matmul/gemm/policy.rs`), the path taken without MXU. -/

def simdgroupQuantBlockM (m : Nat) : Nat :=
  if m ≤ 16 then 8 else if 1 ≤ m % 64 ∧ m % 64 ≤ 32 then 32 else 64

/-- With this rule rows 9 to 16 stream the weights twice, although a 16-row or taller tile would stream them once. -/
theorem nine_to_sixteen_two_passes {m : Nat} (h1 : 9 ≤ m) (h2 : m ≤ 16) :
    passes m (simdgroupQuantBlockM m) = 2 := by
  unfold passes simdgroupQuantBlockM
  rw [ite_eq_left h2]; omega

/-- Block height on a chip and a shape where `simdgroup_quant_tile16` applies. -/
def wideQuantBlockM (m : Nat) : Nat := if 9 ≤ m ∧ m ≤ 16 then 16 else simdgroupQuantBlockM m

/-- With the 16-row tile those rows stream the weights once. -/
theorem nine_to_sixteen_one_pass {m : Nat} (h1 : 9 ≤ m) (h2 : m ≤ 16) : passes m (wideQuantBlockM m) = 1 := by
  unfold passes wideQuantBlockM
  rw [ite_eq_left ⟨h1, h2⟩]; omega

/-! ## 5. Which tile height is fastest

`mem` is the time of one pass over the weights at full bandwidth, `row` the time of the FLOPs of one
input row at peak. A tile of height `b` makes `passes m b` passes and computes `b` rows in each, the
last one padded. -/

def tileTime (mem row m b : Nat) : Nat := max (passes m b * mem) (passes m b * b * row)

/-- **A 16-row tile is never slower than the 8-row or the 32-row one for 9 to 16 rows, on any machine**:
it makes half the passes of the first and pads half the rows of the second. -/
theorem sixteen_row_tile_dominates {m : Nat} (h1 : 9 ≤ m) (h2 : m ≤ 16) (mem row : Nat) :
    tileTime mem row m 16 ≤ tileTime mem row m 8 ∧ tileTime mem row m 16 ≤ tileTime mem row m 32 := by
  have p8 : passes m 8 = 2 := by unfold passes; omega
  have p16 : passes m 16 = 1 := by unfold passes; omega
  have p32 : passes m 32 = 1 := by unfold passes; omega
  unfold tileTime
  rw [p8, p16, p32]
  omega

/-- For 17 to 24 rows the 8-row tile beats the 32-row one exactly when three passes over the weights
cost no more than computing 32 rows, which depends on the chip and the bit width but not on `K` or `N`
(both sides scale with `K * N`). -/
theorem narrow_wins_iff {m : Nat} (h1 : 17 ≤ m) (h2 : m ≤ 24) (mem row : Nat) :
    tileTime mem row m 8 ≤ tileTime mem row m 32 ↔ 3 * mem ≤ 32 * row := by
  have p8 : passes m 8 = 3 := by unfold passes; omega
  have p32 : passes m 32 = 1 := by unfold passes; omega
  unfold tileTime
  rw [p8, p32]
  omega

/-! ## 6. The third roof: one threadgroup's own time

A threadgroup folds its share of `K` into one accumulator, each step waiting for the one before. However many
cores are free, the dispatch takes at least that chain. Splitting `K` over `s` threadgroups shortens it. -/

/-- Steps `0 .. n` of a chain, `start i` being the time step `i` begins: each waits `lat` for the previous one. -/
def Chain (lat : Nat) (start : Nat → Nat) (n : Nat) : Prop := ∀ i, i < n → start i + lat ≤ start (i + 1)

/-- **No schedule beats the chain**: after `n` dependent steps at least `n * lat` has passed. -/
theorem chain_time {lat : Nat} {start : Nat → Nat} {n : Nat} (h : Chain lat start n) :
    start 0 + n * lat ≤ start n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 := ih fun i hi => h i (by omega)
    have h2 := h n (by omega)
    rw [Nat.succ_mul]; omega

/-- Lower bound on a dispatch: `work` is the memory and compute roof, `span` the chain over the whole of `K`. -/
def spanRoof (work span s : Nat) : Nat := max work ((span + s - 1) / s)

/-- Splitting more never raises the bound. What it does cost is a larger reduce. -/
theorem span_anti (work span : Nat) {s s' : Nat} (hs : 0 < s) (h : s ≤ s') :
    spanRoof work span s' ≤ spanRoof work span s := by
  have := passes_anti (m := span) hs h
  unfold passes at this
  unfold spanRoof
  omega

/-- **The split to choose**: the dispatch reaches the memory and compute roof exactly when
`span ≤ s * work`, so the smallest such `s` is enough and a larger one buys nothing. -/
theorem split_enough_iff {work span s : Nat} (hs : 0 < s) : spanRoof work span s = work ↔ span ≤ s * work := by
  have h := ceil_le (a := span) (b := s) (t := work) hs
  unfold spanRoof
  omega

end UzuSpec.Roofline

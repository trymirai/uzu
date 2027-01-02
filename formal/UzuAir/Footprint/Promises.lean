import UzuAir.Footprint.Sound
import UzuSpec.Hazards
/-!
# What follows for the engine

`Family.Promise` says in plain terms what the engine guarantees about a dispatch, with the formulas of the Rust code.
`inside` is the result: a store that passed `checkAll` stays inside its columns on every thread of such a dispatch.
`recorded` connects it to the barriers: the bytes it writes are among those that the encoder records.
-/
namespace UzuAir.Footprint

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

/-- The output is not empty and not larger than `most`, and a SIMD group has 32 lanes. -/
structure Common (v : Nat → Nat) : Prop where
  rows : 1 ≤ v At.rows ∧ v At.rows ≤ most
  columns : 1 ≤ v At.columns ∧ v At.columns ≤ most
  lane : v At.lane < 32

def Family.Promise (v : Nat → Nat) : Family → Prop
  | .gemm rows columns alignedRows alignedColumns simdgroups inGrid =>
    Common v ∧ 0 < rows ∧ 0 < columns ∧ v At.threadX < 32 ∧ v At.simdGroup < simdgroups ∧
    -- `K` is not split: otherwise the kernel writes to a scratch buffer, and another one to the output
    v At.groupZ = 0 ∧ v At.partitionCount ≤ 1 ∧
    v At.groupsPerRow = ceilDiv (v At.columns) columns ∧ v At.groupsPerColumn = ceilDiv (v At.rows) rows ∧
    (inGrid → v At.groupX < v At.groupsPerRow ∧ v At.groupY < v At.groupsPerColumn) ∧
    ((v At.alignment).testBit 0 → alignedRows ∣ v At.rows) ∧ ((v At.alignment).testBit 1 → alignedColumns ∣ v At.columns) ∧
    ((v At.outputTransform).testBit 2 → 32 ∣ v At.columns)
  | .gemv rows columns simdgroups full layout =>
    Common v ∧ 0 < rows ∧ 0 < columns ∧ v At.threadX < 32 ∧ v At.threadY < simdgroups ∧ v At.fullTile = full.toNat ∧
    (match layout with
      | .plain => v At.gathered = 0 ∧ v At.layout = 0
      | .tiled => v At.gathered = 0 ∧ v At.layout = 1
      | .interleaved => v At.gathered = 0 ∧ v At.layout = 2
      | .gathered => v At.gathered = 1) ∧
    v At.groupX < ceilDiv (v At.rows) rows ∧ v At.padded = ceilDiv (v At.columns) 32 * 32 ∧
    v At.groupY < ceilDiv (if layout = .tiled then v At.padded else v At.columns) columns ∧
    (full → rows ∣ v At.rows ∧ columns ∣ v At.columns ∧ (layout = .tiled → 32 ∣ v At.columns)) ∧
    ((v At.outputTransform).testBit 2 → 32 ∣ v At.columns)
  | .gemvTiled => Common v ∧ v At.threadX < 32 ∧ v At.groupX < v At.columns / 32
  | .decode full one =>
    Common v ∧ v At.threadX < 32 ∧ v At.threadY < 4 ∧ v At.fullTile = full.toNat ∧ (full → 16 ∣ v At.columns) ∧
    v At.groupY < ceilDiv (v At.columns) 16 ∧ v At.panelSize = (if one then 1 else v At.rows) ∧
    v At.groupX < ceilDiv (v At.rows) (v At.panelSize)
  | .tailBiting tokens full =>
    Common v ∧ 0 < tokens ∧ v At.threadX < 32 ∧ v At.fullTile = full.toNat ∧
    (full → tokens ∣ v At.rows ∧ 16 ∣ v At.columns) ∧
    v At.groupX < ceilDiv (v At.rows) tokens ∧ v At.groupY < ceilDiv (v At.columns) 16
  | .trellisReduce => Common v ∧ v At.threadX < 256 ∧ 4 ∣ v At.columns
  | .rotation =>
    Common v ∧ v At.threadX < 128 ∧ v At.operation ≤ 1 ∧ v At.inPlace = 1 ∧ 4 ∣ v At.columns ∧
    v At.groupX < ceilDiv (v At.columns) 512 ∧ v At.groupY < v At.rows

theorem lt_ceilDiv {t g n : Nat} (ht : 0 < t) (h : g < ceilDiv n t) : t * g + 1 ≤ n := by
  have := (Nat.le_div_iff_mul_le ht).1 (show g + 1 ≤ (n + t - 1) / t from h)
  rw [Nat.add_mul, Nat.mul_comm g t] at this
  omega

theorem ceilDiv_le {t n : Nat} : t * ceilDiv n t ≤ n + t - 1 := Nat.mul_div_le _ _

theorem ceilDiv_pos {t n : Nat} (ht : 0 < t) (hn : 1 ≤ n) : 1 ≤ ceilDiv n t :=
  (Nat.le_div_iff_mul_le ht).2 (by omega)

theorem full_tiles {t g n : Nat} (ht : 0 < t) (hd : t ∣ n) (h : g < ceilDiv n t) : t * g + t ≤ n := by
  obtain ⟨k, rfl⟩ := hd
  have h1 := lt_ceilDiv ht h
  have h2 : g < k := Nat.lt_of_mul_lt_mul_left (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) h1)
  have := Nat.mul_le_mul_left t h2
  rwa [Nat.mul_succ] at this

section
variable {v : Nat → Nat}

theorem tiles_iff {t g n : Nat} {c : Int} : (tiles t g c n).eval v ≤ 0 ↔ ((t * v g : Nat) : Int) + c ≤ v n := by
  simp only [tiles, Lin.eval, sumTerms, Int.natCast_mul]; omega

theorem exactly_iff {a c : Nat} : AllHold v (exactly a c) ↔ v a = c := by
  simp only [exactly, allHold_cons, atMost_iff, atLeast_iff]
  exact ⟨fun h => by omega, fun h => ⟨by omega, by omega, AllHold.nil⟩⟩

theorem allHold_append {l r : List Lin} : AllHold v (l ++ r) ↔ AllHold v l ∧ AllHold v r := by
  simp [AllHold, or_imp, forall_and]

theorem always_holds (c : Common v) : AllHold v always := by
  obtain ⟨h1, h2, h3⟩ := c
  simp only [always, allHold_cons, atLeast_iff, atMost_iff]
  exact ⟨by omega, by omega, by omega, by omega, by omega, AllHold.nil⟩

theorem simd_holds (c : Common v) (h : v At.threadX < 32) : AllHold v simd := by
  rw [simd, allHold_append]
  refine ⟨always_holds c, ?_⟩
  simp only [allHold_cons, atMost_iff]
  exact ⟨by omega, AllHold.nil⟩

/-- The promises in the form that the checker uses. -/
theorem Family.Promise.holds {f : Family} (h : f.Promise v) : f.setup.Holds v := by
  cases f with
  | gemm rows columns alignedRows alignedColumns simdgroups inGrid =>
    obtain ⟨c, hr, hc, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := h
    have hN := c.columns
    have hM := c.rows
    have a1 := ceilDiv_le (t := columns) (n := v At.columns)
    have a2 := ceilDiv_le (t := rows) (n := v At.rows)
    have a3 := ceilDiv_pos hc hN.1
    have a4 := ceilDiv_pos hr hM.1
    refine ⟨?_, ?_, by simp [setup]⟩
    · show AllHold v _
      simp only [setup, allHold_append, allHold_cons, atMost_iff, atLeast_iff, tiles_iff]
      refine ⟨⟨simd_holds c h1, by omega, by omega, by omega, by omega, by omega, ?_, ?_, AllHold.nil⟩, ?_⟩
      · rw [h5]; omega
      · rw [h6]; omega
      · cases inGrid with
        | false => exact AllHold.nil
        | true =>
          obtain ⟨b1, b2⟩ := h7 rfl
          rw [h5] at b1; rw [h6] at b2
          have b1 := lt_ceilDiv hc b1
          have b2 := lt_ceilDiv hr b2
          simp only [Bool.cond_true, allHold_cons, tiles_iff]
          exact ⟨by omega, by omega, AllHold.nil⟩
    · simp only [setup, List.mem_cons, List.not_mem_nil, or_false]
      rintro _ (rfl | rfl | rfl)
      · exact h8
      · exact h9
      · exact h10
  | gemv rows columns simdgroups full layout =>
    obtain ⟨c, hr, hc, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := h
    have b1 := lt_ceilDiv hr h5
    have b2 := lt_ceilDiv hc h7
    have a1 := ceilDiv_le (t := 32) (n := v At.columns)
    refine ⟨?_, ?_, ?_⟩
    · show AllHold v _
      simp only [setup, List.append_assoc, List.cons_append, allHold_append, allHold_cons, atMost_iff, exactly_iff]
      refine ⟨simd_holds c h1, by omega, h3, ?_, ?_⟩
      · cases layout <;> simpa only [allHold_append, exactly_iff] using h4
      · cases full with
        | true =>
          obtain ⟨d1, d2, d3⟩ := h8 rfl
          have e1 := full_tiles hr d1 h5
          have e2 : columns * v At.groupY + columns ≤ v At.columns := by
            refine full_tiles hc d2 ?_
            split at h7
            · next hl =>
              obtain ⟨k, hk⟩ := d3 hl
              rwa [h6, hk, show ceilDiv (32 * k) 32 * 32 = 32 * k by unfold ceilDiv; omega, ← hk] at h7
            · exact h7
          simp only [allHold_cons, tiles_iff]
          exact ⟨by omega, by omega, AllHold.nil⟩
        | false =>
          cases layout <;> simp only [ite_true, ite_false, reduceCtorEq] at b2 <;>
            simp only [allHold_cons, tiles_iff]
          case tiled => simp only [Lin.eval, sumTerms]; exact ⟨by omega, by omega, by omega, AllHold.nil⟩
          all_goals exact ⟨by omega, by omega, AllHold.nil⟩
    · simp only [setup, List.mem_cons, List.not_mem_nil, or_false]
      rintro _ rfl
      exact h9
    · cases full <;> cases layout <;>
        simp only [setup, List.mem_cons, List.not_mem_nil, or_false, false_implies, implies_true]
      · rintro _ rfl; exact ⟨_, by rw [h6, Nat.mul_comm]⟩
      · rintro _ rfl; exact (h8 rfl).2.2 rfl
  | gemvTiled =>
    obtain ⟨c, h1, h2⟩ := h
    refine ⟨?_, by simp [setup], by simp [setup]⟩
    show AllHold v _
    simp only [setup, allHold_append, allHold_cons, tiles_iff]
    exact ⟨simd_holds c h1, by omega, AllHold.nil⟩
  | decode full one =>
    obtain ⟨c, h1, h2, h3, h4, h5, h6, h7⟩ := h
    have hM := c.rows
    refine ⟨?_, by simp [setup], by simp [setup]⟩
    show AllHold v _
    have e : ((16 * v At.groupY : Nat) : Int) + (bif full then 16 else 1) ≤ v At.columns := by
      cases full with
      | true => have := full_tiles (by omega) (h4 rfl) h5; simp only [Bool.cond_true]; omega
      | false => have := lt_ceilDiv (by omega) h5; simp only [Bool.cond_false]; omega
    have h8 := lt_ceilDiv (by rw [h6]; split <;> omega) h7
    simp only [setup, List.append_assoc, List.cons_append, allHold_append, allHold_cons, atMost_iff, exactly_iff, tiles_iff]
    refine ⟨simd_holds c h1, by omega, h3, e, ?_⟩
    cases one with
    | true =>
      simp only [ite_true] at h6
      rw [h6] at h8
      simp only [Bool.cond_true, allHold_append, exactly_iff, allHold_cons, tiles_iff]
      exact ⟨h6, by omega, AllHold.nil⟩
    | false =>
      simp only [Bool.false_eq_true, ite_false] at h6
      rw [h6] at h8
      simp only [Bool.cond_false, allHold_append, exactly_iff, allHold_cons, tiles_iff]
      refine ⟨?_, by omega, AllHold.nil⟩
      rcases Nat.eq_zero_or_pos (v At.groupX) with h9 | h9
      · exact h9
      · have := Nat.le_mul_of_pos_right (v At.rows) h9
        omega
  | tailBiting tokens full =>
    obtain ⟨c, h0, h1, h2, h3, h4, h5⟩ := h
    have b1 := lt_ceilDiv h0 h4
    have b2 := lt_ceilDiv (by omega) h5
    refine ⟨?_, by simp [setup], ?_⟩
    · show AllHold v _
      simp only [setup, allHold_append, allHold_cons, exactly_iff, tiles_iff]
      exact ⟨⟨simd_holds c h1, h2⟩, by omega, by omega, AllHold.nil⟩
    · cases full
      · simp [setup]
      · simp only [setup, Bool.cond_true, List.mem_cons, List.not_mem_nil, or_false]
        rintro _ (rfl | rfl)
        · exact (h3 rfl).1
        · exact (h3 rfl).2
  | trellisReduce =>
    obtain ⟨c, h1, h2⟩ := h
    have hN := c.columns
    refine ⟨?_, by simp [setup], by simpa [setup] using h2⟩
    show AllHold v _
    simp only [setup, allHold_append, allHold_cons, atMost_iff, atLeast_iff]
    exact ⟨always_holds c, by omega, by omega, AllHold.nil⟩
  | rotation =>
    obtain ⟨c, h1, h2, h3, h4, h5, h6⟩ := h
    have b1 := lt_ceilDiv (by omega) h5
    refine ⟨?_, by simp [setup], by simpa [setup] using h4⟩
    show AllHold v _
    simp only [setup, List.append_assoc, List.cons_append, allHold_append, allHold_cons, atMost_iff, exactly_iff, tiles_iff]
    exact ⟨always_holds c, by omega, by omega, h3, by omega, by omega, AllHold.nil⟩

end

theorem mem_checkAll {e : Entry} : ∀ {l : List Entry}, checkAll l = true → e ∈ l → checkSite e.site e.family.setup e.cert = true
  | [], _, h => by simp at h
  | a :: l, hc, h => by
    simp only [checkAll, Bool.and_eq_true] at hc
    rcases List.mem_cons.1 h with rfl | h
    · exact hc.1
    · exact mem_checkAll hc.2 h

/-- **Every checked store stays inside its own columns**: it writes `count` elements in one row, from a column to one
at most the last. `v` is any thread of any dispatch that the engine makes: the values of the nodes, of which the first
ones are the sizes. The rows are at least as far apart as they are long, and the output has at most `2 ^ 31` elements. -/
theorem inside {l : List Entry} (hc : checkAll l = true) {e : Entry} (he : e ∈ l) {v : Nat → Nat}
    (nodes : NodesHold v e.site.nodes) (guards : ∀ g ∈ e.site.guards, Truth v g) (promise : e.family.Promise v)
    (hn : v At.columns ≤ v At.stride) (hb : v At.rows * v At.stride ≤ 2 ^ 31) : e.site.Inside v :=
  have h := promise.holds
  checkSite_sound (mem_checkAll hc he) ⟨nodes, guards, h.hyps, h.aligns, h.mults⟩ hn hb

/-- **The barriers see every byte that such a store writes.** The output starts at byte `base` and has elements of `s`
bytes; the encoder records `part base rows (stride * s) 0 (columns * s)`. -/
theorem recorded {s : Site} {v : Nat → Nat} (h : s.Inside v) (hn : v At.columns ≤ v At.stride) {base size b : Nat}
    (h1 : base + sum v s.addr * size ≤ b) (h2 : b < base + (sum v s.addr + s.count) * size) :
    UzuSpec.Hazards.In b
      (UzuSpec.Hazards.part base (v At.rows) (v At.stride * size) 0 (v At.columns * size)) := by
  obtain ⟨row, col, hr, hc, e⟩ := h
  simp only [At.rows, At.columns, At.stride] at hn ⊢
  rw [e, Nat.add_mul] at h1
  rw [e, Nat.add_assoc, Nat.add_mul, Nat.add_mul] at h2
  have m1 := Nat.mul_le_mul_right size hc
  rw [Nat.add_mul] at m1
  have m2 := Nat.mul_le_mul_right size hn
  have m3 : row * v 2 * size = row * (v 2 * size) := Nat.mul_assoc _ _ _
  have m4 : row * (v 2 * size) ≤ (v 0 - 1) * (v 2 * size) := Nat.mul_le_mul_right _ (by omega)
  have hs : 0 < v 2 * size := by omega
  refine (UzuSpec.Hazards.mem_rowsOf hs m2).2 ⟨by omega, by omega, ?_⟩
  rw [show b - (base + 0) = (b - base - row * (v 2 * size)) + v 2 * size * row by rw [Nat.mul_comm _ row]; omega,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
  omega

end UzuAir.Footprint

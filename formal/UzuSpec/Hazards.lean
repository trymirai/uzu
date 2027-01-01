import UzuSpec.Roofline
/-!
# Barriers: which dispatches may run at the same time

Model of `backends/metal/hazards.rs`. The encoder remembers the bytes read and written since the last barrier. A
dispatch that touches them in a conflicting way gets a barrier in front.

A projection made of several parts writes each part into its own columns of one output. The engine used to record such a
write as one range, from the first row to the last, so the parts seemed to overlap and ran one after another. Recording
the rows separately is safe (`no_race`), exact (`mem_expand_rows`) and enough (`parts_run_together`).
-/
namespace UzuSpec.Hazards

structure Access where
  start : Nat
  stop : Nat
  write : Bool
deriving DecidableEq, Repr

/-- Of `start ..< stop`, only the first `rowBytes` of every `stride` bytes are written. -/
structure RowWrites where
  start : Nat
  stop : Nat
  rowBytes : Nat
  stride : Nat
deriving Repr

def rowsOf (start stop rowBytes stride : Nat) : List (Nat × Nat) :=
  (List.range (Roofline.passes (stop - start) stride)).map fun i =>
    (start + i * stride, min (start + i * stride + rowBytes) stop)

/-- The ranges that an access is recorded as. -/
def expand (rows : Option RowWrites) (a : Access) : List (Nat × Nat) :=
  match rows with
  | some r => if a.write ∧ r.start = a.start ∧ r.stop = a.stop then rowsOf a.start a.stop r.rowBytes r.stride
      else if a.start < a.stop then [(a.start, a.stop)] else []
  | none => if a.start < a.stop then [(a.start, a.stop)] else []

def overlaps (q : Nat × Nat) (l : List (Nat × Nat)) : Bool := l.any fun p => decide (q.1 < p.2 ∧ p.1 < q.2)

structure State where
  reads : List (Nat × Nat)
  writes : List (Nat × Nat)

/-- The ranges of a dispatch: those it reads and those it writes. -/
structure Dispatch where
  reads : List (Nat × Nat)
  writes : List (Nat × Nat)

def dispatchOf (rows : Option RowWrites) (l : List Access) : Dispatch :=
  ⟨(l.filter (!·.write)).flatMap (expand rows), (l.filter (·.write)).flatMap (expand rows)⟩

def conflict (s : State) (d : Dispatch) : Bool :=
  (d.reads ++ d.writes).any (overlaps · s.writes) || d.writes.any (overlaps · s.reads)

/-- `Hazards::dispatch`: whether there is a barrier before it, and what is remembered after it. -/
def step (s : State) (d : Dispatch) : Bool × State :=
  if conflict s d then (true, ⟨d.reads, d.writes⟩) else (false, ⟨d.reads ++ s.reads, d.writes ++ s.writes⟩)

def run (s : State) : List Dispatch → List Bool
  | [] => []
  | d :: l => (step s d).1 :: run (step s d).2 l

/-! ## 1. Safe: no two dispatches that run together race -/

def In (b : Nat) (l : List (Nat × Nat)) : Prop := ∃ q ∈ l, q.1 ≤ b ∧ b < q.2

theorem In.append {b : Nat} {l l' : List (Nat × Nat)} : In b (l ++ l') ↔ In b l ∨ In b l' := by
  simp only [In, List.mem_append]
  constructor
  · rintro ⟨q, h | h, hq⟩
    · exact .inl ⟨q, h, hq⟩
    · exact .inr ⟨q, h, hq⟩
  · rintro (⟨q, h, hq⟩ | ⟨q, h, hq⟩)
    · exact ⟨q, .inl h, hq⟩
    · exact ⟨q, .inr h, hq⟩

theorem overlaps_of_common {b : Nat} {l l' : List (Nat × Nat)} (h : In b l) (h' : In b l') :
    l.any (overlaps · l') = true := by
  obtain ⟨q, hq, h1, h2⟩ := h
  obtain ⟨p, hp, h3, h4⟩ := h'
  refine List.any_eq_true.2 ⟨q, hq, List.any_eq_true.2 ⟨p, hp, decide_eq_true ?_⟩⟩
  omega

/-- A byte that two dispatches use and at least one of them writes. -/
def Race (d e : Dispatch) : Prop :=
  ∃ b, (In b d.writes ∧ (In b e.reads ∨ In b e.writes)) ∨ (In b d.reads ∧ In b e.writes)

/-- The state remembers all bytes of a dispatch. -/
def Remembers (s : State) (d : Dispatch) : Prop :=
  (∀ b, In b d.reads → In b s.reads) ∧ (∀ b, In b d.writes → In b s.writes)

theorem step_remembers (s : State) (d : Dispatch) : Remembers (step s d).2 d := by
  unfold step; split
  · exact ⟨fun _ h => h, fun _ h => h⟩
  · exact ⟨fun _ h => In.append.2 (.inl h), fun _ h => In.append.2 (.inl h)⟩

theorem step_keeps {s : State} {d e : Dispatch} (h : Remembers s e) (hd : (step s d).1 = false) :
    Remembers (step s d).2 e := by
  unfold step at hd ⊢; split at hd
  · cases hd
  · rename_i hc
    rw [ite_eq_right hc]
    exact ⟨fun b hb => In.append.2 (.inr (h.1 b hb)), fun b hb => In.append.2 (.inr (h.2 b hb))⟩

theorem step_no_race {s : State} {d e : Dispatch} (h : Remembers s e) (hd : (step s d).1 = false) : ¬ Race e d := by
  have hc : conflict s d = false := by
    unfold step at hd; split at hd
    · cases hd
    · rename_i hc; exact Bool.eq_false_iff.2 hc
  simp only [conflict, Bool.or_eq_false_iff] at hc
  rintro ⟨b, ⟨hw, hrw⟩ | ⟨hr, hw⟩⟩
  · have := overlaps_of_common (In.append.2 hrw) (h.2 b hw)
    rw [hc.1] at this; cases this
  · have := overlaps_of_common hw (h.1 b hr)
    rw [hc.2] at this; cases this

theorem no_race_from {s : State} {e : Dispatch} (h : Remembers s e) :
    ∀ (l : List Dispatch) (j : Nat) (hj : j < l.length), (∀ i, i ≤ j → (run s l)[i]? = some false) → ¬ Race e l[j] := by
  intro l
  induction l generalizing s with
  | nil => intro j hj; cases hj
  | cons d l ih =>
    intro j hj hb
    have h0 : (step s d).1 = false := by simpa [run] using hb 0 (Nat.zero_le _)
    cases j with
    | zero => exact step_no_race h h0
    | succ j =>
      refine ih (step_keeps h h0) j (Nat.lt_of_succ_lt_succ hj) fun i hi => ?_
      simpa [run] using hb (i + 1) (Nat.succ_le_succ hi)

/-- **Safety.** If no barrier separates two dispatches, no byte is written by one and used by the other. -/
theorem no_race {s : State} (l : List Dispatch) {i j : Nat} (hij : i < j) (hj : j < l.length)
    (none : ∀ k, i < k → k ≤ j → (run s l)[k]? = some false) : ¬ Race (l[i]'(Nat.lt_trans hij hj)) l[j] := by
  induction l generalizing s i j with
  | nil => cases hj
  | cons d l ih =>
    cases j with
    | zero => cases hij
    | succ j =>
      have hj' := Nat.lt_of_succ_lt_succ hj
      cases i with
      | zero =>
        refine no_race_from (step_remembers s d) l j hj' fun k hk => ?_
        simpa [run] using none (k + 1) (Nat.succ_pos _) (Nat.succ_le_succ hk)
      | succ i =>
        refine ih (s := (step s d).2) (Nat.lt_of_succ_lt_succ hij) hj' fun k h1 h2 => ?_
        simpa [run] using none (k + 1) (Nat.succ_lt_succ h1) (Nat.succ_le_succ h2)

/-! ## 2. Exact: the recorded rows are the written bytes -/

theorem mem_rowsOf {start stop rowBytes stride b : Nat} (hs : 0 < stride) (hr : rowBytes ≤ stride) :
    In b (rowsOf start stop rowBytes stride) ↔ start ≤ b ∧ b < stop ∧ (b - start) % stride < rowBytes := by
  constructor
  · rintro ⟨q, hq, h1, h2⟩
    simp only [rowsOf, List.mem_map] at hq
    obtain ⟨i, -, rfl⟩ := hq
    simp only at h1 h2
    have e : b - start = (b - start - i * stride) + stride * i := by rw [Nat.mul_comm stride i]; omega
    refine ⟨by omega, by omega, ?_⟩
    rw [e, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
    omega
  · rintro ⟨h1, h2, h3⟩
    have dm := Nat.div_add_mod (b - start) stride
    rw [Nat.mul_comm] at dm
    refine ⟨_, List.mem_map.2 ⟨(b - start) / stride, List.mem_range.2 ?_, rfl⟩, ?_, ?_⟩
    · have := Roofline.le_mul_passes (stop - start) hs
      refine Nat.div_lt_of_lt_mul ?_
      omega
    · show start + _ ≤ b; omega
    · show b < min _ _; omega

theorem mem_expand_rows {r : RowWrites} {a : Access} (hs : 0 < r.stride) (hr : r.rowBytes ≤ r.stride)
    (hw : a.write = true) (h1 : r.start = a.start) (h2 : r.stop = a.stop) (b : Nat) :
    In b (expand (some r) a) ↔ a.start ≤ b ∧ b < a.stop ∧ (b - a.start) % r.stride < r.rowBytes := by
  rw [expand, ite_eq_left ⟨hw, h1, h2⟩]; exact mem_rowsOf hs hr

theorem mem_expand_whole {a : Access} (b : Nat) : In b (expand none a) ↔ a.start ≤ b ∧ b < a.stop := by
  simp only [expand, In]
  split
  · simp
  · simp; omega

/-! ## 3. Enough: the parts of a projection get no barrier -/

/-- The bytes `column ..< column + width` of each row, as the engine passes them: to the end of the last row. -/
def part (base rows stride column width : Nat) : List (Nat × Nat) :=
  rowsOf (base + column) (base + column + ((rows - 1) * stride + width)) width stride

theorem mem_part {base rows stride column width b : Nat} (hs : 0 < stride) (hw : column + width ≤ stride)
    (h : In b (part base rows stride column width)) :
    base ≤ b ∧ column ≤ (b - base) % stride ∧ (b - base) % stride < column + width := by
  obtain ⟨h1, -, h3⟩ := (mem_rowsOf hs (by omega)).1 h
  have dm := Nat.div_add_mod (b - (base + column)) stride
  have e : b - base = ((b - (base + column)) % stride + column) + stride * ((b - (base + column)) / stride) := by omega
  rw [e, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
  omega

theorem not_overlaps_of_disjoint {l l' : List (Nat × Nat)} (ne : ∀ q ∈ l, q.1 < q.2) (ne' : ∀ q ∈ l', q.1 < q.2)
    (h : ∀ b, In b l → ¬ In b l') : l.any (overlaps · l') = false := by
  refine Bool.eq_false_iff.2 fun hc => ?_
  obtain ⟨q, hq, hc⟩ := List.any_eq_true.1 hc
  obtain ⟨p, hp, hc⟩ := List.any_eq_true.1 hc
  have hc := of_decide_eq_true hc
  have h1 := ne q hq
  have h2 := ne' p hp
  exact h (max q.1 p.1) ⟨q, hq, by omega, by omega⟩ ⟨p, hp, by omega, by omega⟩

theorem part_nonempty {base rows stride column width : Nat} (hs : 0 < stride) (hw : 0 < width) :
    ∀ q ∈ part base rows stride column width, q.1 < q.2 := by
  intro q hq
  simp only [part, rowsOf, List.mem_map, List.mem_range] at hq
  obtain ⟨i, hi, rfl⟩ := hq
  have hi' : i * stride < (rows - 1) * stride + width := by
    refine Nat.lt_of_not_le fun hc => ?_
    have := (Roofline.ceil_le (t := i) hs).2 (show _ ≤ stride * i by rw [Nat.mul_comm]; exact hc)
    simp only [Roofline.passes] at hi
    have e : base + column + ((rows - 1) * stride + width) - (base + column) = (rows - 1) * stride + width := by omega
    rw [e] at hi
    omega
  show _ < min _ _
  omega

/-- **No needless barrier.** Writes to disjoint columns of one output never conflict. -/
theorem parts_run_together {base rows stride c w c' w' : Nat} (hs : 0 < stride) (hw : 0 < w) (hw' : 0 < w')
    (h : c + w ≤ c') (h' : c' + w' ≤ stride) :
    (part base rows stride c' w').any (overlaps · (part base rows stride c w)) = false := by
  refine not_overlaps_of_disjoint (part_nonempty hs hw') (part_nonempty hs hw) fun b hb hb' => ?_
  have h1 := mem_part hs h' hb
  have h2 := mem_part hs (by omega) hb'
  omega

/-- Recorded as whole ranges, as before, they do as soon as there are two rows. -/
theorem parts_used_to_wait {base rows stride c w c' w' : Nat} (hr : 2 ≤ rows) (hw : 0 < w) (hw' : 0 < w')
    (h : c + w ≤ c') (h' : c' + w' ≤ stride) :
    overlaps (base + c', base + c' + ((rows - 1) * stride + w')) [(base + c, base + c + ((rows - 1) * stride + w))]
      = true := by
  have := Nat.le_mul_of_pos_left stride (show 0 < rows - 1 by omega)
  simp [overlaps]
  omega

/-! ## 4. What a barrier between them costs

Equal threadgroups of `unit` time on `cores` cores, as in section 8 of `Roofline`. -/

/-- Together two dispatches never take longer than one after the other. -/
theorem together_le (a b : Nat) {cores : Nat} (hc : 0 < cores) :
    Roofline.passes (a + b) cores ≤ Roofline.passes a cores + Roofline.passes b cores := by
  refine (Roofline.ceil_le hc).2 ?_
  have h1 := Roofline.le_mul_passes a hc
  have h2 := Roofline.le_mul_passes b hc
  rw [Nat.mul_add]; omega

/-- A small part costs a whole turn of the GPU after a barrier, and nothing if it fits into the idle cores. -/
theorem small_part_is_free {a b cores : Nat} (hc : 0 < cores) (hb : 0 < b) (fits : a + b ≤ cores * Roofline.passes a cores)
    (hb' : b ≤ cores) :
    Roofline.passes (a + b) cores = Roofline.passes a cores ∧
      Roofline.passes a cores + Roofline.passes b cores = Roofline.passes a cores + 1 := by
  refine ⟨Nat.le_antisymm ((Roofline.ceil_le hc).2 fits) ?_, ?_⟩
  · refine (Roofline.ceil_le hc).2 ?_
    have := Roofline.le_mul_passes (a + b) hc
    omega
  · have h1 : Roofline.passes b cores ≤ 1 := (Roofline.ceil_le hc).2 (by omega)
    have h2 : 0 < Roofline.passes b cores := by
      refine Nat.pos_of_ne_zero fun h => ?_
      have := Roofline.le_mul_passes b hc
      rw [h] at this; omega
    omega

end UzuSpec.Hazards

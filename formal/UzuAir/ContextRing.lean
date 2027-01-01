import UzuAir.Steps
import UzuAir.Kernels.ContextRingUpdate
import UzuSpec.ContextRing
/-!
# `context_ring_update`, as compiled

For every ring, every input and every order of the 256 threads: the compiled kernel stays inside its buffers, has no
race, and leaves the memory the one-by-one CPU update leaves.
-/
namespace UzuAir.ContextRing
open Kernels UzuSpec.ContextRing

/-- The arguments as the kernel finds them: buffer 0 is the input, 1 the ring (two header words, then the tokens),
2 and 3 hold the capacity and the input length. -/
structure Setup (size : Nat → Nat) (m : Mem) (cap n : Nat) (r : Ring) (input : Nat → Nat) : Prop where
  valid : Valid cap r
  /-- No sum of the kernel reaches `2 ^ 32`. -/
  small : 2 * cap + n ≤ 2 ^ 32
  rows : n + 256 ≤ 2 ^ 32
  size0 : 4 * n ≤ size 0
  size1 : 4 * (cap + 2) ≤ size 1
  size2 : 4 ≤ size 2
  size3 : 4 ≤ size 3
  capWord : word m 2 0 = cap
  lengthWord : word m 3 0 = n
  offset : word m 1 0 = r.offset
  length : word m 1 1 = r.length
  tokens : ∀ s, s < cap → word m 1 (s + 2) = r.tokens s
  input : ∀ i, i < n → word m 0 i = input i

def args (t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .vec [t, 0, 0]
  | _ => .undef

def begin (t : Nat) : State := enter contextRingUpdate (args t) 0 5

/-- Registers the code after the barrier still reads. -/
structure Regs (cap n : Nat) (r : Ring) (t : Nat) (ρ : Nat → Val) : Prop where
  h1 : ρ 1 = .ptr 1 0
  h6 : ρ 6 = .int t
  h7 : ρ 7 = .int r.offset
  h8 : ρ 8 = .ptr 1 4
  h9 : ρ 9 = .int r.length
  h11 : ρ 11 = .int n
  h12 : ρ 12 = .int cap

/-- The inputs thread `t` copies. -/
def mine (cap n t j : Nat) : Prop := j < n ∧ ∃ k, j = n - cap + t + 256 * k

def R1 : Bytes := fun b o => b ≠ 1 ∨ o < 8
def W1 (cap n : Nat) (r : Ring) (t : Nat) : Bytes := fun b o =>
  ∃ j, mine cap n t j ∧ span 1 (4 * (slot cap r j + 2) : Nat) 4 b o

def atBarrier (ρ : Nat → Val) : State := .run ⟨ρ, (contextRingUpdate 18).body, (contextRingUpdate 18).term, 18⟩

variable {size : Nat → Nat} {m0 : Mem} {cap n : Nat} {r : Ring} {input : Nat → Nat}

/-- Registers at the end of the loop body. -/
def bodyRegs (ρ : Nat → Val) (i cap : Nat) (r : Ring) (x n : Nat) : Nat → Val :=
  set (set (set (set (set (set (set (set (set ρ 22 (.int (r.offset + r.length + i))) 23 (.int (slot cap r i)))
    24 (.int i)) 25 (.ptr 0 ((4 * i : Nat) : Int))) 26 (.int x)) 27 (.int (slot cap r i)))
    28 (.ptr 1 ((4 * (slot cap r i + 2) : Nat) : Int))) 29 (.int (i + 256))) 30 (.int (decide (i + 256 < n)).toNat)

/-- One turn of the copy loop. -/
theorem copy_turn (S : Setup size m0 cap n r input) {t i : Nat} {ρ : Nat → Val} {m m' : Mem} {s' : State}
    (hi : mine cap n t i) (G : Regs cap n r t ρ) (h0 : ρ 0 = .ptr 0 0) (h10 : ρ 10 = .ptr 1 8)
    (h17 : ρ 17 = .int (r.offset + r.length)) (h21 : ρ 21 = .int i) (hin : word m 0 i = input i)
    (h : Run contextRingUpdate size R1 (W1 cap n r t)
      (enter contextRingUpdate (bodyRegs ρ i cap r (input i) n) 20 (if i + 256 < n then 20 else 18))
      (store m 1 (4 * (slot cap r i + 2) : Nat) 4 (input i)) s' m') :
    Run contextRingUpdate size R1 (W1 cap n r t)
      (.run ⟨ρ, (contextRingUpdate 20).body, (contextRingUpdate 20).term, 20⟩) m s' m' := by
  obtain ⟨hc, ho, hl⟩ := S.valid
  have hs := S.small
  have hr := S.rows
  have hin' := hi.1
  have hs0 := S.size0
  have hs1 := S.size1
  have hslot : slot cap r i < cap := Nat.mod_lt _ hc
  have hc0 : ¬ cap = 0 := by omega
  have h11 := G.h11
  have h12 := G.h12
  have e1 : signed i = i := by unfold signed; rw [ite_eq_left (by omega)]
  have e2 : signed (slot cap r i) = slot cap r i := by unfold signed; rw [ite_eq_left (by omega)]
  have ev : load m 0 ((4 * i : Nat) : Int) 4 = input i := hin
  have hw : r.offset + r.length + i < 2 ^ 32 := by
    have := hi.1
    omega
  simp only [contextRingUpdate]
  refine .pure (d := 22) (v := .int (r.offset + r.length + i))
    (by simp [Ins.value, Opd.eval, Bin.eval, h17, h21]; omega) ?_
  refine .pure (d := 23) (v := .int (slot cap r i))
    (by simp [Ins.value, Opd.eval, Bin.eval, set, h12, hc0, slot]) ?_
  refine .pure (d := 24) (v := .int i) (by simp [Ins.value, Opd.eval, set, h21]) ?_
  refine .pure (d := 25) (v := .ptr 0 ((4 * i : Nat) : Int))
    (by simp [Ins.value, Opd.eval, set, h0, e1]; omega) ?_
  refine .load (b := 0) (o := ((4 * i : Nat) : Int)) (by simp [Opd.eval, set]) (by unfold Fits; omega)
    (fun _ _ _ => .inl (by decide)) ?_
  rw [ev]
  refine .pure (d := 27) (v := .int (slot cap r i)) (by simp [Ins.value, Opd.eval, set]) ?_
  refine .pure (d := 28) (v := .ptr 1 ((4 * (slot cap r i + 2) : Nat) : Int))
    (by simp [Ins.value, Opd.eval, set, h10, e2]; omega) ?_
  refine .store (x := input i) (b := 1) (o := ((4 * (slot cap r i + 2) : Nat) : Int))
    (by simp [Opd.eval, set]) (by simp [Opd.eval, set]) (by unfold Fits; omega)
    (fun o' a b => ⟨i, hi, rfl, a, b⟩) ?_
  refine .pure (d := 29) (v := .int (i + 256)) (by simp [Ins.value, Opd.eval, Bin.eval, set, h21]; omega) ?_
  refine .pure (d := 30) (v := .int (decide (i + 256 < n)).toNat)
    (by simp [Ins.value, Opd.eval, Cmp.eval, set, h11]) ?_
  refine .cond (v := (decide (i + 256 < n)).toNat) (by simp [Opd.eval, set]) ?_
  by_cases hlt : i + 256 < n
  · rw [ite_eq_left hlt] at h; simpa only [bodyRegs, hlt, decide_true, Bool.toNat_true, Nat.one_ne_zero, reduceIte] using h
  · rw [ite_eq_right hlt] at h; simpa only [bodyRegs, hlt, decide_false, Bool.toNat_false, reduceIte] using h

theorem copy_loop (S : Setup size m0 cap n r input) {t : Nat} : ∀ fuel i ρ m, n - i ≤ fuel → mine cap n t i →
    Regs cap n r t ρ → ρ 0 = .ptr 0 0 → ρ 10 = .ptr 1 8 → ρ 17 = .int (r.offset + r.length) → ρ 21 = .int i →
    (∀ j, j < n → word m 0 j = input j) →
    ∃ ρ' m', Run contextRingUpdate size R1 (W1 cap n r t)
        (.run ⟨ρ, (contextRingUpdate 20).body, (contextRingUpdate 20).term, 20⟩) m (atBarrier ρ') m' ∧
      Regs cap n r t ρ' ∧
      (∀ k, i + 256 * k < n → word m' 1 (slot cap r (i + 256 * k) + 2) = input (i + 256 * k)) ∧
      (∀ s, (∀ k, i + 256 * k < n → s ≠ slot cap r (i + 256 * k)) → word m' 1 (s + 2) = word m 1 (s + 2)) := by
  intro fuel
  induction fuel with
  | zero => intro i ρ m hf hi; have := hi.1; omega
  | succ fuel ih =>
    intro i ρ m hf hi G h0 h10 h17 h21 hin
    have hin' := hi.1
    have hv : input i < 2 ^ 32 := by rw [← hin i hin']; exact word_lt ..
    have hin2 : ∀ j, j < n →
        word (store m 1 ((4 * (slot cap r i + 2) : Nat) : Int) 4 (input i)) 0 j = input j :=
      fun j hj => by rw [word_store_ne (.inl (by decide))]; exact hin j hj
    have hturn := fun s' m' => copy_turn (s' := s') (m' := m') S hi G h0 h10 h17 h21 (hin i hin')
    obtain ⟨k0, hk0⟩ := hi.2
    by_cases hlt : i + 256 < n
    · rw [ite_eq_left hlt] at hturn
      obtain ⟨ρ', m', hrun, G', hA, hB⟩ := ih (i + 256) (set (bodyRegs ρ i cap r (input i) n) 21 (.int (i + 256)))
        (store m 1 ((4 * (slot cap r i + 2) : Nat) : Int) 4 (input i)) (by omega) ⟨hlt, k0 + 1, by omega⟩
        ⟨G.h1, G.h6, G.h7, G.h8, G.h9, G.h11, G.h12⟩ h0 h10 h17 rfl hin2
      refine ⟨ρ', m', hturn _ _ hrun, G', fun k hk => ?_, fun s hsn => ?_⟩
      · cases k with
        | zero =>
          simp only [Nat.mul_zero, Nat.add_zero]
          rw [hB _ (fun k hk' e => ?_), word_store _ _ _ _ hv]
          have := window_no_race (cap := cap) (r := r) (n := n) (i := i) (j := i + 256 + 256 * k)
            (by omega) hin' (by omega) hk' e
          omega
        | succ k =>
          have := hA k (by omega)
          rw [show i + 256 * (k + 1) = i + 256 + 256 * k by omega]; exact this
      · have e0 : ∀ k, i + 256 + 256 * k = i + 256 * (k + 1) := fun k => by omega
        have h0 : s ≠ slot cap r i := hsn 0 (by omega)
        refine (hB s (fun k hk => ?_)).trans (word_store_ne (.inr (by omega)))
        rw [e0] at hk ⊢; exact hsn (k + 1) hk
    · rw [ite_eq_right hlt] at hturn
      refine ⟨_, _, hturn _ _ (.refl _ _), ⟨G.h1, G.h6, G.h7, G.h8, G.h9, G.h11, G.h12⟩, fun k hk => ?_, fun s hsn => ?_⟩
      · obtain rfl : k = 0 := by omega
        exact word_store _ _ _ _ hv
      · exact word_store_ne (.inr (by have := hsn 0 (by omega); simp at this; omega))

/-- **First phase.** Every thread copies its inputs and comes to the barrier. -/
theorem phase1 (S : Setup size m0 cap n r input) {t : Nat} (ht : t < 256) :
    ∃ ρ' m', Run contextRingUpdate size R1 (W1 cap n r t) (begin t) m0 (atBarrier ρ') m' ∧ Regs cap n r t ρ' ∧
      ∀ j, mine cap n t j → word m' 1 (slot cap r j + 2) = input j := by
  obtain ⟨hc, ho, hl⟩ := S.valid
  have hs := S.small
  have hr := S.rows
  have hs1 := S.size1
  have v7 : load m0 1 0 4 = r.offset := S.offset
  have v9 : load m0 1 4 4 = r.length := S.length
  have v11 : load m0 3 0 4 = n := S.lengthWord
  have v12 : load m0 2 0 4 = cap := S.capWord
  let ρ : Nat → Val := set (set (set (set (set (set (set (set (set (set (args t) 6 (.int t)) 7 (.int r.offset))
    8 (.ptr 1 4)) 9 (.int r.length)) 10 (.ptr 1 8)) 11 (.int n)) 12 (.int cap)) 13 (.int (n - cap)))
    14 (.int (n - cap + t))) 15 (.int (decide (n - cap + t < n)).toNat)
  have first : ∀ s' m', Run contextRingUpdate size R1 (W1 cap n r t)
      (enter contextRingUpdate ρ 5 (if n - cap + t < n then 16 else 18)) m0 s' m' →
      Run contextRingUpdate size R1 (W1 cap n r t) (begin t) m0 s' m' := by
    intro s' m' h
    simp only [begin, enter, contextRingUpdate, List.foldl_nil]
    refine .pure (d := 6) (v := .int t) (by simp [Ins.value, Opd.eval, args]) ?_
    refine .load (b := 1) (o := 0) (by simp [Opd.eval, set, args]) (by unfold Fits; omega)
      (fun _ _ _ => .inr (by omega)) ?_
    rw [v7]
    refine .pure (d := 8) (v := .ptr 1 4) (by simp [Ins.value, Opd.eval, set, args, signed]) ?_
    refine .load (b := 1) (o := 4) (by simp [Opd.eval, set]) (by unfold Fits; omega)
      (fun _ _ _ => .inr (by omega)) ?_
    rw [v9]
    refine .pure (d := 10) (v := .ptr 1 8) (by simp [Ins.value, Opd.eval, set, args, signed]) ?_
    refine .load (b := 3) (o := 0) (by simp [Opd.eval, set, args]) (by have := S.size3; unfold Fits; omega)
      (fun _ _ _ => .inl (by decide)) ?_
    rw [v11]
    refine .load (b := 2) (o := 0) (by simp [Opd.eval, set, args]) (by have := S.size2; unfold Fits; omega)
      (fun _ _ _ => .inl (by decide)) ?_
    rw [v12]
    refine .pure (d := 13) (v := .int (n - cap)) (by simp [Ins.value, Opd.eval, Bin.eval, set]) ?_
    refine .pure (d := 14) (v := .int (n - cap + t)) (by simp [Ins.value, Opd.eval, Bin.eval, set]; omega) ?_
    refine .pure (d := 15) (v := .int (decide (n - cap + t < n)).toNat)
      (by simp [Ins.value, Opd.eval, Cmp.eval, set]) ?_
    refine .cond (v := (decide (n - cap + t < n)).toNat) (by simp [Opd.eval, set]) ?_
    by_cases hlt : n - cap + t < n
    · rw [ite_eq_left hlt] at h; simpa only [ρ, hlt, decide_true, Bool.toNat_true, Nat.one_ne_zero, reduceIte] using h
    · rw [ite_eq_right hlt] at h; simpa only [ρ, hlt, decide_false, Bool.toNat_false, reduceIte] using h
  by_cases hlt : n - cap + t < n
  · rw [ite_eq_left hlt] at first
    obtain ⟨ρ', m', hrun, G', hA, _⟩ := copy_loop S (t := t) n (n - cap + t)
      (set (set ρ 17 (.int (r.offset + r.length))) 21 (.int (n - cap + t))) m0 (by omega) ⟨hlt, 0, by omega⟩
      ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ rfl rfl rfl rfl S.input
    refine ⟨ρ', m', first _ _ ?_, G', ?_⟩
    · simp only [enter, contextRingUpdate, List.foldl_nil]
      refine .pure (d := 17) (v := .int (r.offset + r.length))
        (by simp [ρ, Ins.value, Opd.eval, Bin.eval, set]; omega) ?_
      exact .br hrun
    · rintro j ⟨hj, k, rfl⟩; exact hA k hj
  · rw [ite_eq_right hlt] at first
    refine ⟨_, _, first _ _ (.refl _ _), ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, ?_⟩
    rintro j ⟨hj, k, rfl⟩; omega

def W2 (t : Nat) : Bytes := fun b o => t = 0 ∧ b = 1 ∧ 0 ≤ o ∧ o < 8
def R2 : Bytes := fun _ _ => False

/-- **Second phase.** Thread 0 writes the header; the others finish. -/
theorem phase2 (S : Setup size m0 cap n r input) {t : Nat} {ρ : Nat → Val} {m : Mem} (G : Regs cap n r t ρ) :
    ∃ m', Run contextRingUpdate size R2 (W2 t) (pass (atBarrier ρ)) m .done m' ∧
      (t = 0 → word m' 1 0 = batchOffset cap r n ∧ word m' 1 1 = batchLength cap r n) := by
  obtain ⟨hc, ho, hl⟩ := S.valid
  have hs := S.small
  have hs1 := S.size1
  obtain ⟨h1, h6, h7, h8, h9, h11, h12⟩ := G
  have hc0 : ¬ cap = 0 := by omega
  simp only [atBarrier, contextRingUpdate, pass]
  by_cases h0 : t = 0
  · subst h0
    have hlast : ∀ ρ2, ρ2 1 = .ptr 1 0 → ρ2 8 = .ptr 1 4 → ρ2 40 = .int (batchOffset cap r n) →
        ρ2 33 = .int (batchLength cap r n) →
        Run contextRingUpdate size R2 (W2 0) (.run ⟨ρ2, (contextRingUpdate 39).body, (contextRingUpdate 39).term, 39⟩) m
          .done (store (store m 1 (4 * 0 : Nat) 4 (batchOffset cap r n)) 1 (4 * 1 : Nat) 4 (batchLength cap r n)) := by
      intro ρ2 a1 a8 a40 a33
      simp only [contextRingUpdate]
      refine .store (x := batchOffset cap r n) (b := 1) (o := (4 * 0 : Nat)) (by simp [Opd.eval, a40])
        (by simp [Opd.eval, a1]) (by unfold Fits; omega) (fun _ _ _ => ⟨rfl, rfl, by omega, by omega⟩) ?_
      refine .store (x := batchLength cap r n) (b := 1) (o := (4 * 1 : Nat)) (by simp [Opd.eval, a33])
        (by simp [Opd.eval, a8]) (by unfold Fits; omega) (fun _ _ _ => ⟨rfl, rfl, by omega, by omega⟩) ?_
      refine .br ?_
      simp only [enter, contextRingUpdate, List.foldl_nil]
      exact .ret
    have hbo : batchOffset cap r n < cap := by
      unfold batchOffset; split
      · exact Nat.mod_lt _ hc
      · exact ho
    refine ⟨store (store m 1 (4 * 0 : Nat) 4 (batchOffset cap r n)) 1 (4 * 1 : Nat) 4 (batchLength cap r n), ?_,
      fun _ => ⟨?_, word_store _ _ _ _ (by unfold batchLength; omega)⟩⟩
    rotate_left
    · rw [word_store_ne (.inr (by decide)), word_store _ _ _ _ (by omega)]
    refine .pure (d := 19) (v := .int 1) (by simp [Ins.value, Opd.eval, Cmp.eval, h6]) ?_
    refine .cond (v := 1) (by simp [Opd.eval, set]) ?_
    simp only [Nat.one_ne_zero, reduceIte, enter, contextRingUpdate, List.foldl_nil]
    refine .pure (d := 32) (v := .int (r.length + n))
      (by simp [Ins.value, Opd.eval, Bin.eval, set, h11, h9]; omega) ?_
    refine .pure (d := 33) (v := .int (batchLength cap r n))
      (by simp [Ins.value, Opd.eval, Bin.eval, set, h12, batchLength]) ?_
    refine .pure (d := 34) (v := .int (decide (cap < r.length + n)).toNat)
      (by simp [Ins.value, Opd.eval, Cmp.eval, set, h12]) ?_
    refine .cond (v := (decide (cap < r.length + n)).toNat) (by simp [Opd.eval, set]) ?_
    by_cases hlt : cap < r.length + n
    · simp only [hlt, decide_true, Bool.toNat_true, Nat.one_ne_zero, reduceIte, enter, contextRingUpdate,
        List.foldl_nil]
      refine .pure (d := 36) (v := .int (r.offset + (r.length + n)))
        (by simp [Ins.value, Opd.eval, Bin.eval, set, h7]; omega) ?_
      refine .pure (d := 37) (v := .int (r.offset + (r.length + n) - cap))
        (by simp [Ins.value, Opd.eval, Bin.eval, set, h12]; omega) ?_
      refine .pure (d := 38) (v := .int (batchOffset cap r n))
        (by simp [Ins.value, Opd.eval, Bin.eval, set, h12, hc0, batchOffset, hlt]) ?_
      refine .br (hlast _ ?_ ?_ ?_ ?_) <;> simp [contextRingUpdate, set, Opd.eval, h1, h8]
    · simp only [hlt, decide_false, Bool.toNat_false, reduceIte]
      refine hlast _ ?_ ?_ ?_ ?_ <;> simp [contextRingUpdate, set, Opd.eval, h1, h7, h8, batchOffset, hlt]
  · refine ⟨m, ?_, fun h => absurd h h0⟩
    refine .pure (d := 19) (v := .int 0) (by simp [Ins.value, Opd.eval, Cmp.eval, h6, h0]) ?_
    refine .cond (v := 0) (by simp [Opd.eval, set]) ?_
    simp only [reduceIte, enter, contextRingUpdate, List.foldl_nil]
    exact .ret

/-- When the input fills the ring, the window covers every slot. -/
theorem window_covers {s : Nat} (hc : 0 < cap) (hs : s < cap) (hn : cap ≤ n) :
    ∃ i, n - cap ≤ i ∧ i < n ∧ slot cap r i = s := by
  have hq := Nat.mod_lt (r.offset + r.length + (n - cap)) hc
  have hd := Nat.div_add_mod (r.offset + r.length + (n - cap)) cap
  generalize (r.offset + r.length + (n - cap)) % cap = q at *
  generalize (r.offset + r.length + (n - cap)) / cap = d at *
  by_cases h : q ≤ s
  · refine ⟨n - cap + (s - q), by omega, by omega, ?_⟩
    unfold slot
    rw [show r.offset + r.length + (n - cap + (s - q)) = s + cap * d by omega, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt hs]
  · refine ⟨n - cap + (s + cap - q), by omega, by omega, ?_⟩
    unfold slot
    rw [show r.offset + r.length + (n - cap + (s + cap - q)) = s + cap * (d + 1) by rw [Nat.mul_succ]; omega,
      Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hs]

theorem disjoint1 :
    Disjoint (n := 256) (fun _ => R1) (fun t => W1 cap n r t) := by
  rintro t u htu b o ⟨j, ⟨hj, k, hk⟩, rfl, h1, h2⟩
  refine ⟨?_, ?_⟩
  · rintro ⟨j', ⟨hj', k', hk'⟩, _, h3, h4⟩
    have e : slot cap r j = slot cap r j' := by omega
    have := window_no_race (cap := cap) (r := r) (n := n) (i := j) (j := j') (by omega) hj (by omega) hj' e
    exact htu (Fin.ext (by have := t.isLt; have := u.isLt; omega))
  · rintro (h | h)
    · exact h rfl
    · omega

/-- The memory a CPU update would leave: the ring after pushing the inputs one by one, the input unchanged. -/
def Updated (m : Mem) (cap n : Nat) (r : Ring) (input : Nat → Nat) : Prop :=
  word m 1 0 = (pushes cap r input n).offset ∧ word m 1 1 = (pushes cap r input n).length ∧
  (∀ s, s < cap → word m 1 (s + 2) = (pushes cap r input n).tokens s) ∧ (∀ i, i < n → word m 0 i = input i)

def start (m : Mem) : Config 256 := { threads := fun t => begin t, mem := m }

theorem good (S : Setup size m0 cap n r input) :
    Good contextRingUpdate size (fun m => Updated m cap n r input) (start m0).threads m0 := by
  have h1 := fun t : Fin 256 => phase1 S t.isLt
  obtain ⟨ρ, h1⟩ := Classical.skolem.mp h1
  obtain ⟨m1, h1⟩ := Classical.skolem.mp h1
  have hrun := fun t => (h1 t).1
  have G := fun t => (h1 t).2.1
  have hA := fun t => (h1 t).2.2
  refine .phase (fun _ => R1) (fun t => W1 cap n r t) (fun t => atBarrier (ρ t)) m1 (by decide) disjoint1 hrun
    (fun _ => trivial) (fun mid hmid => ?_)
  have h2 := fun t : Fin 256 => phase2 S (m := mid) (G t)
  obtain ⟨m2, h2⟩ := Classical.skolem.mp h2
  have hrun2 := fun t => (h2 t).1
  have hB := fun t => (h2 t).2
  refine .last (fun _ => R2) (fun t => W2 t) m2 ?_ hrun2 (fun m hm => ?_)
  · rintro t u htu b o ⟨ht, _⟩
    exact ⟨fun h => htu (Fin.ext (by rw [ht, h.1])), id⟩
  have hhead := hB 0 rfl
  have hout : ∀ s, word m 1 (s + 2) = word mid 1 (s + 2) := fun s =>
    word_congr fun o a b => hm.rest 1 o (fun t h => by have := h.2.2.2; omega)
  refine ⟨?_, ?_, fun s hs => ?_, fun i hi => ?_⟩
  · rw [(header_eq S.valid input n).2, ← hhead.1]
    exact word_congr fun o a b => hm.written 0 1 o ⟨rfl, rfl, by omega, by omega⟩
  · rw [(header_eq S.valid input n).1, ← hhead.2]
    exact word_congr fun o a b => hm.written 0 1 o ⟨rfl, rfl, by omega, by omega⟩
  · rw [hout]
    by_cases hit : ∃ i, n - cap ≤ i ∧ i < n ∧ slot cap r i = s
    · obtain ⟨i, hi1, hi2, rfl⟩ := hit
      have hmine : mine cap n ((i - (n - cap)) % 256) i := ⟨hi2, (i - (n - cap)) / 256, by omega⟩
      rw [window_value S.valid input hi1 hi2, ← hA ⟨(i - (n - cap)) % 256, Nat.mod_lt _ (by decide)⟩ i hmine]
      exact word_congr fun o a b => hmid.written ⟨_, _⟩ 1 o ⟨i, hmine, rfl, by omega, by omega⟩
    · have hn : n ≤ cap := Decidable.byContradiction fun h => hit (window_covers S.valid.1 hs (by omega))
      rw [outside_value S.valid input (fun i a b e => hit ⟨i, a, b, e.symm⟩) hn, ← S.tokens s hs]
      refine word_congr fun o a b => hmid.rest 1 o ?_
      rintro t ⟨j, ⟨hj, k, hk⟩, _, c, d⟩
      exact hit ⟨j, by omega, hj, by omega⟩
  · rw [← S.input i hi]
    refine (word_congr fun o _ _ => hm.rest 0 o (fun t h => ?_)).trans
      (word_congr fun o _ _ => hmid.rest 0 o (fun t h => ?_))
    · exact absurd h.2.1 (by decide)
    · obtain ⟨_, _, h, _⟩ := h; exact absurd h (by decide)

/-- **The compiled kernel is right for every size and every order of the threads.** Nothing the group can reach is a
failure: a thread that is not finished and not at the barrier can go on, so it never leaves a buffer, divides by zero
or misuses a pointer. When nobody can go on, all wait at the barrier, and then pass it, or all are done, and then the
ring is the one the CPU leaves. -/
theorem correct (S : Setup size m0 cap n r input) {c : Config 256} (h : Reach contextRingUpdate size (start m0) c) :
    (∀ t, ¬ Stopped (c.threads t) → ∃ s m, step contextRingUpdate size (c.threads t) c.mem = some (s, m)) ∧
    ((∀ t, Stopped (c.threads t)) → (∀ t, AtBarrier (c.threads t)) ∨
      (∀ t, c.threads t = .done) ∧ Updated c.mem cap n r input) :=
  (good S).correct h

/-- The barrier of this kernel orders the threads only. That is enough for what is written before it: no thread reads
or overwrites that later. Still assumed: thread 0 writes the header after the others have read it. -/
theorem quiet : Quiet (n := 256) (fun t => W1 cap n r t) (fun _ => R2) (fun t => W2 t) := by
  rintro t u _ b o ⟨j, _, _, h, _⟩
  exact ⟨id, fun h' => by have := h'.2.2.2; omega⟩

end UzuAir.ContextRing

import UzuAir.Steps
import UzuAir.Kernels.PrepareInterleavedRows16
import UzuAir.Kernels.PrepareInterleavedRows48
import UzuAir.Kernels.PrepareInterleavedRows96
import UzuSpec.InterleavedRows
/-!
# `prepare_interleaved_rows`, as compiled

The kernel permutes the only copy of a model's weights in place: 1024 threads read a strip into registers, wait, and
write it back in the new order. For every width a compiled variant covers, every strip and every order of the threads:
it stays inside its buffers, has no race, leaves the permutation the model defines and touches nothing else.
-/
namespace UzuAir.InterleavedRows
open Kernels UzuSpec.InterleavedRows

/-- The three compiled variants differ in the number of words a thread carries. -/
def kernel (V : Nat) : Fn
  | 5 => prepareInterleavedRows16 5
  | 16 => prepareInterleavedRows16 16
  | 17 => prepareInterleavedRows16 17
  | 22 => prepareInterleavedRows16 22
  | 36 => { phis := [], body := [.nowrap 37 .add 31 (.reg 18) (.lit 1), .cmp 38 .eq (.reg 37) (.lit V)],
            term := .cond (.reg 38) 16 17 }
  | 39 => prepareInterleavedRows16 39
  | 44 => prepareInterleavedRows16 44
  | 50 => { phis := [], body := [.nowrap 51 .add 31 (.reg 40) (.lit 1), .cmp 52 .eq (.reg 51) (.lit V)],
            term := .cond (.reg 52) 53 39 }
  | 53 => prepareInterleavedRows16 53
  | _ => { phis := [], body := [.load 0 1 (.lit 0)], term := .ret }

theorem kernel16 : prepareInterleavedRows16 = kernel 16 := by
  funext l; unfold kernel; split <;> first | rfl | (unfold prepareInterleavedRows16; split <;> first | rfl | contradiction)
theorem kernel48 : prepareInterleavedRows48 = kernel 48 := by
  funext l; unfold kernel; split <;> first | rfl | (unfold prepareInterleavedRows48; split <;> first | rfl | contradiction)
theorem kernel96 : prepareInterleavedRows96 = kernel 96 := by
  funext l; unfold kernel; split <;> first | rfl | (unfold prepareInterleavedRows96; split <;> first | rfl | contradiction)

/-- Buffer 0 holds the weights and 1 the words in a row; `10 + t` is the private memory of thread `t`. -/
structure Setup (size : Nat → Nat) (m : Mem) (V rw strip : Nat) : Prop where
  rowWords : word m 1 0 = rw
  size1 : 4 ≤ size 1
  /-- The strip is inside the weights, which are smaller than `2 ^ 63` bytes. -/
  inside : 4 * (32 * rw * (strip + 1)) ≤ size 0
  size0 : size 0 < 2 ^ 63
  words : 32 * rw < 2 ^ 32
  strip : strip < 2 ^ 32
  /-- The variant carries the whole strip. -/
  fits : 32 * rw ≤ 1024 * V
  variant : V ≤ 96
  positive : 0 < V
  priv : ∀ t, t < 1024 → size (10 + t) = 4 * V

def args (strip t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .vec [strip, 0, 0]
  | 4 => .vec [t, 0, 0]
  | 6 => .ptr (10 + t) 0
  | _ => .undef

def begin (V strip t : Nat) : State := enter (kernel V) (args strip t) 0 5

/-- First word of the strip. -/
def base (rw strip : Nat) : Nat := 32 * rw * strip

/-- The bytes of the strip. -/
def Strip (rw strip : Nat) : Bytes := fun b o =>
  b = 0 ∧ (4 * base rw strip : Nat) ≤ o ∧ o < (4 * (base rw strip + 32 * rw) : Nat)

def R1 (rw strip t : Nat) : Bytes := fun b o => Strip rw strip b o ∨ b = 1 ∨ b = 10 + t
def W1 (t : Nat) : Bytes := fun b _ => b = 10 + t
def R2 (t : Nat) : Bytes := fun b _ => b = 10 + t
/-- Thread `t` writes the words with its own remainder. -/
def W2 (rw strip t : Nat) : Bytes := fun b o =>
  ∃ q, 1024 * q + t < 32 * rw ∧ span 0 (4 * (base rw strip + (1024 * q + t)) : Nat) 4 b o

structure Regs (rw strip t : Nat) (ρ : Nat → Val) : Prop where
  h6 : ρ 6 = .ptr (10 + t) 0
  h8 : ρ 8 = .int t
  h9 : ρ 9 = .int rw
  h10 : ρ 10 = .int (32 * rw)
  h14 : ρ 14 = .ptr 0 ((4 * base rw strip : Nat) : Int)

/-- The kernel's bit operations compute the row of the model. -/
theorem row_bits (x : Nat) : (x * 8 % 2 ^ 32 &&& 24) ||| (x / 4 &&& 7) = sourceRow x := by
  have a : x * 8 % 2 ^ 32 &&& 24 = (x % 32 * 8) % 32 &&& 24 := by
    have h1 := Nat.and_mod_two_pow (a := x * 8 % 2 ^ 32) (b := 24) (n := 5)
    have h2 : x * 8 % 2 ^ 32 &&& 24 ≤ 24 := Nat.and_le_right
    rw [Nat.mod_eq_of_lt (by omega)] at h1
    rw [h1]; congr 1; omega
  have b : x / 4 &&& 7 = x % 32 / 4 := by
    rw [show 7 = 2 ^ 3 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]; omega
  have key : ∀ y < 32, (y * 8 % 32 &&& 24) ||| (y / 4) = y % 4 * 8 + y / 4 := by decide
  rw [a, b, key _ (Nat.mod_lt _ (by decide))]; rfl

variable {size : Nat → Nat} {m0 : Mem} {V rw strip t : Nat}

/-- Everything a thread has read after `k` turns. -/
def Loaded (m0 m : Mem) (rw strip t k : Nat) : Prop :=
  ∀ q, q < k → 1024 * q + t < 32 * rw → word m (10 + t) q = word m0 0 (base rw strip + source rw (1024 * q + t))

theorem step_index (S : Setup size m0 V rw strip) (ht : t < 1024) {k : Nat} (hk : k < V) :
    (k * 1024 + t) % 2 ^ 32 = 1024 * k + t := by
  have := S.variant; omega

/-- The end of a turn of the first loop. -/
theorem load_next (S : Setup size m0 V rw strip) {ρ : Nat → Val} {m m' : Mem} {s' : State} {k : Nat} (hk : k < V)
    (h18 : ρ 18 = .int k)
    (h : Run (kernel V) size (R1 rw strip t) (W1 t) (enter (kernel V) (set (set ρ 37 (.int (k + 1))) 38
      (.int (decide (k + 1 = V)).toNat)) 36 (if k + 1 = V then 16 else 17)) m s' m') :
    Run (kernel V) size (R1 rw strip t) (W1 t) (enter (kernel V) ρ b 36) m s' m' := by
  have := S.variant
  simp only [enter, kernel, List.foldl_nil]
  refine .pure (d := 37) (v := .int (k + 1))
    (by simp [Ins.value, Opd.eval, Bin.exact, h18]; omega) ?_
  refine .pure (d := 38) (v := .int (decide (k + 1 = V)).toNat)
    (by simp [Ins.value, Opd.eval, Cmp.eval, set]; rfl) ?_
  refine .cond (v := (decide (k + 1 = V)).toNat) (by simp [Opd.eval, set]) ?_
  by_cases e : k + 1 = V <;> simpa only [e, decide_true, decide_false, Bool.toNat_true, Bool.toNat_false,
    Nat.one_ne_zero, reduceIte] using h

theorem bounds (S : Setup size m0 V rw strip) {i : Nat} (hi : i < 32 * rw) :
    4 * (base rw strip + i) + 4 ≤ size 0 ∧ 4 * (base rw strip + i) + 4 ≤ 2 ^ 63 := by
  have h := S.inside
  have := S.size0
  rw [Nat.mul_succ] at h
  unfold base; omega

def at17 (V : Nat) (ρ : Nat → Val) : State := .run ⟨ρ, (kernel V 17).body, (kernel V 17).term, 17⟩
def atBarrier (V : Nat) (ρ : Nat → Val) : State := .run ⟨ρ, (kernel V 16).body, (kernel V 16).term, 16⟩

/-- The barrier orders the memory the codes are in. -/
theorem ordered (V : Nat) (ρ : Nat → Val) : AtBarrier (atBarrier V ρ) := (rfl : 1 % 2 = 1)

theorem load_loop (S : Setup size m0 V rw strip) (ht : t < 1024) : ∀ fuel k ρ m, V - k ≤ fuel → k < V →
    Regs rw strip t ρ → ρ 18 = .int k → (∀ o, m 0 o = m0 0 o) → Loaded m0 m rw strip t k →
    ∃ ρ' m', Run (kernel V) size (R1 rw strip t) (W1 t) (at17 V ρ) m (atBarrier V ρ') m' ∧ Regs rw strip t ρ' ∧
      Loaded m0 m' rw strip t V := by
  intro fuel
  induction fuel with
  | zero => intro k ρ m hf hk; omega
  | succ fuel ih =>
    intro k ρ m hf hk G h18 hm hL
    have hV := S.variant
    have hw := S.words
    have hp := S.priv t ht
    obtain ⟨h6, h8, h9, h10, h14⟩ := G
    -- The rest of the run, from block 36 on.
    have next : ∀ (ρ2 : Nat → Val) (m2 : Mem) (b : Nat), Regs rw strip t ρ2 → ρ2 18 = .int k →
        (∀ o, m2 0 o = m0 0 o) → Loaded m0 m2 rw strip t (k + 1) →
        ∃ ρ' m', Run (kernel V) size (R1 rw strip t) (W1 t) (enter (kernel V) ρ2 b 36) m2 (atBarrier V ρ') m' ∧
          Regs rw strip t ρ' ∧ Loaded m0 m' rw strip t V := by
      intro ρ2 m2 b G2 h18' hm2 hL2
      have hn := fun s' m' => load_next (b := b) (t := t) (m := m2) (s' := s') (m' := m') S hk h18'
      by_cases e : k + 1 = V
      · rw [ite_eq_left e] at hn
        exact ⟨_, _, hn _ _ (.refl _ _), ⟨G2.h6, G2.h8, G2.h9, G2.h10, G2.h14⟩, e ▸ hL2⟩
      · rw [ite_eq_right e] at hn
        obtain ⟨ρ', m', hr, G', hL'⟩ := ih (k + 1) (set (set (set ρ2 37 (.int (k + 1))) 38
          (.int (decide (k + 1 = V)).toNat)) 18 (.int (k + 1))) m2 (by omega) (by omega)
          ⟨G2.h6, G2.h8, G2.h9, G2.h10, G2.h14⟩ rfl hm2 hL2
        exact ⟨ρ', m', hn _ _ hr, G', hL'⟩
    have first : ∀ s' m', Run (kernel V) size (R1 rw strip t) (W1 t) (enter (kernel V) (set (set (set ρ 19 (.int (k * 1024)))
        20 (.int (1024 * k + t))) 21 (.int (decide (1024 * k + t < 32 * rw)).toNat)) 17
        (if 1024 * k + t < 32 * rw then 22 else 36)) m s' m' →
        Run (kernel V) size (R1 rw strip t) (W1 t) (at17 V ρ) m s' m' := by
      intro s' m' h
      simp only [at17, kernel, prepareInterleavedRows16]
      refine .pure (d := 19) (v := .int (k * 1024)) (by simp [Ins.value, Opd.eval, Bin.exact, h18]; omega) ?_
      refine .pure (d := 20) (v := .int (1024 * k + t)) (by simp [Ins.value, Opd.eval, Bin.eval, set, h8]; omega) ?_
      refine .pure (d := 21) (v := .int (decide (1024 * k + t < 32 * rw)).toNat)
        (by simp [Ins.value, Opd.eval, Cmp.eval, set, h10]) ?_
      refine .cond (v := (decide (1024 * k + t < 32 * rw)).toNat) (by simp [Opd.eval, set]) ?_
      by_cases e : 1024 * k + t < 32 * rw <;> simpa only [e, decide_true, decide_false, Bool.toNat_true,
        Bool.toNat_false, Nat.one_ne_zero, reduceIte] using h
    by_cases hlt : 1024 * k + t < 32 * rw
    · rw [ite_eq_left hlt] at first
      have hsrc := source_lt hlt
      have hb := bounds S hsrc
      have hs : sourceRow (1024 * k + t) * rw + (1024 * k + t) / 32 = source rw (1024 * k + t) := rfl
      have hbits := row_bits (1024 * k + t)
      generalize hx : source rw (1024 * k + t) = src at *
      have e1 : signed src = src := by unfold signed; rw [ite_eq_left (by omega)]
      have e2 : signed k = k := by unfold signed; rw [ite_eq_left (by omega)]
      have ev : load m 0 ((4 * (base rw strip + src) : Nat) : Int) 4 = word m0 0 (base rw strip + src) :=
        word_congr fun o _ _ => hm o
      have hv := word_lt m0 0 (base rw strip + src)
      generalize hy : word m0 0 (base rw strip + src) = y at *
      obtain ⟨ρ', m', hr, G', hL'⟩ := next
        (set (set (set (set (set (set (set (set (set (set (set (set (set (set (set (set ρ 19 (.int (k * 1024)))
          20 (.int (1024 * k + t))) 21 (.int (decide (1024 * k + t < 32 * rw)).toNat))
          23 (.int ((1024 * k + t) * 8 % 2 ^ 32))) 24 (.int ((1024 * k + t) * 8 % 2 ^ 32 &&& 24)))
          25 (.int ((1024 * k + t) / 4))) 26 (.int ((1024 * k + t) / 4 &&& 7))) 27 (.int (sourceRow (1024 * k + t))))
          28 (.int (sourceRow (1024 * k + t) * rw))) 29 (.int ((1024 * k + t) / 32))) 30 (.int src)) 31 (.int src))
          32 (.ptr 0 ((4 * (base rw strip + src) : Nat) : Int))) 33 (.int y)) 34 (.int k))
          35 (.ptr (10 + t) ((4 * k : Nat) : Int)))
        (store m (10 + t) ((4 * k : Nat) : Int) 4 y) 22 ⟨h6, h8, h9, h10, h14⟩ h18
        (fun o => by simp only [store]; rw [ite_eq_right (by omega)]; exact hm o)
        (fun q hq hq' => by
          by_cases e : q = k
          · subst e; rw [word_store _ _ _ _ hv, hx, hy]
          · rw [word_store_ne (.inr e)]; exact hL q (by omega) hq')
      refine ⟨ρ', m', first _ _ ?_, G', hL'⟩
      simp only [enter, kernel, prepareInterleavedRows16, List.foldl_nil]
      refine .pure (d := 23) (v := .int ((1024 * k + t) * 8 % 2 ^ 32)) (by simp [Ins.value, Opd.eval, Bin.eval, set]) ?_
      refine .pure (d := 24) (v := .int ((1024 * k + t) * 8 % 2 ^ 32 &&& 24))
        (by simp [Ins.value, Opd.eval, Bin.eval, set]) ?_
      refine .pure (d := 25) (v := .int ((1024 * k + t) / 4)) (by simp [Ins.value, Opd.eval, Bin.eval, set]) ?_
      refine .pure (d := 26) (v := .int ((1024 * k + t) / 4 &&& 7)) (by simp [Ins.value, Opd.eval, Bin.eval, set]) ?_
      refine .pure (d := 27) (v := .int (sourceRow (1024 * k + t)))
        (by simp only [Ins.value, Opd.eval, Bin.eval, set, Nat.reduceEqDiff, reduceIte, hbits, Option.map_some]) ?_
      refine .pure (d := 28) (v := .int (sourceRow (1024 * k + t) * rw))
        (by simp [Ins.value, Opd.eval, Bin.eval, set, h9]; omega) ?_
      refine .pure (d := 29) (v := .int ((1024 * k + t) / 32)) (by simp [Ins.value, Opd.eval, Bin.eval, set]) ?_
      refine .pure (d := 30) (v := .int src) (by simp [Ins.value, Opd.eval, Bin.eval, set]; omega) ?_
      refine .pure (d := 31) (v := .int src) (by simp [Ins.value, Opd.eval, set]) ?_
      refine .pure (d := 32) (v := .ptr 0 ((4 * (base rw strip + src) : Nat) : Int))
        (by simp [Ins.value, Opd.eval, set, h14, e1]; omega) ?_
      refine .load (b := 0) (o := ((4 * (base rw strip + src) : Nat) : Int)) (by simp [Opd.eval, set])
        (by unfold Fits; omega) (fun _ _ _ => .inl ⟨rfl, by omega, by omega⟩) ?_
      rw [ev]
      refine .pure (d := 34) (v := .int k) (by simp [Ins.value, Opd.eval, set, h18]) ?_
      refine .pure (d := 35) (v := .ptr (10 + t) ((4 * k : Nat) : Int))
        (by simp [Ins.value, Opd.eval, set, h6, e2]; omega) ?_
      refine .store (x := y) (b := 10 + t) (o := ((4 * k : Nat) : Int)) (by simp [Opd.eval, set])
        (by simp [Opd.eval, set]) (by unfold Fits; omega) (fun _ _ _ => rfl) ?_
      exact .br hr
    · rw [ite_eq_right hlt] at first
      obtain ⟨ρ', m', hr, G', hL'⟩ := next (set (set (set ρ 19 (.int (k * 1024)))
        20 (.int (1024 * k + t))) 21 (.int (decide (1024 * k + t < 32 * rw)).toNat)) m 17 ⟨h6, h8, h9, h10, h14⟩ h18 hm
        (fun q hq hq' => hL q (by have : q ≠ k := fun e => hlt (e ▸ hq'); omega) hq')
      exact ⟨ρ', m', first _ _ hr, G', hL'⟩

/-- **First phase.** The thread carries the source of each of its words in private memory. -/
theorem phase1 (S : Setup size m0 V rw strip) (ht : t < 1024) :
    ∃ ρ' m', Run (kernel V) size (R1 rw strip t) (W1 t) (begin V strip t) m0 (atBarrier V ρ') m' ∧ Regs rw strip t ρ' ∧
      Loaded m0 m' rw strip t V := by
  have hw := S.words
  have hin := S.inside
  have h0 := S.size0
  have hV := S.positive
  have hb : 4 * base rw strip ≤ size 0 := by rw [Nat.mul_succ] at hin; unfold base; omega
  have hm : 32 * rw * strip = base rw strip := rfl
  have e1 : signed (base rw strip) = base rw strip := by unfold signed; rw [ite_eq_left (by omega)]
  have v9 : load m0 1 0 4 = rw := S.rowWords
  obtain ⟨ρ', m', hr, G', hL⟩ := load_loop (V := V) S ht V 0
    (set (set (set (set (set (set (set (set (set (args strip t) 7 (.int strip)) 8 (.int t)) 9 (.int rw))
      10 (.int (32 * rw))) 11 (.int strip)) 12 (.int (32 * rw))) 13 (.int (base rw strip)))
      14 (.ptr 0 ((4 * base rw strip : Nat) : Int))) 18 (.int 0)) m0 (by omega) hV
    ⟨rfl, rfl, rfl, rfl, rfl⟩ rfl (fun _ => rfl) (fun q hq => by omega)
  refine ⟨ρ', m', ?_, G', hL⟩
  simp only [begin, enter, kernel, prepareInterleavedRows16, List.foldl_nil]
  refine .pure (d := 7) (v := .int strip) (by simp [Ins.value, Opd.eval, args]) ?_
  refine .pure (d := 8) (v := .int t) (by simp [Ins.value, Opd.eval, set, args]) ?_
  refine .load (b := 1) (o := 0) (by simp [Opd.eval, set, args]) (by have := S.size1; unfold Fits; omega)
    (fun _ _ _ => .inr (.inl rfl)) ?_
  rw [v9]
  refine .pure (d := 10) (v := .int (32 * rw)) (by simp [Ins.value, Opd.eval, Bin.eval, set]; omega) ?_
  refine .pure (d := 11) (v := .int strip) (by simp [Ins.value, Opd.eval, set]) ?_
  refine .pure (d := 12) (v := .int (32 * rw)) (by simp [Ins.value, Opd.eval, set]) ?_
  refine .pure (d := 13) (v := .int (base rw strip)) (by simp [Ins.value, Opd.eval, Bin.exact, set, hm]; omega) ?_
  refine .pure (d := 14) (v := .ptr 0 ((4 * base rw strip : Nat) : Int))
    (by simp [Ins.value, Opd.eval, set, args, e1]; omega) ?_
  exact .br hr

/-- Registers of the second loop. -/
structure Regs2 (rw strip t : Nat) (ρ : Nat → Val) : Prop where
  h6 : ρ 6 = .ptr (10 + t) 0
  h8 : ρ 8 = .int t
  h10 : ρ 10 = .int (32 * rw)
  h14 : ρ 14 = .ptr 0 ((4 * base rw strip : Nat) : Int)

/-- What a thread has written after `k` turns: word `q` of its private memory `p`. -/
def Stored (p m : Mem) (rw strip t k : Nat) : Prop :=
  ∀ q, q < k → 1024 * q + t < 32 * rw → word m 0 (base rw strip + (1024 * q + t)) = word p (10 + t) q

def at39 (V : Nat) (ρ : Nat → Val) : State := .run ⟨ρ, (kernel V 39).body, (kernel V 39).term, 39⟩

/-- The end of a turn of the second loop. -/
theorem store_next (S : Setup size m0 V rw strip) {ρ : Nat → Val} {m m' : Mem} {s' : State} {k b : Nat} (hk : k < V)
    (h40 : ρ 40 = .int k)
    (h : Run (kernel V) size (R2 t) (W2 rw strip t) (enter (kernel V) (set (set ρ 51 (.int (k + 1))) 52
      (.int (decide (k + 1 = V)).toNat)) 50 (if k + 1 = V then 53 else 39)) m s' m') :
    Run (kernel V) size (R2 t) (W2 rw strip t) (enter (kernel V) ρ b 50) m s' m' := by
  have := S.variant
  simp only [enter, kernel, List.foldl_nil]
  refine .pure (d := 51) (v := .int (k + 1)) (by simp [Ins.value, Opd.eval, Bin.exact, h40]; omega) ?_
  refine .pure (d := 52) (v := .int (decide (k + 1 = V)).toNat)
    (by simp [Ins.value, Opd.eval, Cmp.eval, set]; rfl) ?_
  refine .cond (v := (decide (k + 1 = V)).toNat) (by simp [Opd.eval, set]) ?_
  by_cases e : k + 1 = V <;> simpa only [e, decide_true, decide_false, Bool.toNat_true, Bool.toNat_false,
    Nat.one_ne_zero, reduceIte] using h

theorem store_loop (S : Setup size m0 V rw strip) (ht : t < 1024) {p : Mem} : ∀ fuel k ρ m, V - k ≤ fuel → k < V →
    Regs2 rw strip t ρ → ρ 40 = .int k → (∀ o, m (10 + t) o = p (10 + t) o) → Stored p m rw strip t k →
    ∃ m', Run (kernel V) size (R2 t) (W2 rw strip t) (at39 V ρ) m .done m' ∧ Stored p m' rw strip t V := by
  intro fuel
  induction fuel with
  | zero => intro k ρ m hf hk; omega
  | succ fuel ih =>
    intro k ρ m hf hk G h40 hm hL
    have hV := S.variant
    have hw := S.words
    have hp := S.priv t ht
    obtain ⟨h6, h8, h10, h14⟩ := G
    have next : ∀ (ρ2 : Nat → Val) (m2 : Mem) (b : Nat), Regs2 rw strip t ρ2 → ρ2 40 = .int k →
        (∀ o, m2 (10 + t) o = p (10 + t) o) → Stored p m2 rw strip t (k + 1) →
        ∃ m', Run (kernel V) size (R2 t) (W2 rw strip t) (enter (kernel V) ρ2 b 50) m2 .done m' ∧
          Stored p m' rw strip t V := by
      intro ρ2 m2 b G2 h40' hm2 hL2
      have hn := fun s' m' => store_next (b := b) (t := t) (m := m2) (s' := s') (m' := m') S hk h40'
      by_cases e : k + 1 = V
      · rw [ite_eq_left e] at hn
        exact ⟨_, hn _ _ .ret, e ▸ hL2⟩
      · rw [ite_eq_right e] at hn
        obtain ⟨m', hr, hL'⟩ := ih (k + 1) (set (set (set ρ2 51 (.int (k + 1))) 52
          (.int (decide (k + 1 = V)).toNat)) 40 (.int (k + 1))) m2 (by omega) (by omega)
          ⟨G2.h6, G2.h8, G2.h10, G2.h14⟩ rfl hm2 hL2
        exact ⟨m', hn _ _ hr, hL'⟩
    have first : ∀ s' m', Run (kernel V) size (R2 t) (W2 rw strip t) (enter (kernel V) (set (set (set ρ 41
        (.int (k * 1024))) 42 (.int (1024 * k + t))) 43 (.int (decide (1024 * k + t < 32 * rw)).toNat)) 39
        (if 1024 * k + t < 32 * rw then 44 else 50)) m s' m' →
        Run (kernel V) size (R2 t) (W2 rw strip t) (at39 V ρ) m s' m' := by
      intro s' m' h
      simp only [at39, kernel, prepareInterleavedRows16]
      refine .pure (d := 41) (v := .int (k * 1024)) (by simp [Ins.value, Opd.eval, Bin.exact, h40]; omega) ?_
      refine .pure (d := 42) (v := .int (1024 * k + t)) (by simp [Ins.value, Opd.eval, Bin.eval, set, h8]; omega) ?_
      refine .pure (d := 43) (v := .int (decide (1024 * k + t < 32 * rw)).toNat)
        (by simp [Ins.value, Opd.eval, Cmp.eval, set, h10]) ?_
      refine .cond (v := (decide (1024 * k + t < 32 * rw)).toNat) (by simp [Opd.eval, set]) ?_
      by_cases e : 1024 * k + t < 32 * rw <;> simpa only [e, decide_true, decide_false, Bool.toNat_true,
        Bool.toNat_false, Nat.one_ne_zero, reduceIte] using h
    by_cases hlt : 1024 * k + t < 32 * rw
    · rw [ite_eq_left hlt] at first
      have hb := bounds S hlt
      have e1 : signed (1024 * k + t) = (1024 * k + t : Nat) := by unfold signed; rw [ite_eq_left (by omega)]
      have e2 : signed k = k := by unfold signed; rw [ite_eq_left (by omega)]
      have ev : load m (10 + t) ((4 * k : Nat) : Int) 4 = word p (10 + t) k := word_congr fun o _ _ => hm o
      have hv := word_lt p (10 + t) k
      generalize hy : word p (10 + t) k = y at *
      obtain ⟨m', hr, hL'⟩ := next
        (set (set (set (set (set (set (set (set ρ 41 (.int (k * 1024))) 42 (.int (1024 * k + t)))
          43 (.int (decide (1024 * k + t < 32 * rw)).toNat)) 45 (.int k)) 46 (.ptr (10 + t) ((4 * k : Nat) : Int)))
          47 (.int (1024 * k + t))) 48 (.ptr 0 ((4 * (base rw strip + (1024 * k + t)) : Nat) : Int))) 49 (.int y))
        (store m 0 ((4 * (base rw strip + (1024 * k + t)) : Nat) : Int) 4 y) 44 ⟨h6, h8, h10, h14⟩ h40
        (fun o => by simp only [store]; rw [ite_eq_right (by omega)]; exact hm o)
        (fun q hq hq' => by
          by_cases e : q = k
          · subst e; rw [word_store _ _ _ _ hv, hy]
          · rw [word_store_ne (.inr (by omega))]; exact hL q (by omega) hq')
      refine ⟨m', first _ _ ?_, hL'⟩
      simp only [enter, kernel, prepareInterleavedRows16, List.foldl_nil]
      refine .pure (d := 45) (v := .int k) (by simp [Ins.value, Opd.eval, set, h40]) ?_
      refine .pure (d := 46) (v := .ptr (10 + t) ((4 * k : Nat) : Int))
        (by simp [Ins.value, Opd.eval, set, h6, e2]; omega) ?_
      refine .pure (d := 47) (v := .int (1024 * k + t)) (by simp [Ins.value, Opd.eval, set]) ?_
      refine .pure (d := 48) (v := .ptr 0 ((4 * (base rw strip + (1024 * k + t)) : Nat) : Int))
        (by simp only [Ins.value, Opd.eval, set, Nat.reduceEqDiff, reduceIte, h14, e1]; congr 3; omega) ?_
      refine .load (b := 10 + t) (o := ((4 * k : Nat) : Int)) (by simp [Opd.eval, set])
        (by unfold Fits; omega) (fun _ _ _ => rfl) ?_
      rw [ev]
      refine .store (x := y) (b := 0) (o := ((4 * (base rw strip + (1024 * k + t)) : Nat) : Int))
        (by simp [Opd.eval, set]) (by simp [Opd.eval, set]) (by unfold Fits; omega)
        (fun _ a b => ⟨k, hlt, rfl, a, b⟩) ?_
      exact .br hr
    · rw [ite_eq_right hlt] at first
      obtain ⟨m', hr, hL'⟩ := next (set (set (set ρ 41 (.int (k * 1024)))
        42 (.int (1024 * k + t))) 43 (.int (decide (1024 * k + t < 32 * rw)).toNat)) m 39 ⟨h6, h8, h10, h14⟩ h40 hm
        (fun q hq hq' => hL q (by have : q ≠ k := fun e => hlt (e ▸ hq'); omega) hq')
      exact ⟨m', first _ _ hr, hL'⟩

/-- **Second phase.** The thread writes its words back in the new order. -/
theorem phase2 (S : Setup size m0 V rw strip) (ht : t < 1024) {ρ : Nat → Val} {m : Mem} (G : Regs rw strip t ρ) :
    ∃ m', Run (kernel V) size (R2 t) (W2 rw strip t) (pass (atBarrier V ρ)) m .done m' ∧
      Stored m m' rw strip t V := by
  obtain ⟨m', hr, hL⟩ := store_loop S ht (p := m) V 0 (set ρ 40 (.int 0)) m (by omega) S.positive
    ⟨G.h6, G.h8, G.h10, G.h14⟩ rfl (fun _ => rfl) (fun q hq => by omega)
  exact ⟨m', .br hr, hL⟩

theorem disjoint1 : Disjoint (n := 1024) (fun t => R1 rw strip t) (fun t => W1 t) := by
  intro t u htu b o h
  have := fun e => htu (Fin.ext e)
  simp only [W1, R1, Strip] at *
  omega

theorem disjoint2 : Disjoint (n := 1024) (fun t => R2 t) (fun t => W2 rw strip t) := by
  rintro t u htu b o ⟨q, _, rfl, h1, h2⟩
  refine ⟨?_, fun h => by simp only [R2] at h; omega⟩
  rintro ⟨q', _, _, h3, h4⟩
  exact htu (Fin.ext (by have := t.isLt; have := u.isLt; omega))

/-- The strip in the new order, as `UzuSpec.InterleavedRows` defines it, and every other byte of the weights as before.
-/
def Relaid (m0 m : Mem) (rw strip : Nat) : Prop :=
  (∀ i, i < 32 * rw → word m 0 (base rw strip + i) = word m0 0 (base rw strip + source rw i)) ∧
  (∀ o, o < (4 * base rw strip : Nat) ∨ (4 * (base rw strip + 32 * rw) : Nat) ≤ o → m 0 o = m0 0 o)

def start (V strip : Nat) (m : Mem) : Config 1024 := { threads := fun t => begin V strip t, mem := m }

theorem good (S : Setup size m0 V rw strip) :
    Good (kernel V) size (fun m => Relaid m0 m rw strip) (start V strip m0).threads m0 := by
  have h1 := fun t : Fin 1024 => phase1 S t.isLt
  obtain ⟨ρ, h1⟩ := Classical.skolem.mp h1
  obtain ⟨m1, h1⟩ := Classical.skolem.mp h1
  refine .phase (fun t => R1 rw strip t) (fun t => W1 t) (fun t => atBarrier V (ρ t)) m1 (by decide) disjoint1
    (fun t => (h1 t).1) (fun _ => ordered V _) (fun mid hmid => ?_)
  have h2 := fun t : Fin 1024 => phase2 S t.isLt (m := mid) (h1 t).2.1
  obtain ⟨m2, h2⟩ := Classical.skolem.mp h2
  refine .last (fun t => R2 t) (fun t => W2 rw strip t) m2 disjoint2 (fun t => (h2 t).1) (fun m hm => ⟨?_, ?_⟩)
  · intro i hi
    have hf := S.fits
    have hi' : 1024 * (i / 1024) + i % 1024 = i := Nat.div_add_mod i 1024
    have hq : i / 1024 < V := by omega
    let t : Fin 1024 := ⟨i % 1024, Nat.mod_lt _ (by decide)⟩
    have hs := (h2 t).2 (i / 1024) hq (by simp only [t]; omega)
    have hl := (h1 t).2.2 (i / 1024) hq (by simp only [t]; omega)
    simp only [t, hi'] at hs hl
    have a : word m 0 (base rw strip + i) = word (m2 t) 0 (base rw strip + i) :=
      word_congr fun o a b => hm.written t 0 o ⟨i / 1024, by simp only [t]; omega, rfl, by simp only [t]; omega,
        by simp only [t]; omega⟩
    have b : word mid (10 + i % 1024) (i / 1024) = word (m1 t) (10 + i % 1024) (i / 1024) :=
      word_congr fun o _ _ => hmid.written t _ o rfl
    rw [a, hs, b, hl]
  · intro o ho
    rw [hm.rest 0 o, hmid.rest 0 o]
    · intro t h; simp only [W1] at h; omega
    · rintro t ⟨q, hq, _, h3, h4⟩; omega

/-- **The compiled relayout is right for every width, strip and order of the threads.** No reachable group has a thread
that failed, and when all threads are done the strip is in the new order and the rest of the weights is untouched. `strips_apart` is about the strips, which the GPU relays at the same time. -/
theorem correct (S : Setup size m0 V rw strip) {c : Config 1024} (h : Reach (kernel V) size (start V strip m0) c) :
    (∀ t, ¬ Stopped (c.threads t) → ∃ s m, step (kernel V) size (c.threads t) c.mem = some (s, m)) ∧
    ((∀ t, Stopped (c.threads t)) → (∀ t, AtBarrier (c.threads t)) ∨
      (∀ t, c.threads t = .done) ∧ Relaid m0 c.mem rw strip) :=
  (good S).correct h

/-- The groups of a dispatch each relay one strip, at the same time. What one of them writes in the weights, no other
reads or writes, in any phase. -/
theorem strips_apart {strip' u : Nat} (h : strip ≠ strip') {o : Int} (hw : W2 rw strip t 0 o) :
    ¬ W2 rw strip' u 0 o ∧ ¬ Strip rw strip' 0 o := by
  have key : ¬ Strip rw strip' 0 o := by
    obtain ⟨q, hq, _, h1, h2⟩ := hw
    rintro ⟨_, h3, h4⟩
    unfold base at *
    rcases Nat.lt_or_gt_of_ne h with h | h
    · have := Nat.mul_le_mul_left (32 * rw) (Nat.succ_le_of_lt h)
      rw [Nat.mul_succ] at this; omega
    · have := Nat.mul_le_mul_left (32 * rw) (Nat.succ_le_of_lt h)
      rw [Nat.mul_succ] at this; omega
  refine ⟨fun hw' => key ?_, key⟩
  obtain ⟨q, hq, _, h1, h2⟩ := hw'
  exact ⟨rfl, by omega, by omega⟩

/-- The engine picks the variant with `words_per_thread`, which is the model's `variant` (golden vectors): then a
thread carries its share of the strip. -/
theorem fits_of_variant (h : variant rw = some V) : 32 * rw ≤ 1024 * V ∧ 0 < V ∧ V ≤ 96 := by
  have h1 := List.find?_some h
  have h2 := List.mem_of_find?_eq_some h
  simp at h1 h2
  omega

end UzuAir.InterleavedRows

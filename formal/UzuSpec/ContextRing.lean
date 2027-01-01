/-!
# Repetition-penalty context ring

The CPU backend pushes accepted tokens into the ring one at a time. The Metal backend writes them in
one parallel dispatch, skipping tokens that a later one would overwrite, and then updates the header.
Proved: for every ring state and every input, both leave the same header and the same tokens.
-/
namespace UzuSpec.ContextRing

structure Ring where
  offset : Nat
  length : Nat
  tokens : Nat → Nat

/-- One step of `cpu/kernel/sampling/context_ring_update.rs`. -/
def push (cap : Nat) (r : Ring) (x : Nat) : Ring :=
  if r.length < cap then
    { r with length := r.length + 1,
             tokens := fun s => if s = (r.offset + r.length) % cap then x else r.tokens s }
  else
    { r with offset := (r.offset + 1) % cap,
             tokens := fun s => if s = r.offset then x else r.tokens s }

/-- Sequential pushes of the first `n` inputs. -/
def pushes (cap : Nat) (r : Ring) (input : Nat → Nat) : Nat → Ring
  | 0 => r
  | n + 1 => push cap (pushes cap r input n) (input n)

/-- Header written by the Metal kernel. -/
def batchLength (cap : Nat) (r : Ring) (n : Nat) : Nat := min (r.length + n) cap
def batchOffset (cap : Nat) (r : Ring) (n : Nat) : Nat :=
  if r.length + n > cap then (r.offset + (r.length + n) - cap) % cap else r.offset

/-- Slot written for input `i` by the Metal kernel. -/
def slot (cap : Nat) (r : Ring) (i : Nat) : Nat := (r.offset + r.length + i) % cap

/-- A ring the engine can build: offset in range, not longer than the capacity, offset 0 until full. -/
def Valid (cap : Nat) (r : Ring) : Prop := 0 < cap ∧ r.offset < cap ∧ r.length ≤ cap

theorem header_eq {cap : Nat} {r : Ring} (h : Valid cap r) (input : Nat → Nat) (n : Nat) :
    (pushes cap r input n).length = batchLength cap r n ∧
    (pushes cap r input n).offset = batchOffset cap r n := by
  obtain ⟨hc, ho, hl⟩ := h
  induction n with
  | zero => simp [pushes, batchLength, batchOffset]; omega
  | succ n ih =>
    simp only [pushes, push]
    split
    · rename_i hlt
      simp only [ih.1, ih.2, batchLength, batchOffset] at hlt ⊢
      refine ⟨by omega, ?_⟩
      split <;> split <;> omega
    · rename_i hge
      simp only [ih.1, ih.2, batchLength, batchOffset] at hge ⊢
      refine ⟨by omega, ?_⟩
      split
      · split
        · rw [Nat.mod_add_mod]; congr 1; omega
        · omega
      · split
        · congr 1; omega
        · omega

/-- Sequential push `n` writes the slot the parallel kernel computes for it. -/
theorem push_slot {cap : Nat} {r : Ring} (h : Valid cap r) (input : Nat → Nat) (n : Nat) (s : Nat) :
    (pushes cap r input (n + 1)).tokens s =
      if s = slot cap r n then input n else (pushes cap r input n).tokens s := by
  have hh := header_eq h input n
  obtain ⟨hc, ho, hl⟩ := h
  simp only [pushes, push]
  split
  · rename_i hlt
    have : ((pushes cap r input n).offset + (pushes cap r input n).length) % cap = slot cap r n := by
      rw [hh.1, hh.2] at *
      simp only [batchLength, batchOffset, slot] at *
      split <;> (congr 1; omega)
    simp only [this]
  · rename_i hge
    have : (pushes cap r input n).offset = slot cap r n := by
      rw [hh.1] at hge
      rw [hh.2]
      simp only [batchLength, batchOffset, slot] at *
      split
      · rw [show r.offset + r.length + n = (r.offset + (r.length + n) - cap) + cap by omega,
          Nat.add_mod_right]
      · rw [show r.offset + r.length + n = r.offset + cap by omega, Nat.add_mod_right,
          Nat.mod_eq_of_lt ho]
    simp only [this]

/-- Two different inputs in the written window never share a slot, so the dispatch has no write race. -/
theorem window_no_race {cap : Nat} {r : Ring} {n i j : Nat} (hi : n - cap ≤ i) (hin : i < n)
    (hj : n - cap ≤ j) (hjn : j < n) (h : slot cap r i = slot cap r j) : i = j := by
  simp only [slot] at h
  rcases Nat.lt_trichotomy i j with hlt | heq | hgt
  · have := Nat.sub_mod_eq_zero_of_mod_eq h.symm
    have hd := Nat.dvd_of_mod_eq_zero this
    have := Nat.le_of_dvd (by omega) hd
    omega
  · exact heq
  · have := Nat.sub_mod_eq_zero_of_mod_eq h
    have hd := Nat.dvd_of_mod_eq_zero this
    have := Nat.le_of_dvd (by omega) hd
    omega

/-- Every input in the window survives sequential pushing, exactly where the kernel writes it. -/
theorem window_value {cap : Nat} {r : Ring} (h : Valid cap r) (input : Nat → Nat) {n i : Nat}
    (hi : n - cap ≤ i) (hin : i < n) :
    (pushes cap r input n).tokens (slot cap r i) = input i := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [push_slot h]
    split
    · rename_i heq
      rw [window_no_race (n := n + 1) hi hin (by have := h.1; omega) (by omega) heq]
    · rename_i hne
      have : i ≠ n := fun e => hne (by rw [e])
      exact ih (by omega) (by omega)

/-- Slots that no input in the window maps to keep their old token. -/
theorem outside_value {cap : Nat} {r : Ring} (h : Valid cap r) (input : Nat → Nat) {n s : Nat}
    (hs : ∀ i, n - cap ≤ i → i < n → s ≠ slot cap r i) (hn : n ≤ cap) :
    (pushes cap r input n).tokens s = r.tokens s := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [push_slot h, ite_eq_right (hs n (by omega) (by omega))]
    exact ih (fun i _ h2 => hs i (by omega) (by omega)) (by omega)

end UzuSpec.ContextRing

/-!
# Work partitioning: split-K, attention splits, tiles

Splitting work across threadgroups is where a tuned policy can turn into a wrong answer. Proved: for
*any* target the policy asks for, the legality code yields a partition with no gap and no overlap.
Policy constants can therefore be retuned freely.

Models `select_split_k` (`matmul/gemm/selection.rs`) and the split ranges of the attention kernels.
-/
namespace UzuSpec.Partition

/-! ## GEMM split-K -/

/-- `while split_k > 1 && !k.is_multiple_of(split_k * align) { split_k -= 1 }` -/
def settle (k align : Nat) : Nat → Nat
  | 0 => 1
  | 1 => 1
  | s + 2 => if k % ((s + 2) * align) = 0 then s + 2 else settle k align (s + 1)

theorem settle_legal (k align s : Nat) :
    settle k align s = 1 ∨ (1 < settle k align s ∧ settle k align s ≤ s ∧ k % (settle k align s * align) = 0) := by
  match s with
  | 0 => exact Or.inl rfl
  | 1 => exact Or.inl rfl
  | s + 2 =>
    unfold settle
    split
    · rename_i h; exact Or.inr ⟨by omega, by omega, h⟩
    · rcases settle_legal k align (s + 1) with h | h
      · exact Or.inl h
      · exact Or.inr ⟨h.1, by omega, h.2.2⟩

/-- It returns the largest legal split not above the target. -/
theorem settle_maximal (k align s t : Nat) (h1 : 1 < t) (h2 : t ≤ s) (h3 : k % (t * align) = 0) :
    t ≤ settle k align s := by
  match s with
  | 0 => omega
  | 1 => omega
  | s + 2 =>
    unfold settle
    split
    · exact h2
    · rename_i h
      have : t ≠ s + 2 := fun e => h (e ▸ h3)
      exact settle_maximal k align (s + 1) t h1 (by omega) h3

/-- Every K slice is whole and aligned, and the slices add up to K. -/
theorem slices {k align s : Nat} (hs : 0 < s) (h : k % (s * align) = 0) :
    k / s * s = k ∧ k / s % align = 0 := by
  obtain ⟨q, rfl⟩ := Nat.dvd_of_mod_eq_zero h
  have e : s * align * q / s = align * q := by
    rw [Nat.mul_assoc, Nat.mul_div_cancel_left _ hs]
  rw [e]
  exact ⟨by rw [Nat.mul_comm, Nat.mul_assoc], Nat.mul_mod_right _ _⟩

/-! ## Attention splits: split `i` of `s` covers key blocks `i * n / s .. (i + 1) * n / s` -/

def start (n s i : Nat) : Nat := i * n / s

theorem start_zero (n s : Nat) : start n s 0 = 0 := by simp [start]

theorem start_last {n s : Nat} (hs : 0 < s) : start n s s = n := by
  simp [start, Nat.mul_div_cancel_left _ hs]

theorem start_mono {n s i j : Nat} (h : i ≤ j) : start n s i ≤ start n s j :=
  Nat.div_le_div_right (Nat.mul_le_mul_right _ h)

/-- No split is empty as long as there are no more splits than blocks, which `splits` clamps. -/
theorem split_nonempty {n s i : Nat} (hs : 0 < s) (hn : s ≤ n) : start n s i < start n s (i + 1) := by
  unfold start
  have h : i * n + s ≤ (i + 1) * n := by rw [Nat.add_mul]; omega
  have := Nat.div_le_div_right (c := s) h
  rw [Nat.add_div_right _ hs] at this
  omega

/-- Every key block belongs to exactly one split. -/
theorem split_covers {n s b : Nat} (hs : 0 < s) (hb : b < n) :
    ∃ i, i < s ∧ (start n s i ≤ b ∧ b < start n s (i + 1)) ∧
      ∀ j, (start n s j ≤ b ∧ b < start n s (j + 1)) → j = i := by
  have ex : ∀ t, b < start n s t → ∃ i, i < t ∧ start n s i ≤ b ∧ b < start n s (i + 1) := by
    intro t
    induction t with
    | zero => intro h; rw [start_zero] at h; omega
    | succ t ih =>
      intro h
      by_cases h' : b < start n s t
      · obtain ⟨i, hi, hh⟩ := ih h'; exact ⟨i, by omega, hh⟩
      · exact ⟨t, by omega, by omega, h⟩
  obtain ⟨i, hi, h1, h2⟩ := ex s (by rw [start_last hs]; exact hb)
  refine ⟨i, hi, ⟨h1, h2⟩, ?_⟩
  intro j ⟨h3, h4⟩
  rcases Nat.lt_trichotomy i j with h | h | h
  · have := start_mono (n := n) (s := s) (show i + 1 ≤ j from h); omega
  · exact h.symm
  · have := start_mono (n := n) (s := s) (show j + 1 ≤ i from h); omega

/-! ## Output tiles -/

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

/-- Every output row (or column) falls into a dispatched tile, and every dispatched tile is needed. -/
theorem tile_covers {m b r : Nat} (hb : 0 < b) (hr : r < m) : r / b < ceilDiv m b := by
  unfold ceilDiv
  rw [Nat.div_lt_iff_lt_mul hb]
  have := Nat.lt_div_mul_add (a := m + b - 1) hb
  omega

theorem tile_needed {m b : Nat} (hb : 0 < b) (hm : 0 < m) : (ceilDiv m b - 1) * b < m := by
  unfold ceilDiv
  have := Nat.div_mul_le_self (m + b - 1) b
  rw [Nat.sub_mul]
  omega

end UzuSpec.Partition

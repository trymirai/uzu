/-!
# Block allocator size classes

Model of `free_list_index` in `backends/common/allocator/block/allocator.rs`, a two-level segregated
fit with 8 classes per power of two. `find_free_region` returns the head of any non-empty class above
the requested one *without checking its size*, so soundness rests on one fact: every region in a
higher class is large enough. That is `higher_class_fits`.
-/
namespace UzuSpec.Tlsf

/-- Model for `size ≥ 8`; the allocator only passes multiples of 64. -/
def index (size : Nat) : Nat :=
  let shift := size.log2 - 3
  (shift + 1) * 8 + (size / 2 ^ shift) % 8

/-- The mantissa `size >> shift` of a size with at least 4 bits is in `8..16`. -/
theorem mantissa {size : Nat} (h : 8 ≤ size) :
    8 ≤ size / 2 ^ (size.log2 - 3) ∧ size / 2 ^ (size.log2 - 3) < 16 := by
  have hne : size ≠ 0 := by omega
  have hlog : 3 ≤ size.log2 := (Nat.le_log2 hne).mpr (by omega)
  have hlo := Nat.log2_self_le hne
  have hhi := Nat.lt_log2_self (n := size)
  have e : size.log2 = 3 + (size.log2 - 3) := by omega
  have hp : 0 < 2 ^ (size.log2 - 3) := Nat.two_pow_pos _
  constructor
  · rw [Nat.le_div_iff_mul_le hp]
    calc 8 * 2 ^ (size.log2 - 3) = 2 ^ size.log2 := by
          conv => rhs; rw [e, Nat.pow_add]
      _ ≤ size := hlo
  · rw [Nat.div_lt_iff_lt_mul hp]
    calc size < 2 ^ (size.log2 + 1) := hhi
      _ = 16 * 2 ^ (size.log2 - 3) := by
          conv => lhs; rw [e, Nat.add_right_comm, Nat.pow_add]

/-- The class determines the exponent and the mantissa. -/
theorem index_eq {size : Nat} (h : 8 ≤ size) :
    index size = (size.log2 - 3) * 8 + size / 2 ^ (size.log2 - 3) := by
  have := mantissa h
  simp only [index]
  omega

/-- **Soundness of the unchecked search**: any region in a strictly higher class fits the request. -/
theorem higher_class_fits {need have_ : Nat} (hn : 8 ≤ need) (hh : 8 ≤ have_)
    (h : index need < index have_) : need ≤ have_ := by
  rw [index_eq hn, index_eq hh] at h
  have mn := mantissa hn
  have mh := mantissa hh
  rcases Nat.lt_trichotomy (need.log2 - 3) (have_.log2 - 3) with hlt | heq | hgt
  · have hl : need.log2 + 1 ≤ have_.log2 := by omega
    have h1 := Nat.lt_log2_self (n := need)
    have h2 := Nat.log2_self_le (n := have_) (by omega)
    have h3 := Nat.pow_le_pow_right (n := 2) (by decide) hl
    omega
  · rw [heq] at h mn
    have hq : need / 2 ^ (have_.log2 - 3) < have_ / 2 ^ (have_.log2 - 3) := by
      have : need.log2 - 3 = have_.log2 - 3 := heq
      omega
    exact Nat.le_of_lt (Nat.lt_of_div_lt_div hq)
  · omega

/-- Classes are monotone in size, so the search never skips a smaller sufficient class. -/
theorem index_mono {a b : Nat} (ha : 8 ≤ a) (hab : a ≤ b) : index a ≤ index b := by
  rcases Nat.lt_or_ge (index b) (index a) with h | h
  · have := higher_class_fits (by omega) ha h
    have : a = b := by omega
    subst this; omega
  · exact h

/-- Every class index of a 64-bit size is inside the `64 * 8` free-list table, including the `+ 1`
that `find_free_region` adds before it searches. -/
theorem index_in_table {size : Nat} (h : 8 ≤ size) (hs : size < 2 ^ 63) : index size + 1 < 64 * 8 := by
  have := mantissa h
  have hl : size.log2 < 63 := (Nat.log2_lt (by omega)).mpr hs
  rw [index_eq h]
  omega

end UzuSpec.Tlsf

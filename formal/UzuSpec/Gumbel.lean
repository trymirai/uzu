/-!
# Gumbel noise indexing

Model of `revidx` in `encodable_block/sampling/gumbel.rs`, which mirrors the counter layout of the
Metal sampler (1024 threads, 4 words per Philox counter).

Sampling is only correct if distinct tokens get independent noise, so the map from a token to its
(counter, word) pair must be injective.
-/
namespace UzuSpec.Gumbel

def perThread (V : Nat) : Nat := (V + 4095) / 4096

def revidx (i V : Nat) : Nat × Nat :=
  (perThread V * (i % 1024) + i / 1024 / 4, i / 1024 % 4)

/-- No two tokens of a vocabulary share a noise word. -/
theorem revidx_injective {V i j : Nat} (hi : i < V) (hj : j < V) (h : revidx i V = revidx j V) :
    i = j := by
  simp only [revidx, Prod.mk.injEq] at h
  obtain ⟨hoff, hword⟩ := h
  have hC : 0 < perThread V := by unfold perThread; omega
  have hqi : i / 1024 / 4 < perThread V := by unfold perThread; omega
  have hqj : j / 1024 / 4 < perThread V := by unfold perThread; omega
  have hmod := congrArg (· % perThread V) hoff
  have hdiv := congrArg (· / perThread V) hoff
  simp only [Nat.mul_add_mod, Nat.mod_eq_of_lt hqi, Nat.mod_eq_of_lt hqj] at hmod
  simp only [Nat.mul_add_div hC, Nat.div_eq_of_lt hqi, Nat.div_eq_of_lt hqj] at hdiv
  omega

/-- Counters stay below `1024 * ceil(V / 4096)`, so a 32-bit counter never wraps for real vocabularies. -/
theorem counter_bound {V i : Nat} (hi : i < V) : (revidx i V).1 < 1024 * perThread V := by
  have hq : i / 1024 / 4 < perThread V := by unfold perThread; omega
  have ht : i % 1024 + 1 ≤ 1024 := by omega
  have := Nat.mul_le_mul_left (perThread V) ht
  simp only [revidx]
  rw [Nat.mul_add] at this
  rw [Nat.mul_comm 1024]
  omega

end UzuSpec.Gumbel

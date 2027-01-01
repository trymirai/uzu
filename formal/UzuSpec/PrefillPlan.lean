/-!
# N-gram prefill chunk planner

Model of `plan_ngram_prefill_chunks` in
`crates/uzu-engine/src/engine/language_model/stream/stream.rs`.

Proved for every prompt length and every batch limit `B > 0`: the planner terminates, never emits an
empty chunk, never exceeds the batch limit, and its chunks cover the prompt exactly.
-/
namespace UzuSpec.PrefillPlan

/-- One iteration of the ramp: the chunk taken from `r` remaining tokens at the current `target`. -/
def take (B target r : Nat) : Nat :=
  let nextCap := min (target * 11 / 5) B
  if r ≤ target then r
  else if r ≤ target + nextCap then r - min (r * 11 / 16) B
  else if r ≤ B * 2 ∧ B ≤ nextCap then r / 2
  else target

theorem take_bounds {B t r : Nat} (ht : 0 < t) (htB : t ≤ B) (hr : 0 < r) :
    0 < take B t r ∧ take B t r ≤ r ∧ take B t r ≤ B := by
  unfold take
  simp only
  split
  · omega
  · split
    · omega
    · split <;> omega

def ramp (B : Nat) (t : Nat) (ht : 0 < t ∧ t ≤ B) (r : Nat) : List Nat :=
  if hr : 0 < r then
    have h := take_bounds ht.1 ht.2 hr
    take B t r :: ramp B (min (take B t r * 11 / 5) B) (by omega) (r - take B t r)
  else []
termination_by r
decreasing_by omega

def plan (total B : Nat) (hB : 0 < B) : List Nat :=
  if total ≤ min 512 B then [total]
  else if total ≤ min 1600 (B + B * 2 / 5) then
    let second := min (total * 5 / 7) B
    [total - second, second]
  else ramp B (min 256 B) (by omega) total

theorem ramp_spec (B t : Nat) (ht : 0 < t ∧ t ≤ B) (r : Nat) :
    (ramp B t ht r).sum = r ∧ ∀ c ∈ ramp B t ht r, 0 < c ∧ c ≤ B := by
  induction r using Nat.strongRecOn generalizing t with
  | _ r ih =>
    unfold ramp
    split
    · rename_i hr
      have h := take_bounds ht.1 ht.2 hr
      have ih' := ih (r - take B t r) (by omega) (min (take B t r * 11 / 5) B) (by omega)
      refine ⟨?_, ?_⟩
      · simp only [List.sum_cons, ih'.1]; omega
      · intro c hc
        rcases List.mem_cons.mp hc with rfl | hc
        · exact ⟨h.1, h.2.2⟩
        · exact ih'.2 c hc
    · refine ⟨by simp; omega, by simp⟩

/-- The chunks add up to the prompt. -/
theorem plan_sum (total B : Nat) (hB : 0 < B) : (plan total B hB).sum = total := by
  unfold plan
  split
  · simp
  · split
    · simp; omega
    · exact (ramp_spec ..).1

/-- Every chunk is non-empty and fits the batch limit. -/
theorem plan_chunks (total B : Nat) (hB : 0 < B) (ht : 0 < total) :
    ∀ c ∈ plan total B hB, 0 < c ∧ c ≤ B := by
  unfold plan
  split
  · simp; omega
  · split
    · intro c hc
      simp at hc
      omega
    · exact (ramp_spec ..).2

/-- The precondition is needed: with a zero batch limit the loop takes nothing and never ends. -/
theorem zero_batch_stalls (r : Nat) (hr : 0 < r) : take 0 0 r = 0 := by
  have : r ≠ 0 := by omega
  simp [take, this]

end UzuSpec.PrefillPlan

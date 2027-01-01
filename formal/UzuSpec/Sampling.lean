/-!
# Sampling parameters

`get_custom_sampling_method` (`crates/legacy/uzu/src/engine/bridge/helpers.rs`) takes `i64` and the GPU
sampler (`sampling/unified_sampling.metal`) reads `u32`. Until this model was written the function validated
the wide value and then narrowed it with `as`. This module states what the sampler needs, shows that the
old order did not give it, and that the present one does.
-/
namespace UzuSpec.Sampling

/-! ## What the sampler needs

The kernel walks a chain of candidates. When one fails a filter, the next is the best noisy token
among those *strictly above* it. If nothing is above, the next candidate is `Logit::LOWEST`, whose index
is `u32::MAX`, and the kernel reads `logits[u32::MAX]`. So a failing filter must imply that something
is above the candidate. -/

/-- Top-k rejects a candidate when at least `topK` tokens are above it. -/
def topKFails (topK above : Nat) : Prop := topK ≤ above

/-- With `topK ≥ 1` a rejected candidate always has a token above it, so the walk stays in range. -/
theorem topK_safe {topK above : Nat} (h : 1 ≤ topK) (hf : topKFails topK above) : 0 < above := by
  unfold topKFails at hf; omega

/-- With `topK = 0` even the best token is rejected and the walk leaves the vocabulary. -/
theorem topK_zero_unsafe : topKFails 0 0 := Nat.le_refl 0

/-- Top-p, with probabilities as multiples of a common unit: rejected when the mass above reaches `p`. -/
def topPFails (p massAbove : Nat) : Prop := p ≤ massAbove

theorem topP_safe {p massAbove : Nat} (h : 0 < p) (hf : topPFails p massAbove) : 0 < massAbove := by
  unfold topPFails at hf; omega

theorem topP_zero_unsafe : topPFails 0 0 := Nat.le_refl 0

/-! ## What the old validation gave -/

/-- `*top_k < 1` is rejected. -/
def accepted (x : Int) : Prop := 1 ≤ x ∧ x < 2 ^ 63

/-- Rust `i64 as u32` keeps the low 32 bits. -/
def asU32 (x : Int) : Nat := (x % 2 ^ 32).toNat

/-- **The hole**: a request that passes validation and reaches the kernel as `top_k = 0`. -/
theorem validation_hole : ∃ x, accepted x ∧ asU32 x = 0 :=
  ⟨4294967296, by unfold accepted; decide, by decide⟩

/-- All such requests, exactly. -/
theorem hole_iff {x : Int} : asU32 x = 0 ↔ x % 4294967296 = 0 := by
  unfold asU32; omega

/-- Less dramatic but also wrong: `top_k = 2^32 + 1` asks for everything and gets greedy decoding. -/
theorem wraps_to_greedy : accepted 4294967297 ∧ asU32 4294967297 = 1 := by
  unfold accepted; decide

/-- **The fix**, as `top_k` is narrowed now: saturate instead of wrapping. The result is in range, and it is the
requested value whenever that fits. -/
def saturate (x : Int) : Nat := min x.toNat 4294967295

theorem saturate_ok {x : Int} (h : accepted x) :
    1 ≤ saturate x ∧ saturate x < 4294967296 ∧ (x < 4294967296 → (saturate x : Int) = x) := by
  unfold accepted at h; unfold saturate; omega

end UzuSpec.Sampling

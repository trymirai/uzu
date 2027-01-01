import UzuEngine.Proofs.KvAccept

/-!
# The cache after any number of batches

`KvAccept` is about one call. Here the translated `new`, `prefix_len` and `accept` run over a whole
session, and the cache always holds the accepted history: all of it, or the last `capacity` rows of a ring.

What the GPU does is modelled by hand: a batch may leave anything in the rows after the prefix, and the
copies run as in `kv_cache_update.metal`. `skip`, which leaves rows unwritten on purpose, is not covered.
-/
open Aeneas Aeneas.Std Result
open UzuEngine.encodable_block.mixer.attention.state
open UzuEngine.backends.common.gpu_types

namespace UzuEngine

variable {α : Type}

/-- One batch: what it writes after the prefix, and which of those rows are kept. -/
structure Batch (α : Type) where
  rows : Nat → α
  accepted : Slice U32
  rope : U32

/-- The kept rows, in order. -/
def Batch.kept (b : Batch α) : List α := (List.range b.accepted.length).map fun i => b.rows (idx b.accepted i)

def history (bs : List (Batch α)) : List α := bs.flatMap Batch.kept

/-- The batch overwrites everything from row `base` on. -/
def writeSuffix (m : Nat → α) (base : Nat) (rows : Nat → α) : Nat → α :=
  fun x => if x < base then m x else rows (x - base)

/-- The engine's loop: run a batch, accept, run the copies. -/
def session (st : KVCacheState) (m : Nat → α) : List (Batch α) → Result (KVCacheState × (Nat → α))
  | [] => ok (st, m)
  | b :: bs => do
    let base ← KVCacheState.prefix_len st
    let (cs, st') ← KVCacheState.accept st b.accepted b.rope
    session st' (UzuSpec.KvAccept.execTwo (writeSuffix m base.val b.rows) (cs.val.map toCopy)) bs

def slot (ring : Option Nat) (t : Nat) : Nat :=
  match ring with
  | none => t
  | some cap => t % cap

def recent (ring : Option Nat) (len t : Nat) : Prop :=
  match ring with
  | none => True
  | some cap => len - cap ≤ t

/-- Every row that should still be in the cache is there. -/
def Holds (m : Nat → α) (ring : Option Nat) (hist : List α) : Prop :=
  ∀ t, t < hist.length → recent ring hist.length t → hist[t]? = some (m (slot ring t))

/-- The suffix capacity of the engine is 4096 rows. -/
def Batch.Valid (b : Batch α) : Prop :=
  UzuSpec.KvAccept.Sorted (idx b.accepted) b.accepted.length ∧ ∀ i, i < b.accepted.length → idx b.accepted i < 4096

def ropeSum (bs : List (Batch α)) : Nat := (bs.map fun b => b.rope.val).sum

theorem kept_get (b : Batch α) (i : Nat) (h : i < b.accepted.length) :
    b.kept[i]? = some (b.rows (idx b.accepted i)) := by
  simp [Batch.kept, h]

theorem kept_length (b : Batch α) : b.kept.length = b.accepted.length := by simp [Batch.kept]

/-- One batch keeps the cache and the history in step. -/
theorem holds_step (m : Nat → α) (ring : Option Nat) (hist : List α) (b : Batch α)
    (hr : ring ≠ some 0) (hs : UzuSpec.KvAccept.Sorted (idx b.accepted) b.accepted.length)
    (hm : Holds m ring hist) :
    Holds (UzuSpec.KvAccept.accept
      (writeSuffix m (UzuSpec.KvAccept.prefixLen hist.length ring) b.rows) hist.length ring
      (idx b.accepted) b.accepted.length) ring (hist ++ b.kept) := by
  intro t ht hrec
  rw [List.length_append, kept_length] at ht hrec
  let h : Nat → α := fun t => (hist[t]?).getD (m 0)
  have hx : ∀ w : Nat → α, w = writeSuffix m (UzuSpec.KvAccept.prefixLen hist.length ring) b.rows →
      some (UzuSpec.KvAccept.extend w h hist.length ring (idx b.accepted) t) = (hist ++ b.kept)[t]? := by
    rintro w rfl
    unfold UzuSpec.KvAccept.extend
    by_cases hlt : t < hist.length
    · simp [hlt, h, List.getElem?_append_left hlt]
    · rw [ite_eq_right hlt, List.getElem?_append_right (by omega), kept_get b _ (by omega)]
      simp [writeSuffix]
  rw [← hx _ rfl]
  congr 1
  symm
  cases ring with
  | none =>
    refine UzuSpec.KvAccept.linear_refines _ h hs ?_ t ht
    intro u hu
    have := hm u hu trivial
    simp [writeSuffix, UzuSpec.KvAccept.prefixLen, hu, h]
    simpa [hu, slot] using this.symm
  | some cap =>
    have hcap : 0 < cap := Nat.pos_of_ne_zero fun e => hr (by rw [e])
    refine UzuSpec.KvAccept.ring_refines _ h hcap hs ?_ t hrec ht
    intro u h1 h2
    have := hm u h2 h1
    have l1 := Nat.mod_lt u hcap
    have l2 := Nat.mod_le u cap
    have l3 : u % cap < min hist.length cap := by omega
    simp [writeSuffix, UzuSpec.KvAccept.prefixLen, l3, h, this, slot]

theorem session_spec (bs : List (Batch α)) : ∀ (st : KVCacheState) (m : Nat → α) (hist : List α),
    st.ring_capacity ≠ some 0#u32 → (∀ c, st.ring_capacity = some c → c.val < 2 ^ 31) →
    st.context_length.val = hist.length → Holds m (ringOf st) hist → (∀ b ∈ bs, b.Valid) →
    hist.length + (history bs).length ≤ 2 ^ 31 → st.rope_position.val + ropeSum bs < 2 ^ 32 →
    session st m bs ⦃ r =>
      r.1.context_length.val = hist.length + (history bs).length ∧
      r.1.ring_capacity = st.ring_capacity ∧
      r.1.rope_position.val = st.rope_position.val + ropeSum bs ∧
      Holds r.2 (ringOf st) (hist ++ history bs) ⦄ := by
  induction bs with
  | nil =>
    intro st m hist _ _ hc hm _ _ _
    simp [session, history, ropeSum, hc, hm]
  | cons b bs ih =>
    intro st m hist hring hcap hc hm hv hlen hrope
    obtain ⟨hs, hb⟩ := hv b (by simp)
    have hl : (history (b :: bs)).length = b.accepted.length + (history bs).length := by
      simp [history, kept_length]
    have hro : ropeSum (b :: bs) = b.rope.val + ropeSum bs := by simp [ropeSum]
    have hmax : U32.max = 2 ^ 32 - 1 := by simp [U32.max_eq]
    have hpre : UzuSpec.KvAccept.prefixLen st.context_length.val (ringOf st) ≤ hist.length := by
      rw [hc]; unfold UzuSpec.KvAccept.prefixLen; split
      · exact Nat.le_refl _
      · exact Nat.min_le_left _ _
    unfold session
    refine WP.spec_bind (prefix_len_spec st) ?_
    intro base hbase
    refine WP.spec_bind (accept_spec st b.accepted b.rope hs hring
      (fun i hi => by have := hb i hi; omega) (by omega)
      (fun c e => by have := hcap c e; omega) (by omega)) ?_
    rintro ⟨cs, st'⟩ ⟨h1, h2, h3, h4⟩
    simp only at h1 h2 h3 h4 ⊢
    have hr0 : ringOf st ≠ some 0 := by
      unfold ringOf
      cases e : st.ring_capacity with
      | none => simp
      | some c =>
        intro e0
        apply hring; rw [e]; congr 1
        have : c.val = 0 := by simpa using e0
        scalar_tac
    have hrg : ringOf st' = ringOf st := by unfold ringOf; rw [h3]
    have hstep := holds_step m (ringOf st) hist b hr0 hs hm
    have hcopies : UzuSpec.KvAccept.execTwo (writeSuffix m base.val b.rows) (cs.val.map toCopy) =
        UzuSpec.KvAccept.accept (writeSuffix m (UzuSpec.KvAccept.prefixLen hist.length (ringOf st)) b.rows)
          hist.length (ringOf st) (idx b.accepted) b.accepted.length := by
      rw [h1, hbase, hc]; rfl
    show session st' (UzuSpec.KvAccept.execTwo (writeSuffix m base.val b.rows) (cs.val.map toCopy)) bs ⦃ _ ⦄
    rw [hcopies]
    have hk : (hist ++ b.kept).length = hist.length + b.accepted.length := by simp [kept_length]
    refine WP.spec_mono (ih st' _ (hist ++ b.kept) (by rw [h3]; exact hring) (by rw [h3]; exact hcap)
      (by rw [hk]; omega) (by rw [hrg]; exact hstep) (fun x hx => hv x (by simp [hx]))
      (by rw [hk]; omega) (by omega)) ?_
    rintro ⟨st2, m2⟩ ⟨k1, k2, k3, k4⟩
    refine ⟨by simp only [k1, hk]; omega, by rw [k2, h3], by simp only [k3]; omega, ?_⟩
    rw [hrg] at k4
    simpa [history, List.append_assoc] using k4

/-- **The cache is right after any sequence of batches.** Starting empty, with a ring or without one, no
step panics and the cache holds the accepted history: for a ring, its last `capacity` rows, each at
`position % capacity`. -/
theorem cache_holds_history (ring : Option U32) (m : Nat → α) (bs : List (Batch α))
    (hring : ring ≠ some 0#u32) (hcap : ∀ c, ring = some c → c.val < 2 ^ 31) (hv : ∀ b ∈ bs, b.Valid)
    (hlen : (history bs).length ≤ 2 ^ 31) (hrope : ropeSum bs < 2 ^ 32) :
    (do let st ← KVCacheState.new 0#u32 ring; session st m bs) ⦃ r =>
      r.1.context_length.val = (history bs).length ∧ r.1.rope_position.val = ropeSum bs ∧
      Holds r.2 (ring.map fun c => c.val) (history bs) ⦄ := by
  refine WP.spec_bind (new_spec 0#u32 ring hring) ?_
  rintro st ⟨h1, h2, h3⟩
  refine WP.spec_mono (session_spec bs st m [] (by rw [h2]; exact hring) (by rw [h2]; exact hcap)
    (by simp [h1]) (by intro t ht; simp at ht) hv (by simpa using hlen) (by simpa [h3] using hrope)) ?_
  rintro ⟨st2, m2⟩ ⟨k1, _, k3, k4⟩
  have e : ringOf st = ring.map fun c => c.val := by unfold ringOf; rw [h2]
  rw [e] at k4
  exact ⟨by simpa using k1, by simpa [h3] using k3, by simpa using k4⟩

end UzuEngine

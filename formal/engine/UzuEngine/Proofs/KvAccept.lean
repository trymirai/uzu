import UzuEngine.Funs
import UzuSpec.KvAccept
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine
open encodable_block.mixer.attention.state backends.common.gpu_types

set_option allowUnsafeReducibility true in
attribute [local reducible] KVCacheState.accept.closure_1

abbrev idx (s : Slice U32) (i : Nat) : Nat := (s.val[i]!).val
abbrev ringOf (s : KVCacheState) : Option Nat := s.ring_capacity.map (·.val)
def toCopy (c : kv_cache_update.Copy) : UzuSpec.KvAccept.Copy := ⟨c.source.val, c.destination.val⟩

/-- The `is_sorted_by` assertion at the top of `accept` holds on strictly increasing input. -/
theorem sorted_check (s : Slice U32) (hs : UzuSpec.KvAccept.Sorted (idx s) s.length) :
    core.slice.Slice.is_sorted_by
      KVCacheState.accept.closure_2.Insts.CoreOpsFunctionFnMutPairShared2U32Shared3U32Bool s () = ok true := by
  have key : ∀ l : List U32, l.Pairwise (fun a b => a.val < b.val) →
      core.slice.Slice.is_sorted_by.go
        KVCacheState.accept.closure_2.Insts.CoreOpsFunctionFnMutPairShared2U32Shared3U32Bool l () = ok true := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons x l ih =>
      intro hp
      cases l with
      | nil => rfl
      | cons y l =>
        obtain ⟨hx, hl⟩ := List.pairwise_cons.mp hp
        have hxy : core.cmp.impls.PartialOrdU32.lt x y = true := by
          have := hx y (by simp)
          simp [core.cmp.impls.PartialOrdU32.lt]; scalar_tac
        have e : KVCacheState.accept.closure_2.Insts.CoreOpsFunctionFnMutPairShared2U32Shared3U32Bool.call_mut
            () (x, y) = ok (true, ()) := by
          simpa [KVCacheState.accept.closure_2.Insts.CoreOpsFunctionFnMutPairShared2U32Shared3U32Bool.call_mut,
            core.cmp.impls.PartialOrdShared.lt] using hxy
        unfold core.slice.Slice.is_sorted_by.go
        refine (congrArg (Std.bind · _) e).trans ?_
        simp only [Std.bind_ok]
        exact ih hl
  apply key
  rw [List.pairwise_iff_getElem]
  intro i j hi hj hij
  have := hs i j hij hj
  simpa [idx, getElem!_pos, hi, hj] using this

/-- What the loop has emitted after `i` accepted rows. -/
def emitted (ctx : Nat) (ring : Option Nat) (a : Nat → Nat) (count i : Nat) : List UzuSpec.KvAccept.Copy :=
  (((List.range i).filter (UzuSpec.KvAccept.live ring count)).map fun j =>
    ⟨UzuSpec.KvAccept.prefixLen ctx ring + a j, UzuSpec.KvAccept.dst ctx ring j⟩).filter (fun c => c.src != c.dst)

theorem emitted_succ (ctx : Nat) (ring : Option Nat) (a : Nat → Nat) (count i : Nat) :
    emitted ctx ring a count (i + 1) = emitted ctx ring a count i ++
      if UzuSpec.KvAccept.live ring count i = true ∧
          UzuSpec.KvAccept.prefixLen ctx ring + a i ≠ UzuSpec.KvAccept.dst ctx ring i
      then [⟨UzuSpec.KvAccept.prefixLen ctx ring + a i, UzuSpec.KvAccept.dst ctx ring i⟩] else [] := by
  unfold emitted
  rw [List.range_succ, List.filter_append, List.map_append, List.filter_append]
  congr 1
  by_cases h1 : UzuSpec.KvAccept.live ring count i = true
  · by_cases h2 : UzuSpec.KvAccept.prefixLen ctx ring + a i = UzuSpec.KvAccept.dst ctx ring i <;>
      simp [h1, h2]
  · simp [h1]

theorem emitted_length (ctx : Nat) (ring : Option Nat) (a : Nat → Nat) (count i : Nat) :
    (emitted ctx ring a count i).length ≤ i := by
  unfold emitted
  refine le_trans (List.length_filter_le _ _) ?_
  rw [List.length_map]
  exact le_trans (List.length_filter_le _ _) (by simp)

abbrev RowIter := core.iter.adapters.enumerate.Enumerate (core.slice.iter.Iter U32)

/-- The iterator of the loop after `i` rows. -/
def RowIter.At (s : Slice U32) (it : RowIter) (i : Nat) : Prop :=
  it.iter.slice = s ∧ it.iter.i = i ∧ it.count.val = i

theorem next_some (s : Slice U32) (it : RowIter) (i : Nat) (h : it.At s i) (hi : i < s.length) :
    core.iter.adapters.enumerate.IteratorEnumerate.next
      (core.iter.traits.iterator.IteratorSliceIter U32) it ⦃ r =>
      ∃ c v, r.1 = some (c, v) ∧ c.val = i ∧ v.val = idx s i ∧ RowIter.At s r.2 (i + 1) ⦄ := by
  obtain ⟨h1, h2, h3⟩ := h
  have hlt : it.iter.i < it.iter.slice.len := by rw [h1, h2]; simpa using hi
  have hin : (core.iter.traits.iterator.IteratorSliceIter U32).next it.iter ⦃ p =>
      p.1 = some it.iter.slice[it.iter.i] ∧ p.2 = { it.iter with i := it.iter.i + 1 } ⦄ := by
    show core.slice.iter.IteratorSliceIter.next it.iter ⦃ _ ⦄
    unfold core.slice.iter.IteratorSliceIter.next
    rw [dite_eq_left hlt]; simp
  have hmax : s.length ≤ Usize.max := by scalar_tac
  refine WP.spec_mono (core.iter.adapters.enumerate.IteratorEnumerate.next_some_spec _ it _ _ hin (by omega)) ?_
  rintro ⟨o, it'⟩ ⟨e1, e2, e3⟩
  refine ⟨_, _, e1, h3, ?_, ?_⟩
  · simp only [h1, h2]
    simp [idx, getElem!_pos, show i < s.val.length from hi]
  · simp [RowIter.At, e2, e3, h1, h2, h3]

theorem next_none (s : Slice U32) (it : RowIter) (h : it.At s s.length) :
    core.iter.adapters.enumerate.IteratorEnumerate.next
      (core.iter.traits.iterator.IteratorSliceIter U32) it ⦃ r => r.1 = none ⦄ := by
  obtain ⟨h1, h2, h3⟩ := h
  have hlt : ¬ it.iter.i < it.iter.slice.len := by rw [h1, h2]; simp
  have hin : (core.iter.traits.iterator.IteratorSliceIter U32).next it.iter ⦃ p =>
      p.1 = none ∧ p.2 = it.iter ⦄ := by
    show core.slice.iter.IteratorSliceIter.next it.iter ⦃ _ ⦄
    unfold core.slice.iter.IteratorSliceIter.next
    rw [dite_eq_right hlt]; simp
  refine WP.spec_mono (core.iter.adapters.enumerate.IteratorEnumerate.next_none_spec _ it _ hin) ?_
  rintro ⟨o, it'⟩ ⟨e1, _⟩
  exact e1

theorem prefix_len_spec (st : KVCacheState) :
    KVCacheState.prefix_len st ⦃ r => r.val = UzuSpec.KvAccept.prefixLen st.context_length.val (ringOf st) ⦄ := by
  unfold KVCacheState.prefix_len KVCacheState.required_prefix_len core.option.Option.map_or ringOf
  cases st.ring_capacity <;>
    simp [UzuSpec.KvAccept.prefixLen,
      KVCacheState.required_prefix_len.closure.Insts.CoreOpsFunctionFnOnceTupleU32U32.call_once]

theorem accept_body_spec (st : KVCacheState) (s : Slice U32) (base count : U32)
    (hcount : count.val = s.length) (hring : st.ring_capacity ≠ some 0#u32)
    (hbase : base.val = UzuSpec.KvAccept.prefixLen st.context_length.val (ringOf st))
    (hsrc : ∀ i, i < s.length → base.val + idx s i ≤ U32.max)
    (hctx : st.context_length.val + s.length ≤ U32.max)
    (hcap : ∀ c, st.ring_capacity = some c → s.length + c.val ≤ U32.max)
    (x : KVCacheState) (cs : alloc.vec.Vec kv_cache_update.Copy) (it : RowIter) (i : Nat)
    (hit : it.At s i) (hi : i < s.length)
    (h1 : x.context_length.val = st.context_length.val + i)
    (h2 : x.ring_capacity = st.ring_capacity) (h3 : x.rope_position = st.rope_position)
    (h4 : cs.val.map toCopy = emitted st.context_length.val (ringOf st) (idx s) s.length i) :
    KVCacheState.accept_loop.body base count it x cs ⦃ r =>
      match r with
      | .done _ => False
      | .cont (it', x', cs') => RowIter.At s it' (i + 1) ∧
          x'.context_length.val = st.context_length.val + (i + 1) ∧
          x'.ring_capacity = st.ring_capacity ∧ x'.rope_position = st.rope_position ∧
          cs'.val.map toCopy = emitted st.context_length.val (ringOf st) (idx s) s.length (i + 1) ⦄ := by
  have hlen : cs.val.length ≤ i := by
    have := congrArg List.length h4
    rw [List.length_map] at this
    rw [this]; exact emitted_length _ _ _ _ _
  have hmax : s.length ≤ Usize.max := by scalar_tac
  unfold KVCacheState.accept_loop.body
  refine WP.spec_bind (next_some s it i hit hi) ?_
  rintro ⟨o, it'⟩ ⟨c, v, rfl, hcv, ev, hit'⟩
  have hs := hsrc i hi
  step as ⟨src, hsrcv⟩
  have hD : core.option.Option.map_or KVCacheState.accept.closure.Insts.CoreOpsFunctionFnOnceTupleU32U32
      x.ring_capacity x.context_length x.context_length ⦃ r =>
      r.val = UzuSpec.KvAccept.dst st.context_length.val (ringOf st) i ⦄ := by
    rw [h2]
    unfold core.option.Option.map_or ringOf
    cases hr : st.ring_capacity with
    | none => simp [UzuSpec.KvAccept.dst, h1]
    | some cap =>
      have hc0 : cap.val ≠ 0 := by
        intro e; apply hring; rw [hr]; congr 1; scalar_tac
      simp only [KVCacheState.accept.closure.Insts.CoreOpsFunctionFnOnceTupleU32U32.call_once]
      step as ⟨i2, hi2⟩
      simp [UzuSpec.KvAccept.dst, hi2, h1]
  refine WP.spec_bind hD ?_
  intro dst hdst
  have hL : core.option.Option.is_some_and
      KVCacheState.accept.closure_1.Insts.CoreOpsFunctionFnOnceTupleU32Bool x.ring_capacity (c, count) ⦃ r =>
      r = !UzuSpec.KvAccept.live (ringOf st) s.length i ⦄ := by
    rw [h2]
    unfold core.option.Option.is_some_and ringOf
    cases hr : st.ring_capacity with
    | none => simp [UzuSpec.KvAccept.live]
    | some cap =>
      have hcp := hcap cap hr
      simp only [KVCacheState.accept.closure_1.Insts.CoreOpsFunctionFnOnceTupleU32Bool.call_once]
      step as ⟨i3, hi3⟩
      have e3 : i3.val = i := by
        rw [hi3, UScalar.cast_val_eq, hcv]; exact Nat.mod_eq_of_lt (by scalar_tac)
      step as ⟨i4, hi4⟩
      simp [UzuSpec.KvAccept.live, hi4, e3, hcount]
  refine WP.spec_bind hL ?_
  intro dead hdead
  have hE := emitted_succ st.context_length.val (ringOf st) (idx s) s.length i
  have hP : (if dead then ok (cs, it') else do
        let v ← if src != dst
          then alloc.vec.Vec.push cs ({ source := src, destination := dst } : kv_cache_update.Copy)
          else ok cs
        ok (v, it')) ⦃ r => r.2 = it' ∧
      r.1.val.map toCopy = emitted st.context_length.val (ringOf st) (idx s) s.length (i + 1) ⦄ := by
    have hsv : src.val = UzuSpec.KvAccept.prefixLen st.context_length.val (ringOf st) + idx s i := by
      rw [hsrcv, ← ev, hbase]
    rw [hE, ← hsv, ← hdst]
    cases hl : UzuSpec.KvAccept.live (ringOf st) s.length i with
    | false => simp [hdead, hl, h4]
    | true =>
      by_cases hne : src = dst
      · simp [hdead, hl, hne, h4]
      · have hnv : src.val ≠ dst.val := fun e => hne (by scalar_tac)
        simp only [hdead, hl, hne, bne_iff_ne, ne_eq, not_false_eq_true, ite_true, Bool.not_true,
          Bool.false_eq_true, ite_false]
        refine WP.spec_bind (alloc.vec.Vec.push_spec cs _ (by omega)) ?_
        intro r hr
        simp [hr, h4, hnv, toCopy]
  refine WP.spec_bind hP ?_
  rintro ⟨cs', it2⟩ ⟨rfl, hcs'⟩
  simp only at hcs' ⊢
  step as ⟨ctx', hctx'⟩
  exact ⟨hit', by omega, h2, h3, hcs'⟩

/-- **`KVCacheState::accept` as written in Rust** never
panics on sorted input, emits exactly the copies of the model and advances the state by the number
of accepted rows. -/
theorem accept_spec (st : KVCacheState) (s : Slice U32) (rope : U32)
    (hsorted : UzuSpec.KvAccept.Sorted (idx s) s.length) (hring : st.ring_capacity ≠ some 0#u32)
    (hsrc : ∀ i, i < s.length →
      UzuSpec.KvAccept.prefixLen st.context_length.val (ringOf st) + idx s i ≤ U32.max)
    (hctx : st.context_length.val + s.length ≤ U32.max)
    (hcap : ∀ c, st.ring_capacity = some c → s.length + c.val ≤ U32.max)
    (hrope : st.rope_position.val + rope.val ≤ U32.max) :
    KVCacheState.accept st s rope ⦃ r =>
      r.1.val.map toCopy = (UzuSpec.KvAccept.copies st.context_length.val (ringOf st) (idx s) s.length).filter
        (fun c => c.src != c.dst) ∧
      r.2.context_length.val = st.context_length.val + s.length ∧
      r.2.ring_capacity = st.ring_capacity ∧
      r.2.rope_position.val = st.rope_position.val + rope.val ⦄ := by
  unfold KVCacheState.accept
  rw [sorted_check s hsorted]
  simp only [massert, ite_true, Std.bind_ok]
  refine WP.spec_bind (prefix_len_spec st) ?_
  intro base hbase
  step as ⟨count, hcount⟩
  have hc : count.val = s.length := by
    rw [hcount, UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (by scalar_tac)
  simp only [core.slice.Slice.iter, core.iter.traits.iterator.Iterator.enumerate.trait_default,
    core.iter.traits.iterator.Iterator.enumerate.default, Std.bind_ok]
  have hloop : ∀ it : RowIter, it.At s 0 →
      KVCacheState.accept_loop it st base count (alloc.vec.Vec.with_capacity kv_cache_update.Copy s.len) ⦃ r =>
      r.1.context_length.val = st.context_length.val + s.length ∧
      r.1.ring_capacity = st.ring_capacity ∧ r.1.rope_position = st.rope_position ∧
      r.2.val.map toCopy = emitted st.context_length.val (ringOf st) (idx s) s.length s.length ⦄ := by
    intro it0 hit0
    unfold KVCacheState.accept_loop
    apply loop.spec_decr_nat (measure := fun x : RowIter × KVCacheState × _ => s.length - x.1.iter.i)
      (inv := fun (it, x, cs) => ∃ i, i ≤ s.length ∧ it.At s i ∧
        x.context_length.val = st.context_length.val + i ∧
        x.ring_capacity = st.ring_capacity ∧ x.rope_position = st.rope_position ∧
        cs.val.map toCopy = emitted st.context_length.val (ringOf st) (idx s) s.length i)
    · rintro ⟨it, x, cs⟩ ⟨i, h0, hit, h1, h2, h3, h4⟩
      by_cases hi : i < s.length
      · have hb := accept_body_spec st s base count hc hring hbase (by rw [hbase]; exact hsrc) hctx hcap
          x cs it i hit hi h1 h2 h3 h4
        refine WP.spec_mono hb ?_
        intro r hr
        match r with
        | .done _ => exact hr.elim
        | .cont (it', x', cs') =>
          obtain ⟨e, e1, e2, e3, e4⟩ := hr
          refine ⟨⟨i + 1, by omega, e, e1, e2, e3, e4⟩, ?_⟩
          show s.length - it'.iter.i < s.length - it.iter.i
          rw [e.2.1, hit.2.1]; omega
      · obtain rfl : i = s.length := by omega
        unfold KVCacheState.accept_loop.body
        refine WP.spec_bind (next_none s it hit) ?_
        rintro ⟨o, it'⟩ rfl
        show WP.spec (ok (done (x, cs))) _
        simp only [WP.spec_ok]
        exact ⟨h1, h2, h3, h4⟩
    · exact ⟨0, by simp, hit0, by simp, rfl, rfl, by simp [emitted, alloc.vec.Vec.with_capacity]⟩
  refine WP.spec_bind (hloop ⟨⟨s, 0⟩, 0#usize⟩ ⟨rfl, rfl, rfl⟩) ?_
  rintro ⟨x, cs⟩ ⟨h1, h2, h3, h4⟩
  simp only at h1 h2 h3 h4 ⊢
  step as ⟨r, hr⟩
  exact ⟨h4, h1, h2, by rw [hr, h3]⟩
/-- `KVCacheState::new` refuses a zero ring and accepts everything else. -/
theorem new_spec (ctx : U32) (ring : Option U32) (h : ring ≠ some 0#u32) :
    KVCacheState.new ctx ring ⦃ st =>
      st.context_length = ctx ∧ st.ring_capacity = ring ∧ st.rope_position = ctx ⦄ := by
  unfold KVCacheState.new
  have e : core.cmp.PartialEq.ne.trait_default (core.option.Option.Insts.CoreCmpPartialEqOption
      core.cmp.PartialEqU32) ring (some 0#u32) = ok true := by
    unfold core.cmp.PartialEq.ne.trait_default core.cmp.PartialEq.ne.default
    cases ring with
    | none => simp [core.option.Option.Insts.CoreCmpPartialEqOption.eq]
    | some r =>
      have hr : r ≠ 0#u32 := fun e => h (by rw [e])
      simp [core.option.Option.Insts.CoreCmpPartialEqOption.eq, hr]
  rw [e]
  simp [massert]

/-- `ring_params` hands the attention kernel the slot of the oldest live row and the number of live
rows. -/
theorem ring_params_spec (st : KVCacheState) (hring : st.ring_capacity ≠ some 0#u32) :
    KVCacheState.ring_params st ⦃ r =>
      r.map (fun p => (p.ring_offset.val, p.ring_length.val)) = (ringOf st).map fun cap =>
        ((st.context_length.val - min st.context_length.val cap) % cap, min st.context_length.val cap) ⦄ := by
  unfold KVCacheState.ring_params
  refine WP.spec_bind (prefix_len_spec st) ?_
  intro len hlen
  unfold core.option.Option.map ringOf at *
  cases hr : st.ring_capacity with
  | none => simp
  | some cap =>
    have hc0 : cap.val ≠ 0 := by
      intro e; apply hring; rw [hr]; congr 1; scalar_tac
    simp only [hr, Option.map_some, UzuSpec.KvAccept.prefixLen] at hlen
    have hle : len.val ≤ st.context_length.val := by rw [hlen]; exact Nat.min_le_left _ _
    have hcall : KVCacheState.ring_params.closure.Insts.CoreOpsFunctionFnOnceTupleU32RingParams.call_once
        (st.context_length, len) cap ⦃ p =>
        p.ring_offset.val = (st.context_length.val - len.val) % cap.val ∧ p.ring_length = len ⦄ := by
      show (do
        let i2 ← st.context_length - len
        let i3 ← i2 % cap
        ok ({ ring_offset := i3, ring_length := len } : ring.RingParams)) ⦃ _ ⦄
      step as ⟨d, hd⟩
      step as ⟨o, ho⟩
      have e : d.val = st.context_length.val - len.val := by omega
      rw [ho, e]
    refine WP.spec_bind hcall ?_
    rintro p ⟨h1, h2⟩
    simp [h1, h2, hlen]

end UzuEngine

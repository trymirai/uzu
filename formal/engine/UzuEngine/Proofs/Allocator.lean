import UzuEngine.Proofs.AllocatorSearch
/-!
# Live allocator blocks never overlap

About the translated `State`, for every sequence of its three entry points. What is assumed:
* `upstream` returns a buffer that was never used before, as long as asked for;
* a block is released once, with the buffer it was handed out with. `BlockAllocation` does this in its `Drop`.

The theorems speak about calls that return. That a call cannot panic is not proved here.
-/
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine.Allocator
open backends.common.allocator.block.state backends.common.allocator.block.region
open UzuSpec.Allocator (St cls Inv listed empty live Keeps used upd)

variable {T : Type} {cap : Buffer T → Nat} {B : Buffer T → Prop} {own : Nat → Buffer T} {s s' : State T}

theorem Inv.size8 {min : Nat} {m : St (Buffer T)} (I : Inv cap min B own m) {i : Nat} (h : used m i) :
    8 ≤ (m.r i).size := by
  have := I.core.size i h; omega

theorem Keeps.all {P : Nat → Prop} {o1 o2 : Nat → Buffer T} {a b : St (Buffer T)}
    (h : Keeps P o1 a o2 b) (hp : ∀ k, live a k → P k) : ∀ Q, Keeps Q o1 a o2 b :=
  fun _ k _ hl => h k (hp k hl) hl

/-- The remainder that `split_trailing_free_space` frees is large enough to have a class. -/
theorem split_ok {min : Nat} (I : Inv cap min B own (view s)) {i need : Usize} {b : Buffer T}
    (hi : live (view s) i.val) (hn : 0 < need.val ∧ need.val % 64 = 0) (hle : need.val ≤ ((view s).r i.val).size)
    (hm : need.val < ((view s).r i.val).size → ((view s).r i.val).size ≤ min) (hb : own i.val = b)
    (h : State.split_trailing_free_space s i need b = ok s') :
    ∃ own', Inv cap min B own' (view s') ∧ live (view s') i.val ∧ own' i.val = b ∧
      ((view s').r i.val).off = ((view s).r i.val).off ∧ need.val ≤ ((view s').r i.val).size ∧
      Keeps (· ≠ i.val) own (view s) own' (view s') := by
  have hv := split_view h (fun j s1 hlt hc => by
    have C := (UzuSpec.Allocator.cut_core I.core hi.1 hn hlt (I.core.small _ hi.1 (.inl (hm hlt))) hc).1
    rw [C.new]; have := (I.core.size _ hi.1).2; simp only [UzuSpec.Allocator.fresh]; omega)
  have := UzuSpec.Allocator.split_inv I hi hn hle hm
  rw [hb] at this
  rw [hv]; exact this

/-- **A hit in the cache**: the returned region was free, lies where the call says, is large enough and belongs to
the returned buffer. Every region already handed out stays as it was. -/
theorem take_ok {min need : Usize} (I : Inv cap min.val B own (view s)) (hn : 0 < need.val ∧ need.val % 64 = 0)
    {o : Option (Usize × Usize × Buffer T)} (h : State.take_cached_region s need min = ok (o, s')) :
    match o with
    | none => s' = s
    | some (i, off, b) => ∃ own', Inv cap min.val B own' (view s') ∧ ¬ live (view s) i.val ∧ live (view s') i.val ∧
        ((view s').r i.val).off = off.val ∧ need.val ≤ ((view s').r i.val).size ∧ own' i.val = b ∧
        ∀ P, Keeps P own (view s) own' (view s') := by
  unfold State.take_cached_region at h
  have e0 : ∀ i : Usize, i = DUMMY_REGION ↔ i.val = 0 := by
    intro i; rw [← dummy_val]; exact UScalar.eq_equiv _ _
  split at h
  · rename_i hgt
    have hgt : min.val < need.val := by scalar_tac
    step1 h i hi
    split at h
    · simp only [ok.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h; rfl
    · rename_i hne
      obtain ⟨hE, hs⟩ := (find_empty_ok I hi).resolve_left (fun e => hne ((e0 i).mpr e))
      step1 h s1 h1
      have v1 := remove_view h1
      write h x hx
      simp only [core.option.Option.take, uncurry_apply_pair] at h
      step1 h b hb
      simp only [ok.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      have R := UzuSpec.Allocator.clear_remove_inv I hE (by rw [hs]; exact hgt)
      have v2 := take_buf_view hx
      rw [v1] at v2
      have bf : ((view s).r i.val).buf = some b := by
        have a := viewV_of hx
        have a : ((view s1).r i.val).buf = x.backing_buffer_when_free := by rw [show (view s1).r i.val = viewR x from a]; rfl
        rw [v1] at a; simp only [UzuSpec.Allocator.removeE_same] at a
        rw [a]; exact unwrap_eq_ok.mp hb
      refine ⟨own, ?_, fun l => hE.2.1 l.2, ?_, ?_, ?_, I.core.buf _ _ hE.1 bf, ?_⟩ <;> rw [v2]
      · exact R.1
      · exact R.2.1
      · simp only [UzuSpec.Allocator.clearBuf_fields, UzuSpec.Allocator.removeE_same]
        exact I.core.first _ hE.1 hE.2.2.2
      · simp only [UzuSpec.Allocator.clearBuf_fields, UzuSpec.Allocator.removeE_same]; omega
      · exact R.2.2
  · step1 h i hi
    split at h
    · simp only [ok.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h; rfl
    · rename_i hne
      obtain ⟨hL, hs⟩ := (find_free_ok I (by omega) hi).resolve_left (fun e => hne ((e0 i).mpr e))
      step1 h q hq
      obtain ⟨b, s1⟩ := q
      simp only [uncurry_apply_pair] at h
      obtain ⟨v1, bf⟩ := unlink_view hq (Inv.size8 I hL.1)
      have hb := I.core.buf _ _ hL.1 bf
      step1 h w hw
      have hw := whole_view hw
      rw [v1] at hw; simp only [UzuSpec.Allocator.unlink_same] at hw
      step1 h s2 h2
      have R : Inv cap min.val B own (view s2) ∧ live (view s2) i.val ∧ (∀ P, Keeps P own (view s) own (view s2)) ∧
          ((view s2).r i.val).size = ((view s).r i.val).size := by
        split at h2
        · rename_i hwt
          have hE : empty (view s) i.val := ⟨hL.1, hL.2.1, hw.mp hwt⟩
          have a := (UzuSpec.Allocator.unlink_remove_inv I hL hE).1
          rw [remove_view h2, v1]
          refine ⟨a.1, a.2.1, a.2.2, ?_⟩
          simp only [UzuSpec.Allocator.removeE_same, UzuSpec.Allocator.unlink_same]
        · rename_i hwt
          simp only [ok.injEq] at h2; subst h2
          have a := UzuSpec.Allocator.unlink_inv I hL (fun hE => hwt (hw.mpr hE.2.2))
          rw [v1]
          exact ⟨a.1, a.2.1, a.2.2, by simp only [UzuSpec.Allocator.unlink_same]⟩
      obtain ⟨R1, R2, R3, R4⟩ := R
      step1 h s3 h3
      read h x hx
      simp only [ok.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      obtain ⟨own', J1, J2, J3, J4, J5, J6⟩ := split_ok R1 R2 hn (by rw [R4]; exact hs) (fun _ => by rw [R4]; exact hL.2.2) hb h3
      have nl : ¬ live (view s) i.val := fun l => hL.2.1 l.2
      refine ⟨own', J1, nl, J2, ?_, J5, J3, fun P => ?_⟩
      · rw [show (view s3).r i.val = viewR x from viewV_of hx]; rfl
      · exact Keeps.all ((R3 (· ≠ i.val)).trans J6) (fun k hk e => nl (e ▸ hk)) P

/-- **A miss**: a new backing buffer is added and its first bytes are handed out. -/
theorem insert_ok {min size need i : Usize} (I : Inv cap min.val B own (view s))
    (hn : 0 < need.val ∧ need.val % 64 = 0) (hm : min.val % 64 = 0) (hs : size.val = Nat.max need.val min.val)
    {b : Buffer T} (hc : cap b = size.val) (hb : ¬ B b)
    (h : State.insert_backing_buffer s size need b = ok (i, s')) :
    ∃ own', Inv cap min.val (fun x => x = b ∨ B x) own' (view s') ∧ ¬ live (view s) i.val ∧ live (view s') i.val ∧
      ((view s').r i.val).off = 0 ∧ need.val ≤ ((view s').r i.val).size ∧ own' i.val = b ∧
      ∀ P, Keeps P own (view s) own' (view s') := by
  unfold State.insert_backing_buffer at h
  step1 h q hq
  obtain ⟨j, s1⟩ := q
  simp only [uncurry_apply_pair] at h
  step1 h s2 h2
  simp only [ok.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
  have hq := insert_view hq
  rw [dummy_val, show (0#usize : Usize).val = 0 from rfl] at hq
  have hmax : need.val ≤ size.val ∧ size.val % 64 = 0 ∧ (need.val < size.val → size.val = min.val) := by
    rw [hs]; rcases Nat.le_total need.val min.val with e | e
    · rw [show Nat.max need.val min.val = min.val from Nat.max_eq_right e]; exact ⟨e, hm, fun _ => rfl⟩
    · rw [show Nat.max need.val min.val = need.val from Nat.max_eq_left e]; exact ⟨Nat.le_refl _, hn.2, fun h => by omega⟩
  obtain ⟨I1, l1, o1, z1, n1, -, k1⟩ := UzuSpec.Allocator.insert_inv I ⟨by omega, hmax.2.1⟩ hc hb hq
  obtain ⟨own', J1, J2, J3, J4, J5, J6⟩ := split_ok I1 l1 hn (by rw [z1]; exact hmax.1)
    (fun h => by rw [z1] at h ⊢; rw [hmax.2.2 h]) (show upd own j.val b j.val = b by simp [upd]) h2
  have nl : ¬ live (view s) j.val := fun l => n1 l.1
  exact ⟨own', J1, nl, J2, J4.trans o1, J5, J3,
    fun P => Keeps.all ((k1 (· ≠ j.val)).trans J6) (fun k hk e => nl (e ▸ hk)) P⟩

theorem evict_ok {min max : Usize} (I : Inv cap min.val B own (view s)) {e e' : alloc.vec.Vec (Buffer T)}
    (h : State.evict_empty_backing_buffers s min max e = ok (s', e')) :
    Inv cap min.val B own (view s') ∧ ∀ P, Keeps P own (view s) own (view s') := by
  unfold State.evict_empty_backing_buffers at h
  step1 h q hq
  obtain ⟨v1, v2, v3, v4, v5, v6, v7⟩ := q
  simp only [uncurry_apply_pair, ok.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, -⟩ := h
  unfold State.evict_empty_backing_buffers_loop at hq
  refine loop_ok
    (fun p : State T × alloc.vec.Vec (Buffer T) =>
      Inv cap min.val B own (view p.1) ∧ ∀ P, Keeps P own (view s) own (view p.1))
    (fun r => Inv cap min.val B own (view ⟨r.1, r.2.1, r.2.2.1, r.2.2.2.1, r.2.2.2.2.1, r.2.2.2.2.2.1⟩) ∧
      ∀ P, Keeps P own (view s) own (view ⟨r.1, r.2.1, r.2.2.1, r.2.2.2.1, r.2.2.2.2.1, r.2.2.2.2.2.1⟩))
    ?_ ⟨I, fun P => Keeps.refl P own (view s)⟩ hq
  rintro ⟨a, ev⟩ y ⟨J, K⟩ hy
  simp only at hy
  unfold State.evict_empty_backing_buffers_loop.body at hy
  split at hy
  swap
  · simp only [ok.injEq] at hy; subst hy; exact ⟨J, K⟩
  read hy x hx
  rw [dummy_val] at hx
  have vx : ((view a).r 0).nextE = x.next_empty_backing_buffer.val := by rw [show (view a).r 0 = viewR x from viewV_of hx]; rfl
  generalize x.next_empty_backing_buffer = i at vx hy
  step1 hy a1 h1
  have h1 := remove_view h1
  read hy x1 hx1
  have sz : ((view a).r i.val).size = x1.size.val := by
    have a : ((view a1).r i.val).size = x1.size.val := by rw [show (view a1).r i.val = viewR x1 from viewV_of hx1]; rfl
    rw [h1] at a; simpa only [UzuSpec.Allocator.removeE_same] using a
  step1 hy q h2
  obtain ⟨a2, b⟩ := q
  simp only [uncurry_apply_pair] at hy
  step1 hy ev' hev
  step1 hy w hw
  simp only [ok.injEq] at hy; subst hy
  have hw := recycle_view hw
  have hi : i.val ≠ 0 := by
    intro e0
    rw [e0, J.core.dsize] at sz
    rw [ite_eq_left (show x1.size ≤ min by scalar_tac)] at h2
    step1 h2 q hq
    unfold State.unlink_from_free_list at hq
    read hq x2 hx2
    step1 hq c hc
    rw [hx1] at hx2; cases hx2
    exact free_list_index_zero sz.symm hc
  have hE : empty (view a) i.val := by
    have := (J.empties.next 0 (.inl rfl)).1
    rw [vx] at this; exact this.resolve_left hi
  have R : Inv cap min.val B own (view a2) ∧ live (view a2) i.val ∧ (∀ P, Keeps P own (view a) own (view a2)) ∧
      ((view a2).r i.val).nextB = 0 ∧ ((view a2).r i.val).prevB = 0 := by
    split at h2
    · rename_i hle
      step1 h2 q hq
      obtain ⟨b', a3⟩ := q
      simp only [uncurry_apply_pair, ok.injEq, Prod.mk.injEq] at h2
      obtain ⟨rfl, rfl⟩ := h2
      have hle : ((view a).r i.val).size ≤ min.val := by rw [sz]; exact hle
      have hv := (unlink_view hq (by rw [h1]; simp only [UzuSpec.Allocator.removeE_same]; exact Inv.size8 J hE.1)).1
      have a := (UzuSpec.Allocator.unlink_remove_inv J ⟨hE.1, hE.2.1, hle⟩ hE).2
      rw [hv, h1]
      refine ⟨a.1, a.2.1, a.2.2, ?_⟩
      simp only [UzuSpec.Allocator.unlink_same, UzuSpec.Allocator.removeE_same]; exact hE.2.2
    · rename_i hgt
      have hgt : min.val < ((view a).r i.val).size := by rw [sz]; scalar_tac
      write h2 x2 hx2
      simp only [core.option.Option.take, uncurry_apply_pair] at h2
      skip1 h2
      simp only [ok.injEq, Prod.mk.injEq] at h2
      obtain ⟨rfl, -⟩ := h2
      have v2 := take_buf_view hx2
      have a := UzuSpec.Allocator.clear_remove_inv J hE hgt
      rw [v2, h1]
      refine ⟨a.1, a.2.1, a.2.2, ?_⟩
      simp only [UzuSpec.Allocator.clearBuf_fields, UzuSpec.Allocator.removeE_same]; exact hE.2.2
  obtain ⟨R1, R2, R3, R4, R5⟩ := R
  have c := UzuSpec.Allocator.recycle_inv R1 R2 R4 R5
  simp only
  rw [hw]
  have nl : ¬ live (view a) i.val := fun l => hE.2.1 l.2
  exact ⟨c.1, fun P => (K P).trans (Keeps.all ((R3 (· ≠ i.val)).trans c.2) (fun k hk e => nl (e ▸ hk)) P)⟩

/-- A free neighbour is a region in a free list, next to the released one. -/
theorem free_neighbour {min : Nat} (I : Inv cap min B own (view s)) {j : Nat} {x : Region T}
    (hx : s.regions.val[j]? = some x) (hb : core.option.Option.is_some x.backing_buffer_when_free = true)
    (hu : j = 0 ∨ used (view s) j) (hn : j ≠ 0 → ((view s).r j).nextB ≠ 0 ∨ ((view s).r j).prevB ≠ 0) :
    j ≠ 0 ∧ listed min (view s) j ∧ ¬ empty (view s) j := by
  have vx : ((view s).r j).buf = x.backing_buffer_when_free := by rw [show (view s).r j = viewR x from viewV_of hx]; rfl
  have hb : ((view s).r j).buf ≠ none := by
    rw [vx]; intro e; rw [e] at hb; simp [core.option.Option.is_some] at hb
  have h0 : j ≠ 0 := fun e => hb (e ▸ I.core.dbuf)
  have hn := hn h0
  exact ⟨h0, I.listed_of_neighbour (hu.resolve_left h0) hb hn, fun e => by rcases hn with h | h; exact h e.2.2.1; exact h e.2.2.2⟩

/-- **Release**: the other handed-out regions stay as they were. -/
theorem release_ok {min max i : Usize} (I : Inv cap min.val B own (view s)) (hi : live (view s) i.val) {b : Buffer T}
    (hb : own i.val = b) {e e' : alloc.vec.Vec (Buffer T)}
    (h : State.release_region s i b min max e = ok (s', e')) :
    Inv cap min.val B own (view s') ∧ Keeps (· ≠ i.val) own (view s) own (view s') := by
  unfold State.release_region at h
  read h x hx
  have vx : (view s).r i.val = viewR x := viewV_of hx
  have vn : ((view s).r i.val).nextB = x.next_in_backing_buffer.val := by rw [vx]; rfl
  have vp : ((view s).r i.val).prevB = x.previous_in_backing_buffer.val := by rw [vx]; rfl
  generalize x.next_in_backing_buffer = r at vn h
  generalize x.previous_in_backing_buffer = l at vp h
  read h xr hr
  step1 h s1 h1
  -- after the right neighbour
  have R1 : Inv cap min.val B own (view s1) ∧ live (view s1) i.val ∧ Keeps (· ≠ i.val) own (view s) own (view s1) ∧
      ((view s1).r i.val).prevB = l.val := by
    split at h1
    · rename_i hf
      have nx := I.core.next i.val hi.1
      rw [vn] at nx
      obtain ⟨r0, rL, rE⟩ := free_neighbour I hr hf (nx.imp id (·.1)) (fun h0 => .inr (by
        rw [(nx.resolve_left h0).2.2.2]; exact hi.1.1))
      step1 h1 q hq
      obtain ⟨b', s2⟩ := q
      simp only [uncurry_apply_pair] at h1
      have hv := (unlink_view hq (Inv.size8 I rL.1)).1
      have hm := merge_view h1
      have a := UzuSpec.Allocator.unlink_inv I rL rE
      rw [← hv] at a
      have li := (a.2.2 (fun _ => True) i.val trivial hi).1
      have hn2 : ((view s2).r i.val).nextB = r.val := by rw [hv]; simp only [UzuSpec.Allocator.unlink_same]; exact vn
      have m := UzuSpec.Allocator.merge_inv a.1 li a.2.1 hn2
      rw [hm]
      have nl : ¬ live (view s) r.val := fun l => rL.2.1 l.2
      refine ⟨m.1, m.2.1, ?_, ?_⟩
      · intro k hk hl
        exact ((a.2.2 (fun k => k ≠ i.val ∧ k ≠ r.val)).trans m.2.2) k ⟨hk, fun e => nl (e ▸ hl)⟩ hl
      · have f := UzuSpec.Allocator.merge_fields (view s2) i.val r.val i.val
        rw [f.2.2.2.2.2.2.2.2, ite_eq_right, hv]
        · simp only [UzuSpec.Allocator.unlink_same]; exact vp
        · intro e
          rcases a.1.core.next r.val a.2.1.1 with c | c
          · exact hi.1.1 (e.trans c)
          · have := c.2.2.2; rw [← e, hv] at this
            simp only [UzuSpec.Allocator.unlink_same] at this
            -- the region before `i` would be `r`, which also comes after it
            have o1 := (nx.resolve_left r0).2.2.1
            have o2 := (I.core.next r.val rL.1)
            have e2 : ((view s).r r.val).nextB = i.val := by rw [hv] at e; simpa only [UzuSpec.Allocator.unlink_same] using e.symm
            rw [e2] at o2
            have o2 := (o2.resolve_left hi.1.1).2.2.1
            have := (I.core.size i.val hi.1).1
            omega
    · simp only [ok.injEq] at h1; subst h1
      exact ⟨I, hi, Keeps.refl _ _ _, vp⟩
  obtain ⟨I1, l1, K1, p1⟩ := R1
  read h xl hl
  step1 h q h2
  obtain ⟨s2, j⟩ := q
  simp only [uncurry_apply_pair] at h
  -- after the left neighbour
  have R2 : Inv cap min.val B own (view s2) ∧ live (view s2) j.val ∧ Keeps (· ≠ i.val) own (view s) own (view s2) ∧
      own j.val = b ∧ (j = i ∨ ¬ live (view s) j.val) := by
    split at h2
    · rename_i hf
      have pv := I1.core.prev i.val l1.1
      rw [p1] at pv
      obtain ⟨r0, rL, rE⟩ := free_neighbour I1 hl hf (pv.imp id (·.1)) (fun h0 => .inl (by
        rw [(pv.resolve_left h0).2]; exact hi.1.1))
      step1 h2 q hq
      obtain ⟨b', s3⟩ := q
      simp only [uncurry_apply_pair] at h2
      step1 h2 s4 h4
      simp only [ok.injEq, Prod.mk.injEq] at h2
      obtain ⟨rfl, rfl⟩ := h2
      have hv := (unlink_view hq (Inv.size8 I1 rL.1)).1
      have hm := merge_view h4
      have a := UzuSpec.Allocator.unlink_inv I1 rL rE
      rw [← hv] at a
      have li := (a.2.2 (fun _ => True) i.val trivial l1).1
      have hn2 : ((view s3).r l.val).nextB = i.val := by
        rw [hv]; simp only [UzuSpec.Allocator.unlink_same]; exact (pv.resolve_left r0).2
      have m := UzuSpec.Allocator.merge_inv a.1 a.2.1 li hn2
      rw [hm]
      have nl : ¬ live (view s1) l.val := fun l => rL.2.1 l.2
      have nl0 : ¬ live (view s) l.val := by
        intro c
        by_cases e : l.val = i.val
        · rw [e] at nl; exact nl l1
        · exact nl (K1 l.val e c).1
      refine ⟨m.1, m.2.1, K1.trans ?_, ?_, .inr nl0⟩
      · intro k hk hl
        exact ((a.2.2 (fun k => k ≠ l.val ∧ k ≠ i.val)).trans m.2.2) k ⟨fun e => nl (e ▸ hl), hk⟩ hl
      · have nx := I1.core.next l.val rL.1
        rw [(pv.resolve_left r0).2] at nx
        rw [← (nx.resolve_left hi.1.1).2.1]; exact hb
    · simp only [ok.injEq, Prod.mk.injEq] at h2; obtain ⟨rfl, rfl⟩ := h2
      exact ⟨I1, l1, K1, hb, .inl rfl⟩
  obtain ⟨I2, l2, K2, o2, j2⟩ := R2
  have fin : ∀ {m : St (Buffer T)}, Keeps (· ≠ j.val) own (view s2) own m → Keeps (· ≠ i.val) own (view s) own m := by
    intro m hk k hki hl
    have c := K2 k hki hl
    have hkj : k ≠ j.val := by
      rcases j2 with rfl | j2
      · exact hki
      · exact fun e => j2 (e ▸ hl)
    have d := hk k hkj c.1
    exact ⟨d.1, d.2.1.trans c.2.1, d.2.2.1.trans c.2.2.1, d.2.2.2.trans c.2.2.2⟩
  have clone : ∀ {y : Buffer T}, alloc.rcs.arc.Arc.Insts.CoreCloneClone.clone
      alloc.alloc.Global.Insts.CoreAllocAllocatorClone b = ok y → y = own j.val := by
    intro y hy; rw [o2]
    simp only [alloc.rcs.arc.Arc.Insts.CoreCloneClone.clone, ok.injEq] at hy; exact hy.symm
  step1 h w hw
  have hw := whole_view hw
  split at h
  · rename_i hwt
    have hwt := hw.mp hwt
    read h x3 h3
    have sz : ((view s2).r j.val).size = x3.size.val := by rw [show (view s2).r j.val = viewR x3 from viewV_of h3]; rfl
    split at h
    · step1 h v hv
      simp only [ok.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, -⟩ := h
      rw [recycle_view hv]
      have a := UzuSpec.Allocator.recycle_inv I2 l2 hwt.1 hwt.2
      exact ⟨a.1, fin a.2⟩
    · step1 h s3 h4
      step1 h s4 h5
      have h5 := push_view h5
      have R3 : Inv cap min.val B own (view s4) ∧ Keeps (· ≠ j.val) own (view s2) own (view s4) := by
        rw [h5]
        split at h4
        · rename_i hle
          step1 h4 y hy
          cases clone hy
          rw [link_view h4 (Inv.size8 I2 l2.1)]
          exact UzuSpec.Allocator.link_push_inv I2 l2 hwt (by rw [sz]; exact hle)
        · rename_i hgt
          step1 h4 y hy
          cases clone hy
          write h4 x4 h6
          simp only [ok.injEq] at h4; subst h4
          rw [set_buf_view h6]
          exact UzuSpec.Allocator.set_push_inv I2 l2 hwt (by rw [sz]; scalar_tac)
      have E := evict_ok R3.1 h
      exact ⟨E.1, fin (R3.2.trans (E.2 _))⟩
  · rename_i hwf
    step1 h y hy
    cases clone hy
    step1 h s3 h4
    simp only [ok.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, -⟩ := h
    rw [link_view h4 (Inv.size8 I2 l2.1)]
    have a := UzuSpec.Allocator.link_inv I2 l2 (fun c => hwf (hw.mpr c))
    exact ⟨a.1, fin a.2⟩

theorem new_ok {min : Nat} (own : Nat → Buffer T) (h : State.new T = ok s) :
    Inv cap min (fun _ => False) own (view s) ∧ ∀ k, ¬ live (view s) k := by
  unfold State.new at h
  step1 h q hq
  obtain ⟨j, s1⟩ := q
  simp only [uncurry_apply_pair, ok.injEq] at h; subst h
  have hq := insert_view hq
  rw [dummy_val, show (0#usize : Usize).val = 0 from rfl] at hq
  simp only [UzuSpec.Allocator.insert, view] at hq
  have es : (List.map (fun x : Usize => x.val) (alloc.vec.Vec.new Usize).val).reverse = [] := by simp
  rw [es] at hq
  simp only [Prod.mk.injEq] at hq
  have hq := hq.2
  have e1 : (view s1).n = 1 := by rw [show view s1 = _ from hq.symm]; simp
  have e2 : (view s1).slots = [] := by rw [show view s1 = _ from hq.symm]
  have e3 : (view s1).r 0 = UzuSpec.Allocator.fresh 0 0 0 0 := by rw [show view s1 = _ from hq.symm]; simp
  have e4 : ∀ c, (view s1).heads c = 0 := by
    intro c; rw [show view s1 = _ from hq.symm]
    simp only [Array.repeat_val, List.getElem?_replicate]
    split <;> simp [dummy_val]
  have nu : ∀ k, ¬ used (view s1) k := by
    intro k hk; have := hk.1; have := hk.2.1; rw [e1] at this; omega
  refine ⟨⟨⟨by omega, by rw [e3]; rfl, by rw [e3]; rfl, by rw [e2]; exact List.nodup_nil, by rw [e2]; simp,
    fun i _ h => absurd h (nu i), fun i h => absurd h (nu i), fun i h => absurd h (nu i), fun i h => absurd h (nu i),
    fun i h => absurd h (nu i), fun i h => absurd h (nu i), fun i _ h => absurd h (nu i), fun i h => absurd h (nu i),
    fun i h => absurd h (nu i)⟩, ⟨fun i h => absurd h.1 (nu i), fun i h => absurd h.1 (nu i),
    fun i h => absurd h.1 (nu i), fun c h => absurd (e4 c) h⟩, ⟨fun i h => absurd h.1 (nu i), ?_, ?_⟩⟩,
    fun k h => nu k h.1⟩
  · rintro i (rfl | h)
    · simp [e3, UzuSpec.Allocator.fresh]
    · exact absurd h.1 (nu i)
  · rintro i (rfl | h)
    · simp [e3, UzuSpec.Allocator.fresh]
    · exact absurd h.1 (nu i)

/-! ## Any sequence of calls -/

/-- What `allocate` hands out. -/
structure Block (T : Type) where
  region : Usize
  offset : Nat
  size : Nat
  buffer : Buffer T

/-- `Reached cap min max s given blocks`: some sequence of calls leads from `State::new()` to `s`, `given` are the
buffers `upstream` returned so far and `blocks` the blocks in use. Sizes are the ones `allocate` passes on, rounded up
to 64. A miss and the insertion after it are separate steps, because the lock is released in between. -/
inductive Reached (cap : Buffer T → Nat) (min max : Usize) : State T → List (Buffer T) → List (Block T) → Prop
  | new {s : State T} : State.new T = ok s → Reached cap min max s [] []
  | hit {s s' : State T} {G H need i off b} : Reached cap min max s G H → 0 < need.val → need.val % 64 = 0 →
      State.take_cached_region s need min = ok (some (i, off, b), s') →
      Reached cap min max s' G (⟨i, off.val, need.val, b⟩ :: H)
  | miss {s s' : State T} {G H need} : Reached cap min max s G H → 0 < need.val → need.val % 64 = 0 →
      State.take_cached_region s need min = ok (none, s') → Reached cap min max s' G H
  | insert {s s' : State T} {G H size need i b} : Reached cap min max s G H → 0 < need.val → need.val % 64 = 0 →
      size.val = Nat.max need.val min.val → b ∉ G → cap b = size.val →
      State.insert_backing_buffer s size need b = ok (i, s') →
      Reached cap min max s' (b :: G) (⟨i, 0, need.val, b⟩ :: H)
  | release {s s' : State T} {G H₁ H₂ h e e'} : Reached cap min max s G (H₁ ++ h :: H₂) →
      State.release_region s h.region h.buffer min max e = ok (s', e') → Reached cap min max s' G (H₁ ++ H₂)

def Good (own : Nat → Buffer T) (s : State T) (h : Block T) : Prop :=
  live (view s) h.region.val ∧ ((view s).r h.region.val).off = h.offset ∧ h.size ≤ ((view s).r h.region.val).size ∧
    own h.region.val = h.buffer

theorem Good.keep {P : Nat → Prop} {own' : Nat → Buffer T} {h : Block T} (g : Good own s h)
    (k : Keeps P own (view s) own' (view s')) (hp : P h.region.val) : Good own' s' h := by
  have a := k _ hp g.1
  exact ⟨a.1, a.2.1.trans g.2.1, by rw [a.2.2.1]; exact g.2.2.1, a.2.2.2.trans g.2.2.2⟩

theorem reached_inv [hT : Nonempty T] {min max : Usize} (hm : min.val % 64 = 0) {G : List (Buffer T)} {H : List (Block T)}
    (h : Reached cap min max s G H) : ∃ own, Inv cap min.val (· ∈ G) own (view s) ∧ (∀ b ∈ H, Good own s b) ∧
      H.Pairwise (fun a b => a.region.val ≠ b.region.val) := by
  induction h with
  | @new s h =>
    obtain ⟨x⟩ := hT
    have a := (new_ok (cap := cap) (min := min.val) (fun _ => ⟨0, x⟩) h).1
    exact ⟨_, by simpa only [List.not_mem_nil] using a, by simp, List.Pairwise.nil⟩
  | hit _ h1 h2 h ih =>
    obtain ⟨own, I, J, K⟩ := ih
    obtain ⟨own', R1, R2, R3, R4, R5, R6, R7⟩ := take_ok I ⟨h1, h2⟩ h
    refine ⟨own', R1, ?_, List.pairwise_cons.mpr ⟨fun b hb e => R2 ?_, K⟩⟩
    · intro b hb
      rcases List.mem_cons.mp hb with rfl | hb
      · exact ⟨R3, R4, R5, R6⟩
      · exact (J b hb).keep (R7 (fun _ => True)) trivial
    · rw [show _ = b.region.val from e]; exact (J b hb).1
  | miss _ h1 h2 h ih =>
    obtain ⟨own, I, J, K⟩ := ih
    have := take_ok I ⟨h1, h2⟩ h
    simp only at this; subst this; exact ⟨own, I, J, K⟩
  | insert _ h1 h2 h3 h4 h5 h ih =>
    obtain ⟨own, I, J, K⟩ := ih
    obtain ⟨own', R1, R2, R3, R4, R5, R6, R7⟩ := insert_ok I ⟨h1, h2⟩ hm h3 h5 h4 h
    refine ⟨own', by simpa only [List.mem_cons] using R1, ?_, List.pairwise_cons.mpr ⟨fun b hb e => R2 ?_, K⟩⟩
    · intro b hb
      rcases List.mem_cons.mp hb with rfl | hb
      · exact ⟨R3, R4, R5, R6⟩
      · exact (J b hb).keep (R7 (fun _ => True)) trivial
    · rw [show _ = b.region.val from e]; exact (J b hb).1
  | @release s s' G H₁ H₂ h e e' _ hr ih =>
    obtain ⟨own, I, J, K⟩ := ih
    have g := J h (by simp)
    have R := release_ok I g.1 g.2.2.2 hr
    have K' := (List.pairwise_middle (fun h => Ne.symm h)).mp K
    have K' := List.pairwise_cons.mp K'
    refine ⟨own, R.1, fun b hb => ?_, K'.2⟩
    exact (J b (by simp only [List.mem_append, List.mem_cons] at hb ⊢; tauto)).keep R.2 (Ne.symm (K'.1 b hb))

/-- **Live blocks never overlap.** After any sequence of calls, two different blocks in use that lie in the same
buffer have disjoint byte ranges. -/
theorem live_blocks_disjoint {min max : Usize} (hm : min.val % 64 = 0) {G : List (Buffer T)} {H : List (Block T)}
    (h : Reached cap min max s G H) :
    H.Pairwise (fun a b => a.buffer = b.buffer → a.offset + a.size ≤ b.offset ∨ b.offset + b.size ≤ a.offset) := by
  cases H with
  | nil => exact List.Pairwise.nil
  | cons h0 H0 =>
  have : Nonempty T := ⟨h0.buffer.value⟩
  generalize h0 :: H0 = H at h ⊢
  obtain ⟨own, I, J, K⟩ := reached_inv hm h
  refine (List.pairwise_iff_getElem.mpr fun i j hi hj hij => ?_)
  have k := List.pairwise_iff_getElem.mp K i j hi hj hij
  have a := J _ (List.getElem_mem hi)
  have b := J _ (List.getElem_mem hj)
  intro e
  have := I.core.disj _ _ a.1.1 b.1.1 k (by rw [a.2.2.2, b.2.2.2]; exact e)
  have a1 := a.2.1; have a2 := a.2.2.1; have b1 := b.2.1; have b2 := b.2.2.1
  omega

/-- **Blocks stay inside their buffer.** -/
theorem live_blocks_in_bounds {min max : Usize} (hm : min.val % 64 = 0) {G : List (Buffer T)} {H : List (Block T)}
    (h : Reached cap min max s G H) : ∀ b ∈ H, b.buffer ∈ G ∧ b.offset + b.size ≤ cap b.buffer := by
  intro b hb
  have : Nonempty T := ⟨b.buffer.value⟩
  obtain ⟨own, I, J, K⟩ := reached_inv hm h
  have g := J b hb
  have a := I.core.fits _ g.1.1
  have c := I.core.known _ g.1.1
  rw [g.2.2.2] at a c
  have g1 := g.2.1; have g2 := g.2.2.1
  exact ⟨c, by omega⟩

end UzuEngine.Allocator

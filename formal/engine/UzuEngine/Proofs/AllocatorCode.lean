import UzuEngine.Allocator.Funs
import UzuEngine.Proofs.Tlsf
import UzuSpec.Allocator
/-!
# The translated allocator computes the model's operations

`view s` forgets what the model does not need (bitmaps, the byte counter). Each lemma says: when the Rust function
returns, the view of its result is the model's operation applied to the view of its input.
-/
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine.Allocator
open backends.common.allocator.block.state backends.common.allocator.block.region
open UzuSpec.Allocator (St cls)

variable {T : Type}

abbrev Buffer (T : Type) := alloc.rcs.arc.Arc T
abbrev Regions (T : Type) := alloc.vec.Vec (Region T)

theorem bind_eq_ok {α β : Type _} {x : Result α} {f : α → Result β} {r : β} :
    Std.bind x f = ok r ↔ ∃ a, x = ok a ∧ f a = ok r := by
  cases x <;> simp

/-! ## Loops, when neither termination nor the absence of panics is claimed -/

section
open Aeneas.Data.Coinductive
unseal Result

@[reducible] def anyWP : EffectWP RustEffect where
  State := Unit
  wp _ _ _ := True
instance : EffectWP.Monotonic anyWP where
  wp_monotonic _ := by intros; trivial
instance : EffectWP.Conjunctive anyWP where
  wp_conj := by intros; trivial

/-- If `m` returns, its value satisfies `p`. -/
def IfOk {α : Type _} (m : Result α) (p : α → Prop) : Prop := DWLP anyWP m (fun a _ => p a) ()

theorem ifOk_ok {α : Type _} {x : α} {p : α → Prop} : IfOk (ok x) p ↔ p x := DWLP.ret_iff

theorem ifOk_bind {α β : Type _} {m : Result α} {k : α → Result β} {p : α → Prop} {q : β → Prop}
    (h : IfOk m p) (hk : ∀ x, p x → IfOk (k x) q) : IfOk (Std.bind m k) q :=
  DWLP.bind (k := k) h fun v _ => hk v

theorem ifOk_self {α : Type _} (m : Result α) : IfOk m (fun a => m = ok a) := by
  cases m
  · exact ifOk_ok.mpr rfl
  · exact DWLP.vis trivial
  · exact DWLP.div

theorem loop_ok {α β : Type _} {body : α → Result (ControlFlow α β)} (inv : α → Prop) (post : β → Prop)
    (h : ∀ x y, inv x → body x = ok y → match y with | .cont x' => inv x' | .done r => post r)
    {x : α} {r : β} (hx : inv x) (hr : loop body x = ok r) : post r := by
  have key : ∀ x, IfOk (loop body x) (fun r => inv x → post r) := by
    refine loop.fixpoint_induct body (fun f => ∀ x, IfOk (f x) (fun r => inv x → post r)) ?_ ?_
    · exact Lean.Order.admissible_pi_apply (fun x m => IfOk m (fun r => inv x → post r))
        (fun x => DWLP.admissible anyWP _ ())
    · intro f _ hf x
      refine ifOk_bind (ifOk_self (body x)) ?_
      intro y hy
      have := fun hx => h x y hx hy
      cases y with
      | cont x' => exact DWLP.mono (hf x') (fun r _ hr hx => hr (this hx))
      | done r' => exact ifOk_ok.mpr this
  have := key x
  rw [hr] at this
  exact ifOk_ok.mp this hx
end

/-! ## The view -/

def viewR (x : Region T) : UzuSpec.Allocator.Region (Buffer T) :=
  ⟨x.backing_buffer_when_free, x.backing_buffer_offset.val, x.size.val, x.previous_in_backing_buffer.val,
    x.next_in_backing_buffer.val, x.previous_in_free_list.val, x.next_in_free_list.val,
    x.previous_empty_backing_buffer.val, x.next_empty_backing_buffer.val⟩

def viewV (v : Regions T) (i : Nat) : UzuSpec.Allocator.Region (Buffer T) :=
  match v.val[i]? with
  | some x => viewR x
  | none => UzuSpec.Allocator.fresh 0 0 0 0

def view (s : State T) : St (Buffer T) where
  n := s.regions.val.length
  r := viewV s.regions
  slots := (s.recycled_region_slots.val.map (·.val)).reverse
  heads c := ((s.free_list_heads.val[c]?).map (·.val)).getD 0

theorem viewV_of {v : Regions T} {i : Nat} {x : Region T} (h : v.val[i]? = some x) : viewV v i = viewR x := by
  simp only [viewV, h]

theorem viewV_set {v : Regions T} {i : Usize} {x : Region T} (h : v.val[i.val]? = some x) (y : Region T) (j : Nat) :
    viewV (v.set i y) j = if j = i.val then viewR y else viewV v j := by
  have hi : i.val < v.val.length := (List.getElem?_eq_some_iff.mp h).1
  simp only [viewV, alloc.vec.Vec.set_val_eq, List.getElem?_set]
  by_cases e : i.val = j
  · subst e; simp [hi]
  · simp [e, Ne.symm e]

theorem index_eq_ok {v : Regions T} {i : Usize} {x : Region T} :
    alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice (Region T)) v i = ok x ↔ v.val[i.val]? = some x := by
  rw [alloc.vec.Vec.index_slice_index]
  simp only [alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq]
  cases v.val[i.val]? <;> simp

theorem index_mut_eq_ok {v : Regions T} {i : Usize} {p : Region T × (Region T → Regions T)} :
    alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice (Region T)) v i = ok p ↔
      v.val[i.val]? = some p.1 ∧ p.2 = v.set i := by
  rw [alloc.vec.Vec.index_mut_slice_index]
  simp only [alloc.vec.Vec.index_mut_usize, alloc.vec.Vec.index_usize, alloc.vec.Vec.getElem?_Nat_eq]
  obtain ⟨a, b⟩ := p
  cases v.val[i.val]? <;> simp [Prod.ext_iff, eq_comm]

theorem push_eq_ok {α : Type _} {v w : alloc.vec.Vec α} {x : α} (h : alloc.vec.Vec.push v x = ok w) :
    w.val = v.val ++ [x] := by
  unfold alloc.vec.Vec.push at h
  simp only at h
  split at h
  · simp only [ok.injEq] at h; subst h; simp
  · simp at h

theorem array_index_eq_ok {α : Type _} {n : Usize} {a : Array α n} {i : Usize} {x : α} :
    Array.index_usize a i = ok x ↔ a.val[i.val]? = some x := by
  simp only [Array.index_usize, Array.getElem?_Usize_eq]
  cases a.val[i.val]? <;> simp

theorem array_update_eq_ok {α : Type _} {n : Usize} {a b : Array α n} {i : Usize} {x : α}
    (h : Array.update a i x = ok b) : i.val < a.val.length ∧ b.val = a.val.set i.val x := by
  simp only [Array.update, Array.getElem?_Usize_eq] at h
  cases e : a.val[i.val]? with
  | none => simp [e] at h
  | some y =>
    simp only [e, ok.injEq] at h; subst h
    exact ⟨(List.getElem?_eq_some_iff.mp e).1, by simp⟩

theorem unwrap_eq_ok {α : Type _} {o : Option α} {x : α} : core.option.Option.unwrap o = ok x ↔ o = some x := by
  cases o <;> simp [core.option.Option.unwrap]

theorem usize_add {a b c : Usize} (h : a + b = ok c) : c.val = a.val + b.val := by
  have := UScalar.add_equiv a b; rw [h] at this; exact this.2.1

theorem usize_sub {a b c : Usize} (h : a - b = ok c) : a.val = c.val + b.val := by
  have := UScalar.sub_equiv a b; rw [h] at this; exact this.2.1

theorem dummy_val : (DUMMY_REGION : Usize).val = 0 := by simp [DUMMY_REGION]

/-- `free_list_index` of a size is its class, whenever it returns. -/
theorem free_list_index_ok {size c : Usize} (h : free_list_index size = ok c) (hs : 8 ≤ size.val) :
    c.val = cls size.val := by
  have := free_list_index_spec size hs
  rw [h] at this; simpa using this

theorem free_list_index_zero {size c : Usize} (hs : size.val = 0) : free_list_index size ≠ ok c := by
  unfold free_list_index core.num.Usize.ilog2
  simp [hs]

/-! ## Functions that change the links -/

theorem heads_set {a b : Array Usize 512#usize} {c x : Usize} (h : Array.update a c x = ok b) (d : Nat) :
    ((b.val[d]?).map (·.val)).getD 0 = if d = c.val then x.val else ((a.val[d]?).map (·.val)).getD 0 := by
  obtain ⟨hc, hb⟩ := array_update_eq_ok h
  rw [hb, List.getElem?_set]
  by_cases e : c.val = d
  · rw [ite_eq_left e, ite_eq_left hc, ite_eq_left e.symm]; rfl
  · rw [ite_eq_right e, ite_eq_right (Ne.symm e)]

theorem bind_index {β : Type _} {v : Regions T} {i : Usize} {f : Region T → Result β} {r : β} :
    Std.bind (alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice (Region T)) v i) f = ok r ↔
      ∃ x, v.val[i.val]? = some x ∧ f x = ok r := by
  simp only [bind_eq_ok, index_eq_ok]

theorem bind_index_mut {β : Type _} {v : Regions T} {i : Usize} {f : Region T × (Region T → Regions T) → Result β}
    {r : β} : Std.bind (alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice (Region T)) v i) f = ok r ↔
      ∃ x, v.val[i.val]? = some x ∧ f (x, v.set i) = ok r := by
  simp only [bind_eq_ok, index_mut_eq_ok]
  constructor
  · rintro ⟨⟨a, b⟩, ⟨h1, h2⟩, h3⟩; exact ⟨a, h1, by simp only at h2; rw [← h2]; exact h3⟩
  · rintro ⟨x, h1, h2⟩; exact ⟨(x, v.set i), ⟨h1, rfl⟩, h2⟩

theorem set_length (v : Regions T) (i : Usize) (x : Region T) : (v.set i x).val.length = v.val.length := by simp

/-! One step of `h : Std.bind m f = ok r`: `read` and `write` for the region table, `step` for the rest. -/
macro "read" h:ident x:ident e:ident : tactic =>
  `(tactic| (rw [bind_index] at $h:ident; obtain ⟨$x, $e, $h⟩ := $h:ident; try simp only [uncurry_apply_pair] at $h:ident))
macro "write" h:ident x:ident e:ident : tactic =>
  `(tactic| (rw [bind_index_mut] at $h:ident; obtain ⟨$x, $e, $h⟩ := $h:ident;
             try simp only [uncurry_apply_pair] at $h:ident))
macro "step1" h:ident x:ident e:ident : tactic =>
  `(tactic| (rw [bind_eq_ok] at $h:ident; obtain ⟨$x, $e, $h⟩ := $h:ident; try simp only [uncurry_apply_pair] at $h:ident))
macro "skip1" h:ident : tactic =>
  `(tactic| (rw [bind_eq_ok] at $h:ident; obtain ⟨_, -, $h⟩ := $h:ident; try simp only [uncurry_apply_pair] at $h:ident))

abbrev MR (T : Type) := UzuSpec.Allocator.Region (Buffer T)

def modF (r : Nat → MR T) (i : Nat) (f : MR T → MR T) : Nat → MR T := fun j => if j = i then f (r i) else r j

theorem modF_modF (r : Nat → MR T) (i : Nat) (f g : MR T → MR T) :
    modF (modF r i f) i g = modF r i (fun x => g (f x)) := by
  funext j; simp only [modF]; split <;> simp

/-- A write to the region table changes the same fields in the view. -/
theorem viewV_mod {v : Regions T} {i : Usize} {x y : Region T} (h : v.val[i.val]? = some x) (f : MR T → MR T)
    (hf : viewR y = f (viewR x)) : viewV (v.set i y) = modF (viewV v) i.val f := by
  funext j; rw [viewV_set h, modF, viewV_of h, hf]

theorem st_ext {a b : St (Buffer T)} (h1 : a.n = b.n) (h2 : a.r = b.r) (h3 : a.slots = b.slots)
    (h4 : ∀ c, a.heads c = b.heads c) : a = b := by
  cases a; cases b; simp only [St.mk.injEq] at *; exact ⟨h1, h2, h3, funext h4⟩

theorem head_view (s : State T) {c o : Usize} (h : s.free_list_heads.index_usize c = ok o) :
    (view s).heads c.val = o.val := by
  rw [array_index_eq_ok] at h
  simp only [view]; rw [h]; rfl

theorem link_view {s s' : State T} {i : Usize} {b : Buffer T} (h : State.link_into_free_list s i b = ok s')
    (hs : 8 ≤ ((view s).r i.val).size) : view s' = UzuSpec.Allocator.link (view s) i.val b := by
  unfold State.link_into_free_list at h
  read h x hx
  step1 h c hc
  iterate 4 skip1 h
  step1 h o ho
  step1 h a ha
  write h x1 h1; write h x2 h2; write h x3 h3; write h x4 h4
  iterate 6 skip1 h
  simp only [ok.injEq] at h
  have vx : (view s).r i.val = viewR x := viewV_of hx
  have hc : c.val = cls ((view s).r i.val).size := by
    rw [vx] at hs ⊢; exact free_list_index_ok hc hs
  have ho := head_view s ho
  rw [hc] at ho
  subst h
  refine st_ext ?_ ?_ rfl (fun d => ?_)
  · simp only [view, set_length]; rfl
  · change viewV _ = _
    rw [viewV_mod h4 (fun x => { x with nextF := o.val }) rfl,
      viewV_mod h3 (fun x => { x with prevF := 0 }) (by simp only [viewR, dummy_val]),
      viewV_mod h2 (fun x => { x with buf := some b }) rfl, viewV_mod h1 (fun x => { x with prevF := i.val }) rfl,
      modF_modF, modF_modF]
    simp only [UzuSpec.Allocator.link, ho]; rfl
  · have := heads_set ha d
    simp only [view] at this ⊢; rw [this, hc]; rfl

theorem remove_view {s s' : State T} {i : Usize} (h : State.remove_empty_backing_buffer s i = ok s') :
    view s' = UzuSpec.Allocator.removeE (view s) i.val := by
  unfold State.remove_empty_backing_buffer at h
  read h x hx
  write h x1 h1; write h x2 h2; write h x3 h3; write h x4 h4
  skip1 h
  simp only [ok.injEq] at h
  have vx : (view s).r i.val = viewR x := viewV_of hx
  subst h
  refine st_ext ?_ ?_ rfl (fun d => rfl)
  · simp only [view, set_length]; rfl
  · change viewV _ = _
    rw [viewV_mod h4 (fun x => { x with nextE := 0 }) (by simp only [viewR, dummy_val]),
      viewV_mod h3 (fun x => { x with prevE := 0 }) (by simp only [viewR, dummy_val]),
      viewV_mod h2 (fun y => { y with prevE := x.previous_empty_backing_buffer.val }) rfl,
      viewV_mod h1 (fun y => { y with nextE := x.next_empty_backing_buffer.val }) rfl, modF_modF]
    simp only [UzuSpec.Allocator.removeE, vx]; rfl

theorem push_view {s s' : State T} {i : Usize} (h : State.push_empty_backing_buffer s i = ok s') :
    view s' = UzuSpec.Allocator.pushE (view s) i.val := by
  unfold State.push_empty_backing_buffer at h
  read h x hx
  write h x1 h1; write h x2 h2; write h x3 h3; write h x4 h4
  iterate 2 skip1 h
  simp only [ok.injEq] at h
  rw [dummy_val] at hx
  have vx : (view s).r 0 = viewR x := viewV_of hx
  subst h
  refine st_ext ?_ ?_ rfl (fun d => rfl)
  · simp only [view, set_length]; rfl
  · change viewV _ = _
    rw [viewV_mod h4 (fun x => { x with prevE := i.val }) rfl,
      viewV_mod h3 (fun x => { x with nextE := i.val }) rfl,
      viewV_mod h2 (fun y => { y with nextE := 0 }) (by simp only [viewR, dummy_val]),
      viewV_mod h1 (fun y => { y with prevE := x.previous_empty_backing_buffer.val }) rfl, modF_modF, dummy_val]
    simp only [UzuSpec.Allocator.pushE, vx]; rfl

theorem merge_view {s s' : State T} {l r : Usize} (h : State.merge_adjacent_regions s l r = ok s') :
    view s' = UzuSpec.Allocator.merge (view s) l.val r.val := by
  unfold State.merge_adjacent_regions at h
  read h x hx
  write h x1 h1
  step1 h z hz
  write h x2 h2; write h x3 h3
  step1 h w hw
  simp only [ok.injEq] at h
  have vx : (view s).r r.val = viewR x := viewV_of hx
  have hz := usize_add hz
  have hw := push_eq_ok hw
  subst h
  refine st_ext ?_ ?_ ?_ (fun d => rfl)
  · simp only [view, set_length]; rfl
  · change viewV _ = _
    rw [viewV_mod h3 (fun x => { x with prevB := l.val }) rfl,
      viewV_mod h2 (fun y => { y with nextB := x.next_in_backing_buffer.val }) rfl,
      viewV_mod h1 (fun y => { y with size := y.size + x.size.val }) (by simp only [viewR, hz]), modF_modF]
    simp only [UzuSpec.Allocator.merge, UzuSpec.Allocator.recycle, vx]; rfl
  · simp only [view, hw, List.map_append, List.reverse_append]; rfl

theorem insert_view {s s' : State T} {off size p n j : Usize}
    (h : State.insert_region s off size p n = ok (j, s')) :
    UzuSpec.Allocator.insert (view s) off.val size.val p.val n.val = (j.val, view s') := by
  unfold State.insert_region at h
  step1 h q hq
  obtain ⟨o, v⟩ := q
  simp only [alloc.vec.Vec.pop, ok.injEq, Prod.mk.injEq] at hq
  obtain ⟨ho, hv⟩ := hq
  simp only [uncurry_apply_pair] at h
  have hv : v.val = s.recycled_region_slots.val.dropLast := by rw [← hv]; simp
  cases o with
  | none =>
    simp only at h
    step1 h w hw
    step1 h k hk
    simp only [ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, h⟩ := h
    have hw := push_eq_ok hw
    have hk := usize_sub hk
    have he : s.recycled_region_slots.val = [] := by simpa using ho
    have hk' : k.val = s.regions.val.length := by simp [hw] at hk; omega
    have es : (view s).slots = [] := by simp only [view, he]; rfl
    have es' : (view s').slots = [] := by rw [← h]; simp only [view, hv, he]; rfl
    unfold UzuSpec.Allocator.insert
    rw [es]
    simp only [Prod.mk.injEq]
    refine ⟨hk'.symm, st_ext ?_ ?_ es'.symm (fun d => ?_)⟩
    · rw [← h]; simp only [view, hw]; simp
    · rw [← h]; funext j
      change (if j = s.regions.val.length then _ else viewV s.regions j) = viewV w j
      simp only [viewV, hw, List.getElem?_append, List.getElem?_singleton]
      by_cases e : j = s.regions.val.length
      · subst e; simp [viewR, UzuSpec.Allocator.fresh, dummy_val]
      · by_cases e' : j < s.regions.val.length
        · simp only [e, e', ite_true, ite_false]
        · simp only [e, e', ite_false, show ¬ j - s.regions.val.length = 0 by omega,
            List.getElem?_eq_none (show s.regions.val.length ≤ j by omega)]
    · rw [← h]; rfl
  | some i =>
    simp only at h
    write h x hx
    simp only [ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, h⟩ := h
    have es : (view s).slots = i.val :: (view s').slots := by
      rw [← h]; simp only [view, hv]
      have hne : s.recycled_region_slots.val ≠ [] := by intro e; simp [e] at ho
      have : s.recycled_region_slots.val = s.recycled_region_slots.val.dropLast ++ [i] := by
        have a := List.dropLast_append_getLast hne
        rw [List.getLast?_eq_some_getLast hne] at ho
        simp only [Option.some.injEq] at ho
        rw [ho] at a; exact a.symm
      conv => lhs; rw [this]
      simp
    unfold UzuSpec.Allocator.insert
    rw [es]
    simp only [Prod.mk.injEq, true_and]
    refine st_ext ?_ ?_ rfl (fun d => ?_)
    · rw [← h]; simp only [view, set_length]
    · rw [← h]; funext j
      change _ = viewV (s.regions.set i _) j
      rw [viewV_set hx]
      simp only [viewR, UzuSpec.Allocator.fresh, dummy_val]; rfl
    · rw [← h]; rfl

/-- `backing_buffer_when_free.take().unwrap()`. -/
theorem take_buf_view {s : State T} {i : Usize} {x : Region T} (hx : s.regions.val[i.val]? = some x) :
    view { s with regions := s.regions.set i { x with backing_buffer_when_free := none } } =
      UzuSpec.Allocator.clearBuf (view s) i.val := by
  refine st_ext ?_ ?_ rfl (fun d => rfl)
  · simp only [view, set_length]; rfl
  · change viewV _ = _; rw [viewV_mod hx (fun x => { x with buf := none }) rfl]; rfl

theorem set_buf_view {s : State T} {i : Usize} {x : Region T} {b : Buffer T} (hx : s.regions.val[i.val]? = some x) :
    view { s with regions := s.regions.set i { x with backing_buffer_when_free := some b } } =
      UzuSpec.Allocator.setBuf (view s) i.val b := by
  refine st_ext ?_ ?_ rfl (fun d => rfl)
  · simp only [view, set_length]; rfl
  · change viewV _ = _; rw [viewV_mod hx (fun x => { x with buf := some b }) rfl]; rfl

theorem recycle_view {s : State T} {i : Usize} {w : alloc.vec.Vec Usize}
    (h : alloc.vec.Vec.push s.recycled_region_slots i = ok w) :
    view { s with recycled_region_slots := w } = UzuSpec.Allocator.recycle (view s) i.val := by
  have h := push_eq_ok h
  refine st_ext rfl rfl ?_ (fun d => rfl)
  simp only [view, h, List.map_append, List.reverse_append]; rfl

theorem whole_view {s : State T} {i : Usize} {b : Bool} (h : State.is_whole_backing_buffer s i = ok b) :
    b = true ↔ ((view s).r i.val).nextB = 0 ∧ ((view s).r i.val).prevB = 0 := by
  unfold State.is_whole_backing_buffer at h
  read h x hx
  have vx : (view s).r i.val = viewR x := viewV_of hx
  rw [vx]
  have e : ∀ a : Usize, a = DUMMY_REGION ↔ a.val = 0 := by
    intro a; rw [← dummy_val]; exact UScalar.eq_equiv _ _
  split at h
  · rename_i e1; simp only [ok.injEq] at h; subst h
    simp only [decide_eq_true_eq, e, viewR] at e1 ⊢; simp [e1]
  · rename_i e1; simp only [ok.injEq] at h; subst h
    simp only [e, viewR] at e1 ⊢; simp [e1]
theorem unlink_view {s s' : State T} {i : Usize} {b : Buffer T} (h : State.unlink_from_free_list s i = ok (b, s'))
    (hs : 8 ≤ ((view s).r i.val).size) :
    view s' = UzuSpec.Allocator.unlink (view s) i.val ∧ ((view s).r i.val).buf = some b := by
  unfold State.unlink_from_free_list at h
  read h x hx
  step1 h c hc
  iterate 4 skip1 h
  write h x1 h1; write h x2 h2
  step1 h o ho
  have vx : (view s).r i.val = viewR x := viewV_of hx
  have hc : c.val = cls ((view s).r i.val).size := by
    rw [vx] at hs ⊢; exact free_list_index_ok hc hs
  have ho := head_view s ho
  rw [hc] at ho
  have m1 := viewV_mod h1 (y := { x1 with next_in_free_list := x.next_in_free_list })
    (fun y => { y with nextF := x.next_in_free_list.val }) rfl
  have m2 := viewV_mod h2 (y := { x2 with previous_in_free_list := x.previous_in_free_list })
    (fun y => { y with prevF := x.previous_in_free_list.val }) rfl
  rw [m1] at m2
  generalize hv : (s.regions.set x.previous_in_free_list
    { x1 with next_in_free_list := x.next_in_free_list }).set x.next_in_free_list
    { x2 with previous_in_free_list := x.previous_in_free_list } = v at m2 h
  have hlen : v.val.length = s.regions.val.length := by rw [← hv]; simp only [set_length]
  have buf3 : ∀ {x3 : Region T}, v.val[i.val]? = some x3 → x3.backing_buffer_when_free = x.backing_buffer_when_free := by
    intro x3 h3
    have a := congrArg (·.buf) (viewV_of h3)
    have b := congrArg (·.buf) (viewV_of hx)
    rw [m2] at a
    simp only [viewR] at a b
    rw [← a, ← b]; simp only [modF]; grind
  have fin : ∀ {x3 : Region T} (_ : v.val[i.val]? = some x3) (t : State T)
      (_ : t.regions = v.set i { x3 with backing_buffer_when_free := none })
      (_ : t.recycled_region_slots = s.recycled_region_slots)
      (_ : ∀ d, (view t).heads d = if d = c.val ∧ o = i then x.next_in_free_list.val else (view s).heads d),
      view t = UzuSpec.Allocator.unlink (view s) i.val := by
    intro x3 h3 t hr hs' ha
    refine st_ext ?_ ?_ (by simp only [view, hs']; rfl) (fun d => ?_)
    · simp only [view, hr, set_length, hlen]; rfl
    · change viewV _ = _
      rw [hr, viewV_mod h3 (fun x => { x with buf := none }) rfl, m2]
      simp only [UzuSpec.Allocator.unlink, vx]; rfl
    · have : (o = i) ↔ o.val = i.val := UScalar.eq_equiv _ _
      rw [ha d, UzuSpec.Allocator.unlink_heads, ho, hc]; simp only [vx, this]; rfl
  split at h
  · rename_i e
    step1 h a ha
    skip1 h
    step1 h q hq
    have hq1 : q.1 = v := by
      split at hq
      · iterate 5 skip1 hq
        skip1 hq
        step1 hq p hp
        obtain ⟨p1, p2⟩ := p
        simp only [uncurry_apply_pair, ok.injEq] at hq
        rw [← hq]
        split at hp
        · iterate 3 skip1 hp
          simp only [ok.injEq, Prod.mk.injEq] at hp; exact hp.1.symm
        · simp only [ok.injEq, Prod.mk.injEq] at hp; exact hp.1.symm
      · simp only [ok.injEq] at hq; rw [← hq]
    obtain ⟨q1, q2, q3⟩ := q
    simp only at hq1; subst hq1
    simp only [uncurry_apply_pair] at h
    write h x3 h3
    simp only [core.option.Option.take, uncurry_apply_pair] at h
    step1 h b' hb
    simp only [ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, h⟩ := h
    subst h
    refine ⟨fin h3 _ rfl rfl (fun d => ?_), ?_⟩
    · have := heads_set ha d; simp only [view] at this ⊢; rw [this]; simp [e]
    · rw [vx]; rw [unwrap_eq_ok, buf3 h3] at hb; exact hb
  · rename_i e
    step1 h q hq
    have hq1 : q.1 = v := by
      split at hq
      · iterate 5 skip1 hq
        skip1 hq
        step1 hq p hp
        obtain ⟨p1, p2⟩ := p
        simp only [uncurry_apply_pair, ok.injEq] at hq
        rw [← hq]
        split at hp
        · iterate 3 skip1 hp
          simp only [ok.injEq, Prod.mk.injEq] at hp; exact hp.1.symm
        · simp only [ok.injEq, Prod.mk.injEq] at hp; exact hp.1.symm
      · simp only [ok.injEq] at hq; rw [← hq]
    obtain ⟨q1, q2, q3⟩ := q
    simp only at hq1; subst hq1
    simp only [uncurry_apply_pair] at h
    write h x3 h3
    simp only [core.option.Option.take, uncurry_apply_pair] at h
    step1 h b' hb
    simp only [ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, h⟩ := h
    subst h
    refine ⟨fin h3 _ rfl rfl (fun d => ?_), ?_⟩
    · simp [e, view]
    · rw [vx]; rw [unwrap_eq_ok, buf3 h3] at hb; exact hb

theorem split_view {s s' : State T} {i need : Usize} {b : Buffer T}
    (h : State.split_trailing_free_space s i need b = ok s')
    (hs : ∀ j s1, need.val < ((view s).r i.val).size → UzuSpec.Allocator.cut (view s) i.val need.val = (j, s1) →
      8 ≤ (s1.r j).size) :
    view s' = UzuSpec.Allocator.split (view s) i.val need.val b := by
  unfold State.split_trailing_free_space at h
  read h x hx
  have vx : (view s).r i.val = viewR x := viewV_of hx
  have sz : ((view s).r i.val).size = x.size.val := by rw [vx]; rfl
  unfold UzuSpec.Allocator.split
  split at h
  · rename_i e
    simp only [ok.injEq] at h; subst h
    rw [ite_eq_left (by rw [sz]; exact e)]
  · rename_i e
    have e : need.val < x.size.val := by scalar_tac
    rw [ite_eq_right (by rw [sz]; omega)]
    step1 h o ho
    step1 h z hz
    step1 h q hq
    obtain ⟨j, s1⟩ := q
    simp only [uncurry_apply_pair] at h
    write h x1 h1; write h x2 h2; write h x3 h3
    step1 h b' hb
    have ho := usize_add ho
    have hz := usize_sub hz
    have hq := insert_view hq
    have hc : UzuSpec.Allocator.cut (view s) i.val need.val = (j.val, view { s1 with
        regions := ((s1.regions.set x.next_in_backing_buffer { x1 with previous_in_backing_buffer := j }).set i
          { x2 with size := need }).set i { x3 with next_in_backing_buffer := j } }) := by
      unfold UzuSpec.Allocator.cut
      have a1 : ((view s).r i.val).off + need.val = o.val := by rw [vx, ho]; rfl
      have a2 : ((view s).r i.val).size - need.val = z.val := by rw [sz]; omega
      have a3 : ((view s).r i.val).nextB = x.next_in_backing_buffer.val := by rw [vx]; rfl
      simp only [a1, a2, a3, hq]
      refine Prod.ext rfl (st_ext ?_ ?_ rfl (fun d => rfl))
      · simp only [view, set_length]; rfl
      · change _ = viewV _
        rw [viewV_mod h3 (fun y => { y with nextB := j.val }) rfl, viewV_mod h2 (fun y => { y with size := need.val }) rfl,
          viewV_mod h1 (fun y => { y with prevB := j.val }) rfl, modF_modF]
        rfl
    have := hs _ _ (by rw [sz]; exact e) hc
    rw [hc]
    obtain rfl : b = b' := by
      simpa [alloc.rcs.arc.Arc.Insts.CoreCloneClone.clone] using hb
    exact link_view h this

end UzuEngine.Allocator

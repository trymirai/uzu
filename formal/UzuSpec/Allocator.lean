import UzuSpec.Tlsf
/-!
# Block allocator: live blocks never overlap

Model of `backends/common/allocator/block/state.rs`. Backing buffers are cut into regions. Each region knows its
neighbours in the buffer, and free ones are also in a list per size class; empty buffers are in one more list. All
three are doubly linked through indices, and index 0 is a dummy.

The invariant `Inv` is local: it speaks about a region and its direct neighbours only. Nothing here says that the
allocator cannot panic; the theorems are about what is true when it returns.
-/
namespace UzuSpec.Allocator

variable {β : Type _}

@[ext] structure Region (β : Type _) where
  buf : Option β
  off : Nat
  size : Nat
  prevB : Nat
  nextB : Nat
  prevF : Nat
  nextF : Nat
  prevE : Nat
  nextE : Nat

/-- `slots` holds the unused slots, the next one to reuse first. -/
@[ext] structure St (β : Type _) where
  n : Nat
  r : Nat → Region β
  slots : List Nat
  heads : Nat → Nat

def St.mod (s : St β) (i : Nat) (f : Region β → Region β) : St β :=
  { s with r := fun j => if j = i then f (s.r i) else s.r j }

def used (s : St β) (i : Nat) : Prop := i ≠ 0 ∧ i < s.n ∧ i ∉ s.slots

abbrev cls := Tlsf.index

/-! ## Operations -/

def fresh (off size prevB nextB : Nat) : Region β := ⟨none, off, size, prevB, nextB, 0, 0, 0, 0⟩

def insert (s : St β) (off size prevB nextB : Nat) : Nat × St β :=
  match s.slots with
  | [] => (s.n, { s with n := s.n + 1, r := fun j => if j = s.n then fresh off size prevB nextB else s.r j })
  | i :: t => (i, { s with slots := t, r := fun j => if j = i then fresh off size prevB nextB else s.r j })

def link (s : St β) (i : Nat) (b : β) : St β :=
  let c := cls (s.r i).size
  let h := s.heads c
  (({ s with heads := fun d => if d = c then i else s.heads d }).mod h
    (fun x => { x with prevF := i })).mod i (fun x => { x with buf := some b, prevF := 0, nextF := h })

def unlink (s : St β) (i : Nat) : St β :=
  let x := s.r i
  let c := cls x.size
  ((({ s with heads := fun d => if d = c ∧ s.heads c = i then x.nextF else s.heads d }).mod x.prevF
    (fun y => { y with nextF := x.nextF })).mod x.nextF (fun y => { y with prevF := x.prevF })).mod i
      (fun y => { y with buf := none })

def clearBuf (s : St β) (i : Nat) : St β := s.mod i (fun y => { y with buf := none })

def setBuf (s : St β) (i : Nat) (b : β) : St β := s.mod i (fun y => { y with buf := some b })

def pushE (s : St β) (i : Nat) : St β :=
  let p := (s.r 0).prevE
  ((s.mod i (fun y => { y with prevE := p, nextE := 0 })).mod p (fun y => { y with nextE := i })).mod 0
    (fun y => { y with prevE := i })

def removeE (s : St β) (i : Nat) : St β :=
  let x := s.r i
  ((s.mod x.prevE (fun y => { y with nextE := x.nextE })).mod x.nextE (fun y => { y with prevE := x.prevE })).mod i
    (fun y => { y with prevE := 0, nextE := 0 })

def recycle (s : St β) (i : Nat) : St β := { s with slots := i :: s.slots }

def merge (s : St β) (l r : Nat) : St β :=
  let y := s.r r
  recycle ((s.mod l (fun x => { x with size := x.size + y.size, nextB := y.nextB })).mod y.nextB
    (fun x => { x with prevB := l })) r

/-- `split_trailing_free_space` before the remainder goes into its free list. -/
def cut (s : St β) (i need : Nat) : Nat × St β :=
  let x := s.r i
  let (j, s1) := insert s (x.off + need) (x.size - need) i x.nextB
  (j, (s1.mod x.nextB (fun y => { y with prevB := j })).mod i (fun y => { y with size := need, nextB := j }))

def split (s : St β) (i need : Nat) (b : β) : St β :=
  if (s.r i).size ≤ need then s else
    let (j, s1) := cut s i need
    link s1 j b

/-! ## Invariant -/

/-- `own i` is the buffer region `i` lies in, `cap b` the size of buffer `b`, and `B` the buffers
ever used. -/
structure Core (cap : β → Nat) (min : Nat) (B : β → Prop) (own : Nat → β) (s : St β) : Prop where
  pos : 0 < s.n
  dbuf : (s.r 0).buf = none
  dsize : (s.r 0).size = 0
  nodup : s.slots.Nodup
  slot : ∀ i, i ∈ s.slots → i ≠ 0 ∧ i < s.n
  buf : ∀ i b, used s i → (s.r i).buf = some b → own i = b
  size : ∀ i, used s i → 0 < (s.r i).size ∧ (s.r i).size % 64 = 0
  fits : ∀ i, used s i → (s.r i).off + (s.r i).size ≤ cap (own i)
  next : ∀ i, used s i → (s.r i).nextB = 0 ∨ (used s (s.r i).nextB ∧ own (s.r i).nextB = own i ∧
    (s.r (s.r i).nextB).off = (s.r i).off + (s.r i).size ∧ (s.r (s.r i).nextB).prevB = i)
  prev : ∀ i, used s i → (s.r i).prevB = 0 ∨ (used s (s.r i).prevB ∧ (s.r (s.r i).prevB).nextB = i)
  small : ∀ i, used s i → ((s.r i).size ≤ min ∨ (s.r i).nextB ≠ 0 ∨ (s.r i).prevB ≠ 0) → cap (own i) ≤ min
  disj : ∀ i j, used s i → used s j → i ≠ j → own i = own j →
    (s.r i).off + (s.r i).size ≤ (s.r j).off ∨ (s.r j).off + (s.r j).size ≤ (s.r i).off
  first : ∀ i, used s i → (s.r i).prevB = 0 → (s.r i).off = 0
  known : ∀ i, used s i → B (own i)

/-- The free lists hold exactly the regions in `L`. -/
structure Lists (L : Nat → Prop) (s : St β) : Prop where
  ne : ∀ i, L i → i ≠ 0
  next : ∀ i, L i → (s.r i).nextF = 0 ∨ (L (s.r i).nextF ∧
    cls (s.r (s.r i).nextF).size = cls (s.r i).size ∧ (s.r (s.r i).nextF).prevF = i)
  prev : ∀ i, L i → ((s.r i).prevF = 0 ∧ s.heads (cls (s.r i).size) = i) ∨
    (L (s.r i).prevF ∧ cls (s.r (s.r i).prevF).size = cls (s.r i).size ∧ (s.r (s.r i).prevF).nextF = i)
  head : ∀ c, s.heads c ≠ 0 → L (s.heads c) ∧ cls (s.r (s.heads c)).size = c ∧ (s.r (s.heads c)).prevF = 0

/-- The list of empty buffers is a circle through the dummy and exactly the regions in `E`. -/
structure Empties (E : Nat → Prop) (s : St β) : Prop where
  ne : ∀ i, E i → i ≠ 0
  next : ∀ i, i = 0 ∨ E i → ((s.r i).nextE = 0 ∨ E (s.r i).nextE) ∧ (s.r (s.r i).nextE).prevE = i
  prev : ∀ i, i = 0 ∨ E i → ((s.r i).prevE = 0 ∨ E (s.r i).prevE) ∧ (s.r (s.r i).prevE).nextE = i

def listed (min : Nat) (s : St β) (i : Nat) : Prop := used s i ∧ (s.r i).buf ≠ none ∧ (s.r i).size ≤ min
def empty (s : St β) (i : Nat) : Prop := used s i ∧ (s.r i).buf ≠ none ∧ (s.r i).nextB = 0 ∧ (s.r i).prevB = 0

structure Inv (cap : β → Nat) (min : Nat) (B : β → Prop) (own : Nat → β) (s : St β) : Prop where
  core : Core cap min B own s
  lists : Lists (listed min s) s
  empties : Empties (empty s) s

/-! ## Each operation keeps its part -/

variable {cap : β → Nat} {min : Nat} {B : β → Prop} {own : Nat → β} {s : St β} {L E : Nat → Prop}

theorem Lists.congr {L' : Nat → Prop} (h : Lists L s) (e : ∀ i, L' i ↔ L i) : Lists L' s := by
  have : L' = L := funext fun i => propext (e i)
  subst this; exact h

theorem Empties.congr {E' : Nat → Prop} (h : Empties E s) (e : ∀ i, E' i ↔ E i) : Empties E' s := by
  have : E' = E := funext fun i => propext (e i)
  subst this; exact h

section fields
variable (s : St β) (i j : Nat) (b : β)

@[simp] theorem link_n : (link s i b).n = s.n := rfl
@[simp] theorem link_slots : (link s i b).slots = s.slots := rfl
theorem link_heads : (link s i b).heads j = if j = cls (s.r i).size then i else s.heads j := rfl
theorem link_prevF : ((link s i b).r j).prevF =
    if j = i then 0 else if j = s.heads (cls (s.r i).size) then i else (s.r j).prevF := by
  simp only [link, St.mod]; grind
theorem link_nextF : ((link s i b).r j).nextF = if j = i then s.heads (cls (s.r i).size) else (s.r j).nextF := by
  simp only [link, St.mod]; grind
theorem link_buf : ((link s i b).r j).buf = if j = i then some b else (s.r j).buf := by
  simp only [link, St.mod]; grind
@[simp] theorem link_same : ((link s i b).r j).off = (s.r j).off ∧ ((link s i b).r j).size = (s.r j).size ∧
    ((link s i b).r j).prevB = (s.r j).prevB ∧ ((link s i b).r j).nextB = (s.r j).nextB ∧
    ((link s i b).r j).prevE = (s.r j).prevE ∧ ((link s i b).r j).nextE = (s.r j).nextE := by
  simp only [link, St.mod]; grind

@[simp] theorem unlink_n : (unlink s i).n = s.n := rfl
@[simp] theorem unlink_slots : (unlink s i).slots = s.slots := rfl
theorem unlink_heads : (unlink s i).heads j =
    if j = cls (s.r i).size ∧ s.heads (cls (s.r i).size) = i then (s.r i).nextF else s.heads j := rfl
theorem unlink_prevF : ((unlink s i).r j).prevF = if j = (s.r i).nextF then (s.r i).prevF else (s.r j).prevF := by
  simp only [unlink, St.mod]; grind
theorem unlink_nextF : ((unlink s i).r j).nextF = if j = (s.r i).prevF then (s.r i).nextF else (s.r j).nextF := by
  simp only [unlink, St.mod]; grind
theorem unlink_buf : ((unlink s i).r j).buf = if j = i then none else (s.r j).buf := by
  simp only [unlink, St.mod]; grind
@[simp] theorem unlink_same : ((unlink s i).r j).off = (s.r j).off ∧ ((unlink s i).r j).size = (s.r j).size ∧
    ((unlink s i).r j).prevB = (s.r j).prevB ∧ ((unlink s i).r j).nextB = (s.r j).nextB ∧
    ((unlink s i).r j).prevE = (s.r j).prevE ∧ ((unlink s i).r j).nextE = (s.r j).nextE := by
  simp only [unlink, St.mod]; grind

@[simp] theorem pushE_n : (pushE s i).n = s.n := rfl
@[simp] theorem pushE_slots : (pushE s i).slots = s.slots := rfl
@[simp] theorem pushE_heads : (pushE s i).heads = s.heads := rfl
@[simp] theorem pushE_same : ((pushE s i).r j).buf = (s.r j).buf ∧
    ((pushE s i).r j).off = (s.r j).off ∧ ((pushE s i).r j).size = (s.r j).size ∧
    ((pushE s i).r j).prevB = (s.r j).prevB ∧ ((pushE s i).r j).nextB = (s.r j).nextB ∧
    ((pushE s i).r j).prevF = (s.r j).prevF ∧ ((pushE s i).r j).nextF = (s.r j).nextF := by
  simp only [pushE, St.mod]; grind

@[simp] theorem removeE_n : (removeE s i).n = s.n := rfl
@[simp] theorem removeE_slots : (removeE s i).slots = s.slots := rfl
@[simp] theorem removeE_heads : (removeE s i).heads = s.heads := rfl
@[simp] theorem removeE_same : ((removeE s i).r j).buf = (s.r j).buf ∧
    ((removeE s i).r j).off = (s.r j).off ∧ ((removeE s i).r j).size = (s.r j).size ∧
    ((removeE s i).r j).prevB = (s.r j).prevB ∧ ((removeE s i).r j).nextB = (s.r j).nextB ∧
    ((removeE s i).r j).prevF = (s.r j).prevF ∧ ((removeE s i).r j).nextF = (s.r j).nextF := by
  simp only [removeE, St.mod]; grind
end fields

theorem link_lists (h : Lists L s) {i : Nat} (b : β) (hi : i ≠ 0) (hn : ¬ L i) :
    Lists (fun j => j = i ∨ L j) (link s i b) := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  have hh := h4 (cls (s.r i).size)
  generalize hc : cls (s.r i).size = c at hh
  generalize hd : s.heads c = h at hh
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro j (rfl | hj); exact hi; exact h1 j hj
  · intro j hj
    simp only [link_same, link_prevF, link_nextF, hc, hd]
    rcases hj with rfl | hj
    · clear h2 h3 h4; grind
    · have hj0 := h1 j hj
      have a := h2 j hj
      have hji : j ≠ i := fun e => hn (e ▸ hj)
      rw [ite_eq_right hji]
      rcases a with a | ⟨a1, a2, a3⟩
      · exact .inl a
      · refine .inr ⟨.inr a1, a2, ?_⟩
        have : (s.r j).nextF ≠ i := fun e => hn (e ▸ a1)
        have : (s.r j).nextF ≠ h := by
          intro e; have := (hh (by rw [← e]; exact h1 _ a1)).2.2; rw [← e, a3] at this; exact hj0 this
        simp [*]
  · intro j hj
    simp only [link_same, link_prevF, link_nextF, link_heads, hc, hd]
    rcases hj with rfl | hj
    · left; simp [hc]
    · have hj0 := h1 j hj
      have hji : j ≠ i := fun e => hn (e ▸ hj)
      have a := h3 j hj
      clear h2 h3 h4
      rcases a with ⟨a1, a2⟩ | ⟨a1, a2, a3⟩
      · by_cases e : j = h
        · have := (hh (by omega)).2.1
          right; subst e; simp [hji, hc, this]
        · have : cls (s.r j).size ≠ c := by intro e'; rw [e', hd] at a2; exact e a2.symm
          left; simp [hji, e, a1, this, a2]
      · have hp := h1 _ a1
        have : j ≠ h := by intro e; have := (hh (by omega)).2.2; rw [← e] at this; exact hp this
        have : (s.r j).prevF ≠ i := fun e => hn (e ▸ a1)
        right; simp [*]
  · intro d hd'
    simp only [link_same, link_prevF, link_heads, hc, hd] at hd' ⊢
    have a := h4 d
    by_cases e : d = c
    · subst e; simp [hc]
    · rw [ite_eq_right e] at hd' ⊢
      obtain ⟨a1, a2, a3⟩ := a hd'
      have : s.heads d ≠ i := fun e => hn (e ▸ a1)
      have : s.heads d ≠ h := by intro e'; have := (hh (by rw [← e']; exact hd')).2.1; rw [← e', a2] at this; exact e this
      simp [*]

theorem unlink_lists (h : Lists L s) {i : Nat} (hi : L i) :
    Lists (fun j => j ≠ i ∧ L j) (unlink s i) := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  have hi0 := h1 i hi
  have hn := h2 i hi
  have hp := h3 i hi
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact fun j hj => h1 j hj.2
  · intro j ⟨hji, hj⟩
    simp only [unlink_same, unlink_prevF, unlink_nextF]
    have hj0 := h1 j hj
    have a := h2 j hj
    have a' := h2 (s.r i).prevF
    have b := h3 (s.r j).nextF
    clear h2 h3 h4
    grind
  · intro j ⟨hji, hj⟩
    simp only [unlink_same, unlink_prevF, unlink_nextF, unlink_heads]
    have hj0 := h1 j hj
    have a := h3 j hj
    have b := h2 (s.r j).prevF
    have c := h4 (cls (s.r j).size)
    clear h2 h3 h4
    grind
  · intro d hd
    simp only [unlink_same, unlink_prevF, unlink_heads] at hd ⊢
    have a := h4 d
    have b := h4 (cls (s.r i).size)
    clear h2 h3 h4
    grind

theorem push_empties (h : Empties E s) {i : Nat} (hi : i ≠ 0) (hn : ¬ E i) :
    Empties (fun j => j = i ∨ E j) (pushE s i) := by
  obtain ⟨h1, h2, h3⟩ := h
  constructor <;> (try simp only [pushE, St.mod]) <;> grind

theorem remove_empties (h : Empties E s) {i : Nat} (hi : E i) :
    Empties (fun j => j ≠ i ∧ E j) (removeE s i) := by
  obtain ⟨h1, h2, h3⟩ := h
  constructor <;> (try simp only [removeE, St.mod]) <;> grind

/-- `Core` does not see the links of the free and empty lists. -/
theorem Core.frame (h : Core cap min B own s) {s' : St β} (hn : s'.n = s.n) (hr : s'.slots = s.slots)
    (hf : ∀ j, (s'.r j).off = (s.r j).off ∧ (s'.r j).size = (s.r j).size ∧ (s'.r j).prevB = (s.r j).prevB ∧
      (s'.r j).nextB = (s.r j).nextB)
    (h0 : (s'.r 0).buf = none) (hb : ∀ i b, used s i → (s'.r i).buf = some b → own i = b) :
    Core cap min B own s' := by
  have hu : ∀ i, used s' i ↔ used s i := by intro i; simp only [used, hn, hr]
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩ := h
  constructor <;> (try simp only [hn, hr, hu, hf]) <;> assumption

section merge
variable (s : St β) (l r j : Nat)
theorem merge_fields : ((merge s l r).r j).buf = (s.r j).buf ∧ ((merge s l r).r j).off = (s.r j).off ∧
    ((merge s l r).r j).prevF = (s.r j).prevF ∧ ((merge s l r).r j).nextF = (s.r j).nextF ∧
    ((merge s l r).r j).prevE = (s.r j).prevE ∧ ((merge s l r).r j).nextE = (s.r j).nextE ∧
    ((merge s l r).r j).size = (if j = l then (s.r l).size + (s.r r).size else (s.r j).size) ∧
    ((merge s l r).r j).nextB = (if j = l then (s.r r).nextB else (s.r j).nextB) ∧
    ((merge s l r).r j).prevB = (if j = (s.r r).nextB then l else (s.r j).prevB) := by
  simp only [merge, recycle, St.mod]; grind
end merge

theorem used_recycle {i k : Nat} : used (recycle s i) k ↔ used s k ∧ k ≠ i := by
  simp only [used, recycle, List.mem_cons]; grind

theorem used_merge {l r k : Nat} : used (merge s l r) k ↔ used s k ∧ k ≠ r := by
  show used (recycle _ r) k ↔ _
  rw [used_recycle]; rfl

theorem merge_core (h : Core cap min B own s) {l r : Nat} (hl : used s l) (hr : used s r) (hn : (s.r l).nextB = r) :
    Core cap min B own (merge s l r) := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩ := h
  have hl0 := hl.1
  have hr0 := hr.1
  have A := (h9 l hl).resolve_left (by omega)
  rw [hn] at A
  obtain ⟨-, A2, A3, A4⟩ := A
  have hlr : l ≠ r := by
    intro e; have := (h7 l hl).1; rw [← e] at A3; omega
  have F := fun j => merge_fields s l r j
  refine ⟨h1, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, fun i hi => h14 i (used_merge.mp hi).1⟩
  · rw [(F 0).1]; exact h2
  · rw [(F 0).2.2.2.2.2.2.1, ite_eq_right (by omega)]; exact h3
  · show (r :: s.slots).Nodup
    exact List.nodup_cons.mpr ⟨hr.2.2, h4⟩
  · intro i hi
    rcases List.mem_cons.mp hi with rfl | hi
    · exact ⟨hr0, hr.2.1⟩
    · exact h5 i hi
  · intro i b hi hb
    rw [(F i).1] at hb; exact h6 i b (used_merge.mp hi).1 hb
  · intro i hi
    have hi := (used_merge.mp hi).1
    rw [(F i).2.2.2.2.2.2.1]
    have a := h7 i hi; have b := h7 r hr; have c := h7 l hl
    split <;> omega
  · intro i hi
    have hi := (used_merge.mp hi).1
    rw [(F i).2.2.2.2.2.2.1, (F i).2.1]
    have a := h8 i hi; have b := h8 r hr
    split
    · rename_i e; subst e; rw [← A2]; omega
    · exact a
  · intro i hi
    obtain ⟨hi, hir⟩ := used_merge.mp hi
    have a := h9 i hi
    have b := h9 r hr
    simp only [F, used_merge]
    have c := h10 i hi
    have d := h7 r hr
    have d' := h10 (s.r r).nextB
    clear h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
    grind
  · intro i hi
    obtain ⟨hi, hir⟩ := used_merge.mp hi
    have a := h10 i hi
    have b := h10 r hr
    have b' := h9 r hr
    have c := h9 (s.r i).prevB
    simp only [F, used_merge]
    clear h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
    grind
  · intro i hi
    obtain ⟨hi, hir⟩ := used_merge.mp hi
    have a := h11 i hi
    simp only [F]
    intro c
    by_cases e : i = l
    · subst e; exact a (.inr (.inl (by omega)))
    · apply a
      rw [ite_eq_right e, ite_eq_right e] at c
      by_cases e' : i = (s.r r).nextB
      · right; right
        rcases h9 r hr with b | b
        · exact absurd (e'.trans b) hi.1
        · rw [e', b.2.2.2]; exact hr0
      · rwa [ite_eq_right e'] at c
  · intro i j hi hj hij ho
    obtain ⟨hi, hir⟩ := used_merge.mp hi
    obtain ⟨hj, hjr⟩ := used_merge.mp hj
    have a := h12 i j hi hj hij ho
    have b := h12 i r hi hr hir
    have c := h12 j r hj hr hjr
    have d := h7 i hi; have e := h7 j hj
    simp only [F]
    by_cases hi' : i = l
    · subst hi'
      have hj' : j ≠ i := fun e => hij e.symm
      have c := c (by rw [A2, ho])
      rw [ite_eq_left rfl, ite_eq_right hj']; omega
    · rw [ite_eq_right hi']
      by_cases hj' : j = l
      · subst hj'
        have b := b (by rw [A2, ho])
        rw [ite_eq_left rfl]; omega
      · rw [ite_eq_right hj']; exact a
  · intro i hi
    have hi := (used_merge.mp hi).1
    rw [(F i).2.2.2.2.2.2.2.2, (F i).2.1]
    split
    · intro e; exact absurd e hl0
    · exact h13 i hi

/-! ### New regions -/

def upd (own : Nat → β) (j : Nat) (b : β) : Nat → β := fun i => if i = j then b else own i

/-- What `insert` gives: a slot that was not in use, filled, and nothing else changed. -/
structure Inserted (s : St β) (x : Region β) (j : Nat) (s' : St β) : Prop where
  ne : j ≠ 0
  was : ¬ used s j
  mem : ∀ k, used s' k ↔ used s k ∨ k = j
  r : ∀ k, s'.r k = if k = j then x else s.r k
  heads : s'.heads = s.heads
  pos : 0 < s'.n
  nodup : s'.slots.Nodup
  slot : ∀ i, i ∈ s'.slots → i ≠ 0 ∧ i < s'.n

theorem insert_spec (hp : 0 < s.n) (hd : s.slots.Nodup) (hs : ∀ i, i ∈ s.slots → i ≠ 0 ∧ i < s.n)
    (off size p n : Nat) :
    Inserted s (fresh off size p n) (insert s off size p n).1 (insert s off size p n).2 := by
  unfold insert
  split
  · rename_i e
    constructor <;> simp only [used, e] <;> grind
  · rename_i i t e
    rw [e] at hd hs
    have := hs i (by simp)
    constructor <;> simp only [used, e] <;> grind

/-- A new backing buffer starts as one region. -/
theorem insert_core (h : Core cap min B own s) {b : β} {size : Nat} (hs : 0 < size ∧ size % 64 = 0)
    (hc : cap b = size) (hf : ¬ B b) :
    let j := (insert s 0 size 0 0).1
    Core cap min (fun x => x = b ∨ B x) (upd own j b) (insert s 0 size 0 0).2 := by
  intro j
  have I := insert_spec h.pos h.nodup h.slot 0 size 0 0
  generalize hs' : (insert s 0 size 0 0).2 = s' at I
  change Inserted s _ j s' at I
  obtain ⟨i1, i2, i3, i4, i5, i6, i7, i8⟩ := I
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩ := h
  have ne : ∀ k, used s k → k ≠ j := fun k hk e => i2 (e ▸ hk)
  have hf : ∀ i, used s i → own i ≠ b := fun i hi e => hf (e ▸ h14 i hi)
  refine ⟨i6, ?_, ?_, i7, i8, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [i4, ite_eq_right (Ne.symm i1)]; exact h2
  · rw [i4, ite_eq_right (Ne.symm i1)]; exact h3
  · intro i b' hi; simp only [i4, upd]
    rcases (i3 i).mp hi with hi | rfl
    · rw [ite_eq_right (ne i hi), ite_eq_right (ne i hi)]; exact h6 i b' hi
    · simp [fresh]
  · intro i hi; simp only [i4]
    rcases (i3 i).mp hi with hi | rfl
    · rw [ite_eq_right (ne i hi)]; exact h7 i hi
    · simpa [fresh] using hs
  · intro i hi; simp only [i4, upd]
    rcases (i3 i).mp hi with hi | rfl
    · rw [ite_eq_right (ne i hi), ite_eq_right (ne i hi)]; exact h8 i hi
    · simp [fresh, hc]
  · intro i hi; simp only [i4, upd, i3]
    rcases (i3 i).mp hi with hi | rfl
    · have a := h9 i hi
      have n1 := ne i hi
      have n2 := ne (s.r i).nextB
      clear h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
      grind
    · simp [fresh]
  · intro i hi; simp only [i4, i3]
    rcases (i3 i).mp hi with hi | rfl
    · have a := h10 i hi
      have n1 := ne i hi
      have n2 := ne (s.r i).prevB
      clear h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
      grind
    · simp [fresh]
  · intro i hi; simp only [i4, upd]
    rcases (i3 i).mp hi with hi | rfl
    · rw [ite_eq_right (ne i hi), ite_eq_right (ne i hi)]; exact h11 i hi
    · simp [fresh, hc]
  · intro i k hi hk hik; simp only [i4, upd]
    rcases (i3 i).mp hi with hi | rfl <;> rcases (i3 k).mp hk with hk | rfl
    · rw [ite_eq_right (ne i hi), ite_eq_right (ne i hi), ite_eq_right (ne k hk), ite_eq_right (ne k hk)]
      exact h12 i k hi hk hik
    · rw [ite_eq_right (ne i hi), ite_eq_left rfl]; intro e; exact absurd e (hf i hi)
    · rw [ite_eq_right (ne k hk), ite_eq_left rfl]; intro e; exact absurd e.symm (hf k hk)
    · exact absurd rfl hik
  · intro i hi; simp only [i4]
    rcases (i3 i).mp hi with hi | rfl
    · rw [ite_eq_right (ne i hi)]; exact h13 i hi
    · simp [fresh]
  · intro i hi; simp only [upd]
    rcases (i3 i).mp hi with hi | rfl
    · rw [ite_eq_right (ne i hi)]; exact .inr (h14 i hi)
    · simp

/-- What `cut` gives: region `i` keeps its first `need` bytes, the new region `j` gets the rest. -/
structure Cut (s : St β) (i need j : Nat) (s' : St β) : Prop where
  ne : j ≠ 0
  was : ¬ used s j
  mem : ∀ k, used s' k ↔ used s k ∨ k = j
  heads : s'.heads = s.heads
  new : s'.r j = fresh ((s.r i).off + need) ((s.r i).size - need) i (s.r i).nextB
  size : (s'.r i).size = need
  same : ∀ k, used s k ∨ k = 0 → (s'.r k).buf = (s.r k).buf ∧ (s'.r k).off = (s.r k).off ∧
    (k ≠ i → (s'.r k).size = (s.r k).size) ∧ (s'.r k).prevF = (s.r k).prevF ∧ (s'.r k).nextF = (s.r k).nextF ∧
    (s'.r k).prevE = (s.r k).prevE ∧ (s'.r k).nextE = (s.r k).nextE ∧
    (s'.r k).nextB = (if k = i then j else (s.r k).nextB) ∧
    (s'.r k).prevB = (if k = (s.r i).nextB then j else (s.r k).prevB)

theorem cut_core (h : Core cap min B own s) {i need : Nat} (hi : used s i) (hn : 0 < need ∧ need % 64 = 0)
    (hlt : need < (s.r i).size) (hm : cap (own i) ≤ min) {j₂ : Nat} {s2 : St β} (hc : cut s i need = (j₂, s2)) :
    Cut s i need j₂ s2 ∧ Core cap min B (upd own j₂ (own i)) s2 := by
  have I := insert_spec h.pos h.nodup h.slot ((s.r i).off + need) ((s.r i).size - need) i (s.r i).nextB
  simp only [cut] at hc
  generalize hs' : insert s ((s.r i).off + need) ((s.r i).size - need) i (s.r i).nextB = p at I hc
  obtain ⟨j, s1⟩ := p
  simp only [Prod.mk.injEq] at hc
  obtain ⟨rfl, hs2⟩ := hc
  obtain ⟨i1, i2, i3, i4, i5, i6, i7, i8⟩ := I
  simp only at i1 i2 i3 i4 i5 i6 i7 i8 ⊢
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩ := h
  have ne : ∀ k, used s k → k ≠ j := fun k hk e => i2 (e ▸ hk)
  have hij := ne i hi
  have A := h9 i hi
  have hxj : (s.r i).nextB ≠ j := by
    rcases A with A | A
    · omega
    · exact ne _ A.1
  have hxi : (s.r i).nextB ≠ i := by
    rcases A with A | A
    · have := hi.1; omega
    · intro e; have := A.2.2.1; rw [e] at this; have := h7 i hi; omega
  have u2 : ∀ k, used s2 k ↔ used s k ∨ k = j := by intro k; rw [← i3]; subst hs2; rfl
  have rn : s2.r j = fresh ((s.r i).off + need) ((s.r i).size - need) i (s.r i).nextB := by
    subst hs2; simp [St.mod, i4, Ne.symm hij, Ne.symm hxj]
  have rs : ∀ k, k ≠ j → (s2.r k).buf = (s.r k).buf ∧ (s2.r k).off = (s.r k).off ∧
      (s2.r k).size = (if k = i then need else (s.r k).size) ∧ (s2.r k).prevF = (s.r k).prevF ∧
      (s2.r k).nextF = (s.r k).nextF ∧
      (s2.r k).prevE = (s.r k).prevE ∧ (s2.r k).nextE = (s.r k).nextE ∧
      (s2.r k).nextB = (if k = i then j else (s.r k).nextB) ∧
      (s2.r k).prevB = (if k = (s.r i).nextB then j else (s.r k).prevB) := by
    intro k hk; subst hs2; simp only [St.mod, i4]
    by_cases e1 : k = i
    · subst e1; simp [hk, Ne.symm hxi]
    · by_cases e2 : k = (s.r i).nextB
      · subst e2; simp [hxi, hxj]
      · simp [e1, e2, hk]
  have j0 : (0 : Nat) ≠ j := Ne.symm i1
  refine ⟨⟨i1, i2, u2, ?_, rn, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩⟩
  · subst hs2; exact i5
  · rw [(rs i hij).2.2.1, ite_eq_left rfl]
  · intro k hk
    have hkj : k ≠ j := by rcases hk with hk | rfl; exact ne k hk; exact j0
    have a := rs k hkj
    refine ⟨a.1, a.2.1, ?_, a.2.2.2⟩
    intro e; rw [a.2.2.1, ite_eq_right e]
  · subst hs2; exact i6
  · rw [(rs 0 j0).1]; exact h2
  · rw [(rs 0 j0).2.2.1, ite_eq_right (Ne.symm hi.1)]; exact h3
  · subst hs2; exact i7
  · subst hs2; exact i8
  · intro k b hk; simp only [upd]
    rcases (u2 k).mp hk with hk | rfl
    · rw [(rs k (ne k hk)).1, ite_eq_right (ne k hk)]; exact h6 k b hk
    · rw [rn]; simp [fresh]
  · intro k hk
    rcases (u2 k).mp hk with hk | rfl
    · rw [(rs k (ne k hk)).2.2.1]; split
      · exact hn
      · exact h7 k hk
    · rw [rn]; have := h7 i hi; simp only [fresh]; omega
  · intro k hk; simp only [upd]
    have a := h8 i hi
    rcases (u2 k).mp hk with hk | rfl
    · rw [(rs k (ne k hk)).2.2.1, (rs k (ne k hk)).2.1, ite_eq_right (ne k hk)]; split
      · rename_i e; subst e; omega
      · exact h8 k hk
    · rw [rn, ite_eq_left rfl]; simp only [fresh]; omega
  · intro k hk; simp only [upd, u2]
    rcases (u2 k).mp hk with hk | rfl
    · rw [(rs k (ne k hk)).2.2.2.2.2.2.2.1, ite_eq_right (ne k hk), (rs k (ne k hk)).2.1, (rs k (ne k hk)).2.2.1]
      by_cases e : k = i
      · subst e; simp [rn, fresh, i1]
      · simp only [ite_eq_right e]
        rcases h9 k hk with a | ⟨a1, a2, a3, a4⟩
        · exact .inl a
        · have n1 := ne _ a1
          have : (s.r k).nextB ≠ (s.r i).nextB := by
            intro e'; rw [e'] at a1 a4
            rcases A with A | A
            · exact a1.1 A
            · exact e (a4.symm.trans A.2.2.2)
          right; rw [(rs _ n1).2.1, (rs _ n1).2.2.2.2.2.2.2.2]; simp [n1, this, a1, a2, a3, a4]
    · simp only [rn, fresh]
      rcases A with A | ⟨a1, a2, a3, a4⟩
      · exact .inl A
      · right; rw [(rs _ hxj).2.1, (rs _ hxj).2.2.2.2.2.2.2.2]; simp [hxj, a1, a2, a3]; omega
  · intro k hk; simp only [u2]
    rcases (u2 k).mp hk with hk | rfl
    · rw [(rs k (ne k hk)).2.2.2.2.2.2.2.2]
      by_cases e : k = (s.r i).nextB
      · rw [ite_eq_left e, rn]; simp [fresh, e]
      · rw [ite_eq_right e]
        rcases h10 k hk with a | ⟨a1, a2⟩
        · exact .inl a
        · have n1 := ne _ a1
          have : (s.r k).prevB ≠ i := by intro e'; rw [e'] at a2; exact e a2.symm
          right; rw [(rs _ n1).2.2.2.2.2.2.2.1, ite_eq_right this]; exact ⟨.inl a1, a2⟩
    · simp only [rn, fresh]; right
      rw [(rs i hij).2.2.2.2.2.2.2.1, ite_eq_left rfl]; exact ⟨.inl hi, rfl⟩
  · intro k hk; simp only [upd]
    rcases (u2 k).mp hk with hk | rfl
    · rw [ite_eq_right (ne k hk)]
      intro c
      by_cases e : k = i
      · subst e; exact hm
      · apply h11 k hk
        rw [(rs k (ne k hk)).2.2.1, (rs k (ne k hk)).2.2.2.2.2.2.2.1, (rs k (ne k hk)).2.2.2.2.2.2.2.2,
          ite_eq_right e, ite_eq_right e] at c
        by_cases e' : k = (s.r i).nextB
        · right; right
          rcases A with A | A
          · exact absurd (e'.trans A) hk.1
          · rw [e', A.2.2.2]; exact hi.1
        · rwa [ite_eq_right e'] at c
    · rw [ite_eq_left rfl]; intro _; exact hm
  · intro k m hk hm' hkm; simp only [upd]
    have sz := h7 i hi
    rcases (u2 k).mp hk with hk | rfl <;> rcases (u2 m).mp hm' with hm' | rfl
    · rw [ite_eq_right (ne k hk), ite_eq_right (ne m hm'), (rs k (ne k hk)).2.1, (rs k (ne k hk)).2.2.1,
        (rs m (ne m hm')).2.1, (rs m (ne m hm')).2.2.1]
      intro ho
      have a := h12 k m hk hm' hkm ho
      by_cases e : k = i
      · subst e; rw [ite_eq_left rfl, ite_eq_right (Ne.symm hkm)]; omega
      · rw [ite_eq_right e]
        by_cases e : m = i
        · subst e; rw [ite_eq_left rfl]; omega
        · rw [ite_eq_right e]; exact a
    · rw [ite_eq_right (ne k hk), ite_eq_left rfl, (rs k (ne k hk)).2.1, (rs k (ne k hk)).2.2.1, rn]
      intro ho; simp only [fresh]
      by_cases e : k = i
      · subst e; rw [ite_eq_left rfl]; omega
      · rw [ite_eq_right e]; have a := h12 k i hk hi e ho; omega
    · rw [ite_eq_right (ne m hm'), ite_eq_left rfl, (rs m (ne m hm')).2.1, (rs m (ne m hm')).2.2.1, rn]
      intro ho; simp only [fresh]
      by_cases e : m = i
      · subst e; rw [ite_eq_left rfl]; omega
      · rw [ite_eq_right e]; have a := h12 m i hm' hi e ho.symm; omega
    · exact absurd rfl hkm
  · intro k hk
    rcases (u2 k).mp hk with hk | rfl
    · rw [(rs k (ne k hk)).2.1, (rs k (ne k hk)).2.2.2.2.2.2.2.2]; split
      · intro e; exact absurd e i1
      · exact h13 k hk
    · rw [rn]; intro e; exact absurd e hi.1
  · intro k hk; simp only [upd]
    rcases (u2 k).mp hk with hk | rfl
    · rw [ite_eq_right (ne k hk)]; exact h14 k hk
    · rw [ite_eq_left rfl]; exact h14 i hi

/-! ## Whole operations -/

theorem Lists.frame (h : Lists L s) {s' : St β} (hh : s'.heads = s.heads)
    (hf : ∀ i, L i → (s'.r i).size = (s.r i).size ∧ (s'.r i).prevF = (s.r i).prevF ∧
      (s'.r i).nextF = (s.r i).nextF) : Lists L s' := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  refine ⟨h1, ?_, ?_, ?_⟩
  · intro i hi
    rw [(hf i hi).1, (hf i hi).2.2]
    rcases h2 i hi with a | a
    · exact .inl a
    · right; rw [(hf _ a.1).1, (hf _ a.1).2.1]; exact a
  · intro i hi
    rw [(hf i hi).1, (hf i hi).2.1, hh]
    rcases h3 i hi with a | a
    · exact .inl a
    · right; rw [(hf _ a.1).1, (hf _ a.1).2.2]; exact a
  · intro c; rw [hh]; intro hc
    have a := h4 c hc
    rw [(hf _ a.1).1, (hf _ a.1).2.1]; exact a

theorem Empties.frame (h : Empties E s) {s' : St β}
    (hf : ∀ i, i = 0 ∨ E i → (s'.r i).prevE = (s.r i).prevE ∧ (s'.r i).nextE = (s.r i).nextE) : Empties E s' := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨h1, ?_, ?_⟩
  · intro i hi
    have a := h2 i hi
    rw [(hf i hi).2, (hf _ a.1).1]; exact a
  · intro i hi
    have a := h3 i hi
    rw [(hf i hi).1, (hf _ a.1).2]; exact a

/-- Region `i` is handed out. -/
def live (s : St β) (i : Nat) : Prop := used s i ∧ (s.r i).buf = none

/-- The handed-out regions in `P` stay where they are. -/
def Keeps (P : Nat → Prop) (own : Nat → β) (s : St β) (own' : Nat → β) (s' : St β) : Prop :=
  ∀ k, P k → live s k → live s' k ∧ (s'.r k).off = (s.r k).off ∧ (s'.r k).size = (s.r k).size ∧ own' k = own k

theorem Keeps.refl (P : Nat → Prop) (own : Nat → β) (s : St β) : Keeps P own s own s :=
  fun _ _ h => ⟨h, rfl, rfl, rfl⟩

theorem Keeps.trans {P : Nat → Prop} {o1 o2 o3 : Nat → β} {s1 s2 s3 : St β}
    (a : Keeps P o1 s1 o2 s2) (b : Keeps P o2 s2 o3 s3) : Keeps P o1 s1 o3 s3 := by
  intro k hk hl
  obtain ⟨a1, a2, a3, a4⟩ := a k hk hl
  obtain ⟨b1, b2, b3, b4⟩ := b k hk a1
  exact ⟨b1, b2.trans a2, b3.trans a3, b4.trans a4⟩

theorem Keeps.mono {P Q : Nat → Prop} {o1 o2 : Nat → β} {s1 s2 : St β}
    (a : Keeps P o1 s1 o2 s2) (h : ∀ k, Q k → P k) : Keeps Q o1 s1 o2 s2 := fun k hk => a k (h k hk)

theorem Inv.listed_of_neighbour (h : Inv cap min B own s) {i : Nat} (hi : used s i) (hb : (s.r i).buf ≠ none)
    (hn : (s.r i).nextB ≠ 0 ∨ (s.r i).prevB ≠ 0) : listed min s i := by
  have a := h.core.small i hi (.inr hn)
  have b := h.core.fits i hi
  exact ⟨hi, hb, by omega⟩

/-- A free region leaves its lists and is handed out. `s'` is the state after both lists are updated. -/
theorem take_inv (h : Inv cap min B own s) {i : Nat} {s' : St β} (hi : used s i)
    (hn : s'.n = s.n) (hs : s'.slots = s.slots)
    (hf : ∀ j, (s'.r j).off = (s.r j).off ∧ (s'.r j).size = (s.r j).size ∧ (s'.r j).prevB = (s.r j).prevB ∧
      (s'.r j).nextB = (s.r j).nextB ∧ (s'.r j).buf = if j = i then none else (s.r j).buf)
    (hl : Lists (fun j => j ≠ i ∧ listed min s j) s') (he : Empties (fun j => j ≠ i ∧ empty s j) s') :
    Inv cap min B own s' ∧ live s' i ∧ (∀ P, Keeps P own s own s') := by
  have hu : ∀ k, used s' k ↔ used s k := by intro k; simp only [used, hn, hs]
  have hc : Core cap min B own s' := by
    refine h.core.frame hn hs (fun j => ⟨(hf j).1, (hf j).2.1, (hf j).2.2.1, (hf j).2.2.2.1⟩) ?_ ?_
    · rw [(hf 0).2.2.2.2]; split; rfl; exact h.core.dbuf
    · intro k b hk; rw [(hf k).2.2.2.2]; split
      · intro e; cases e
      · exact h.core.buf k b hk
  refine ⟨⟨hc, hl.congr ?_, he.congr ?_⟩, ⟨(hu i).mpr hi, by rw [(hf i).2.2.2.2, ite_eq_left rfl]⟩, ?_⟩
  · intro k; simp only [listed, hu, hf]; grind
  · intro k; simp only [empty, hu, hf]; grind
  · intro P k _ hk
    refine ⟨⟨(hu k).mpr hk.1, ?_⟩, (hf k).1, (hf k).2.1, rfl⟩
    rw [(hf k).2.2.2.2]; split; rfl; exact hk.2

/-- Unlinking a free region that is not a whole buffer. -/
theorem unlink_inv (h : Inv cap min B own s) {i : Nat} (hi : listed min s i) (hw : ¬ empty s i) :
    Inv cap min B own (unlink s i) ∧ live (unlink s i) i ∧ (∀ P, Keeps P own s own (unlink s i)) := by
  refine take_inv h hi.1 rfl rfl (fun j => ?_) (unlink_lists h.lists hi) ?_
  · simp only [unlink_same, unlink_buf, and_self]
  · refine (h.empties.frame (fun j _ => ?_)).congr (fun k => ⟨fun a => a.2, fun a => ⟨fun e => hw (e ▸ a), a⟩⟩)
    simp only [unlink_same, and_self]

/-- Unlinking an empty buffer that is also in a free list, in either order. -/
theorem unlink_remove_inv (h : Inv cap min B own s) {i : Nat} (hi : listed min s i) (hw : empty s i) :
    (Inv cap min B own (removeE (unlink s i) i) ∧ live (removeE (unlink s i) i) i ∧
      (∀ P, Keeps P own s own (removeE (unlink s i) i))) ∧
    (Inv cap min B own (unlink (removeE s i) i) ∧ live (unlink (removeE s i) i) i ∧
      (∀ P, Keeps P own s own (unlink (removeE s i) i))) := by
  constructor
  · refine take_inv h hi.1 rfl rfl (fun j => ?_) ?_ ?_
    · simp only [unlink_same, removeE_same, unlink_buf, and_self]
    · exact (unlink_lists h.lists hi).frame rfl (fun j _ => by simp only [removeE_same, and_self])
    · exact remove_empties (h.empties.frame (fun j _ => by simp only [unlink_same, and_self])) hw
  · refine take_inv h hi.1 rfl rfl (fun j => ?_) ?_ ?_
    · simp only [unlink_same, removeE_same, unlink_buf, and_self]
    · have q := unlink_lists (h.lists.frame (s' := removeE s i) rfl (fun j _ => by simp only [removeE_same, and_self])) hi
      exact q
    · exact (remove_empties h.empties hw).frame (fun j _ => by simp only [unlink_same, and_self])

theorem clearBuf_fields (s : St β) (i j : Nat) : (clearBuf s i).r j = { s.r j with buf := if j = i then none else (s.r j).buf } := by
  by_cases e : j = i
  · subst e; simp [clearBuf, St.mod]
  · simp [clearBuf, St.mod, e]

/-- An empty buffer above the minimum size is in no free list. -/
theorem clear_remove_inv (h : Inv cap min B own s) {i : Nat} (hi : empty s i) (hs : min < (s.r i).size) :
    Inv cap min B own (clearBuf (removeE s i) i) ∧ live (clearBuf (removeE s i) i) i ∧
      (∀ P, Keeps P own s own (clearBuf (removeE s i) i)) := by
  refine take_inv h hi.1 rfl rfl (fun j => ?_) ?_ ?_
  · simp only [clearBuf_fields, removeE_same, and_self]
  · refine (h.lists.frame (s' := clearBuf (removeE s i) i) rfl (fun j _ => ?_)).congr (fun k => ?_)
    · simp only [clearBuf_fields, removeE_same, and_self]
    · refine ⟨fun a => a.2, fun a => ⟨?_, a⟩⟩
      intro e; subst e; have := a.2.2; omega
  · exact (remove_empties h.empties hi).frame (fun j _ => by simp only [clearBuf_fields, and_self])

/-- A handed-out region that is a whole buffer can be dropped. -/
theorem recycle_inv (h : Inv cap min B own s) {i : Nat} (hi : live s i) (hn : (s.r i).nextB = 0)
    (hp : (s.r i).prevB = 0) :
    Inv cap min B own (recycle s i) ∧ Keeps (· ≠ i) own s own (recycle s i) := by
  have c := h.core
  have U := fun k => used_recycle (s := s) (i := i) (k := k)
  have R : ∀ k, (recycle s i).r k = s.r k := fun _ => rfl
  refine ⟨⟨⟨c.pos, c.dbuf, c.dsize, List.nodup_cons.mpr ⟨hi.1.2.2, c.nodup⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    fun k hk => c.first k ((U k).mp hk).1, fun k hk => c.known k ((U k).mp hk).1⟩, ?_, ?_⟩, ?_⟩
  · intro k hk; rcases List.mem_cons.mp hk with rfl | hk
    · exact ⟨hi.1.1, hi.1.2.1⟩
    · exact c.slot k hk
  · intro k b hk; exact c.buf k b ((U k).mp hk).1
  · intro k hk; exact c.size k ((U k).mp hk).1
  · intro k hk; exact c.fits k ((U k).mp hk).1
  · intro k hk; have hk := ((U k).mp hk).1
    rcases c.next k hk with a | a
    · exact .inl a
    · right; simp only [R, U]; refine ⟨⟨a.1, ?_⟩, a.2⟩
      intro e; have := a.2.2.2; rw [e, hp] at this; exact hk.1 this.symm
  · intro k hk; have hk := ((U k).mp hk).1
    rcases c.prev k hk with a | a
    · exact .inl a
    · right; simp only [R, U]; refine ⟨⟨a.1, ?_⟩, a.2⟩
      intro e; have := a.2; rw [e, hn] at this; exact hk.1 this.symm
  · intro k hk; exact c.small k ((U k).mp hk).1
  · intro k m hk hm; exact c.disj k m ((U k).mp hk).1 ((U m).mp hm).1
  · refine (h.lists.frame (s' := recycle s i) rfl (fun _ _ => ⟨rfl, rfl, rfl⟩)).congr (fun k => ?_)
    simp only [listed, U, R]
    refine ⟨fun a => ⟨a.1.1, a.2⟩, fun a => ⟨⟨a.1, ?_⟩, a.2⟩⟩
    intro e; exact a.2.1 (e ▸ hi.2)
  · refine (h.empties.frame (s' := recycle s i) (fun _ _ => ⟨rfl, rfl⟩)).congr (fun k => ?_)
    simp only [empty, U, R]
    refine ⟨fun a => ⟨a.1.1, a.2⟩, fun a => ⟨⟨a.1, ?_⟩, a.2⟩⟩
    intro e; exact a.2.1 (e ▸ hi.2)
  · intro k hk hl
    exact ⟨⟨(U k).mpr ⟨hl.1, hk⟩, hl.2⟩, rfl, rfl, rfl⟩

/-- Two handed-out neighbours become one. -/
theorem merge_inv (h : Inv cap min B own s) {l r : Nat} (hl : live s l) (hr : live s r) (hn : (s.r l).nextB = r) :
    Inv cap min B own (merge s l r) ∧ live (merge s l r) l ∧
      Keeps (fun k => k ≠ l ∧ k ≠ r) own s own (merge s l r) := by
  have F := fun j => merge_fields s l r j
  have U := fun k => used_merge (s := s) (l := l) (r := r) (k := k)
  have hlr : l ≠ r := by
    intro e; have a := (h.core.next l hl.1).resolve_left (by rw [hn]; exact hr.1.1)
    have := a.2.2.1; rw [hn, ← e] at this; have := (h.core.size l hl.1).1; omega
  refine ⟨⟨merge_core h.core hl.1 hr.1 hn, ?_, ?_⟩, ⟨(U l).mpr ⟨hl.1, hlr⟩, (F l).1.trans hl.2⟩, ?_⟩
  · refine (h.lists.frame (s' := merge s l r) rfl (fun k hk => ?_)).congr (fun k => ?_)
    · have : k ≠ l := fun e => hk.2.1 (e ▸ hl.2)
      exact ⟨by rw [(F k).2.2.2.2.2.2.1, ite_eq_right this], (F k).2.2.1, (F k).2.2.2.1⟩
    · simp only [listed, U, F]
      by_cases e : k = l
      · subst e; simp [hl.2]
      · by_cases e' : k = r
        · subst e'; simp [hr.2]
        · simp [e, e']
  · refine (h.empties.frame (s' := merge s l r) (fun k _ => ⟨(F k).2.2.2.2.1, (F k).2.2.2.2.2.1⟩)).congr (fun k => ?_)
    simp only [empty, U, F]
    by_cases e : k = l
    · subst e; simp [hl.2]
    · by_cases e' : k = r
      · subst e'; simp [hr.2]
      · simp only [e, e', ite_false, ne_eq, not_false_eq_true, and_true]
        by_cases e2 : k = (s.r r).nextB
        · rw [ite_eq_left e2]
          constructor
          · intro a; exact absurd a.2.2.2 hl.1.1
          · intro a; exfalso
            rcases h.core.next r hr.1 with b | b
            · exact a.1.1 (e2.trans b)
            · rw [← e2] at b; exact hr.1.1 (b.2.2.2.symm.trans a.2.2.2)
        · rw [ite_eq_right e2]
  · intro k hk hlk
    exact ⟨⟨(U k).mpr ⟨hlk.1, hk.2⟩, (F k).1.trans hlk.2⟩, (F k).2.1,
      by rw [(F k).2.2.2.2.2.2.1, ite_eq_right hk.1], rfl⟩

/-- A handed-out region becomes free. `s'` is the state after the lists are updated. -/
theorem give_inv (h : Inv cap min B own s) {i : Nat} {s' : St β} (hi : live s i)
    (hn : s'.n = s.n) (hs : s'.slots = s.slots)
    (hf : ∀ j, (s'.r j).off = (s.r j).off ∧ (s'.r j).size = (s.r j).size ∧ (s'.r j).prevB = (s.r j).prevB ∧
      (s'.r j).nextB = (s.r j).nextB ∧ (s'.r j).buf = if j = i then some (own i) else (s.r j).buf)
    (hl : Lists (fun j => (j = i ∧ (s.r i).size ≤ min) ∨ listed min s j) s')
    (he : Empties (fun j => (j = i ∧ (s.r i).nextB = 0 ∧ (s.r i).prevB = 0) ∨ empty s j) s') :
    Inv cap min B own s' ∧ Keeps (· ≠ i) own s own s' := by
  have hu : ∀ k, used s' k ↔ used s k := by intro k; simp only [used, hn, hs]
  have hc : Core cap min B own s' := by
    refine h.core.frame hn hs (fun j => ⟨(hf j).1, (hf j).2.1, (hf j).2.2.1, (hf j).2.2.2.1⟩) ?_ ?_
    · rw [(hf 0).2.2.2.2, ite_eq_right (Ne.symm hi.1.1)]; exact h.core.dbuf
    · intro k b hk; rw [(hf k).2.2.2.2]; split
      · intro e; cases e; rename_i e; rw [e]
      · exact h.core.buf k b hk
  have h1 := hi.1
  have h2 := hi.2
  refine ⟨⟨hc, hl.congr ?_, he.congr ?_⟩, ?_⟩
  · intro k; simp only [listed, hu, hf]
    by_cases e : k = i
    · subst e; simp [h1, h2]
    · simp [e]
  · intro k; simp only [empty, hu, hf]
    by_cases e : k = i
    · subst e; simp [h1, h2]
    · simp [e]
  · intro k hk hlk
    refine ⟨⟨(hu k).mpr hlk.1, ?_⟩, (hf k).1, (hf k).2.1, rfl⟩
    rw [(hf k).2.2.2.2, ite_eq_right hk]; exact hlk.2

theorem live.not_listed {i : Nat} (h : live s i) : ¬ listed min s i := fun a => a.2.1 h.2
theorem live.not_empty {i : Nat} (h : live s i) : ¬ empty s i := fun a => a.2.1 h.2

theorem link_inv (h : Inv cap min B own s) {i : Nat} (hi : live s i)
    (hw : ¬ ((s.r i).nextB = 0 ∧ (s.r i).prevB = 0)) :
    Inv cap min B own (link s i (own i)) ∧ Keeps (· ≠ i) own s own (link s i (own i)) := by
  have hs : (s.r i).size ≤ min := by
    have a := h.core.small i hi.1 (.inr (by omega)); have b := h.core.fits i hi.1; omega
  refine give_inv h hi rfl rfl (fun j => ?_) ?_ ?_
  · simp only [link_same, link_buf, and_self]
  · exact (link_lists h.lists (own i) hi.1.1 hi.not_listed).congr (fun k => by simp [hs])
  · exact (h.empties.frame (fun j _ => by simp only [link_same, and_self])).congr (fun k => by simp [hw])

theorem link_push_inv (h : Inv cap min B own s) {i : Nat} (hi : live s i)
    (hw : (s.r i).nextB = 0 ∧ (s.r i).prevB = 0) (hs : (s.r i).size ≤ min) :
    Inv cap min B own (pushE (link s i (own i)) i) ∧ Keeps (· ≠ i) own s own (pushE (link s i (own i)) i) := by
  refine give_inv h hi rfl rfl (fun j => ?_) ?_ ?_
  · simp only [link_same, pushE_same, link_buf, and_self]
  · exact ((link_lists h.lists (own i) hi.1.1 hi.not_listed).frame (s' := pushE (link s i (own i)) i) rfl
      (fun j _ => by simp only [pushE_same, and_self])).congr (fun k => by simp [hs])
  · exact (push_empties (h.empties.frame (fun j _ => by simp only [link_same, and_self])) hi.1.1
      hi.not_empty).congr (fun k => by simp [hw])

theorem setBuf_fields (s : St β) (i j : Nat) (b : β) :
    (setBuf s i b).r j = { s.r j with buf := if j = i then some b else (s.r j).buf } := by
  by_cases e : j = i
  · subst e; simp [setBuf, St.mod]
  · simp [setBuf, St.mod, e]

theorem set_push_inv (h : Inv cap min B own s) {i : Nat} (hi : live s i)
    (hw : (s.r i).nextB = 0 ∧ (s.r i).prevB = 0) (hs : min < (s.r i).size) :
    Inv cap min B own (pushE (setBuf s i (own i)) i) ∧ Keeps (· ≠ i) own s own (pushE (setBuf s i (own i)) i) := by
  refine give_inv h hi rfl rfl (fun j => ?_) ?_ ?_
  · simp only [pushE_same, setBuf_fields, and_self]
  · exact (h.lists.frame (s' := pushE (setBuf s i (own i)) i) rfl
      (fun j _ => by simp only [pushE_same, setBuf_fields, and_self])).congr
      (fun k => by simp [Nat.not_le.mpr hs])
  · exact (push_empties (h.empties.frame (fun j _ => by simp only [setBuf_fields, and_self])) hi.1.1
      hi.not_empty).congr (fun k => by simp [hw])

/-- A new backing buffer, handed out whole. -/
theorem insert_inv (h : Inv cap min B own s) {b : β} {size : Nat} (hs : 0 < size ∧ size % 64 = 0)
    (hc : cap b = size) (hf : ¬ B b) {j : Nat} {s' : St β}
    (e : insert s 0 size 0 0 = (j, s')) :
    Inv cap min (fun x => x = b ∨ B x) (upd own j b) s' ∧ live s' j ∧ (s'.r j).off = 0 ∧ (s'.r j).size = size ∧ ¬ used s j ∧
      (∀ k, used s' k ↔ used s k ∨ k = j) ∧ (∀ P, Keeps P own s (upd own j b) s') := by
  have I := insert_spec h.core.pos h.core.nodup h.core.slot 0 size 0 0
  have C := insert_core h.core hs hc hf
  rw [e] at I C
  obtain ⟨i1, i2, i3, i4, i5, -, -, -⟩ := I
  simp only at C i1 i2 i3 i4 i5
  have ne : ∀ k, used s k → k ≠ j := fun k hk e => i2 (e ▸ hk)
  have hj : s'.r j = fresh 0 size 0 0 := by rw [i4, ite_eq_left rfl]
  refine ⟨⟨C, ?_, ?_⟩, ⟨(i3 j).mpr (.inr rfl), by rw [hj]; rfl⟩, by rw [hj]; rfl, by rw [hj]; rfl, i2, i3, ?_⟩
  · refine (h.lists.frame i5 (fun k hk => ?_)).congr (fun k => ?_)
    · rw [i4, ite_eq_right (ne k hk.1)]; exact ⟨rfl, rfl, rfl⟩
    · simp only [listed, i3, i4]
      by_cases e : k = j
      · subst e; simp [i2, fresh]
      · simp [e]
  · refine (h.empties.frame (fun k hk => ?_)).congr (fun k => ?_)
    · have : k ≠ j := by rcases hk with rfl | hk; exact Ne.symm i1; exact ne k hk.1
      rw [i4, ite_eq_right this]; exact ⟨rfl, rfl⟩
    · simp only [empty, i3, i4]
      by_cases e : k = j
      · subst e; simp [i2, fresh]
      · simp [e]
  · intro P k _ hk
    have n := ne k hk.1
    have rk : s'.r k = s.r k := by rw [i4, ite_eq_right n]
    exact ⟨⟨(i3 k).mpr (.inl hk.1), by rw [rk]; exact hk.2⟩, by rw [rk], by rw [rk], by simp [upd, n]⟩

/-- A handed-out region keeps its first `need` bytes, and the rest becomes free. -/
theorem split_inv (h : Inv cap min B own s) {i need : Nat} (hi : live s i) (hn : 0 < need ∧ need % 64 = 0)
    (hle : need ≤ (s.r i).size) (hm : need < (s.r i).size → (s.r i).size ≤ min) :
    ∃ own', Inv cap min B own' (split s i need (own i)) ∧ live (split s i need (own i)) i ∧ own' i = own i ∧
      ((split s i need (own i)).r i).off = (s.r i).off ∧ need ≤ ((split s i need (own i)).r i).size ∧
      Keeps (· ≠ i) own s own' (split s i need (own i)) := by
  unfold split
  by_cases hlt : (s.r i).size ≤ need
  · rw [ite_eq_left hlt]; exact ⟨own, h, hi, rfl, rfl, hle, Keeps.refl _ _ _⟩
  rw [ite_eq_right hlt]
  have hlt : need < (s.r i).size := by omega
  generalize hc : cut s i need = p
  obtain ⟨j, s1⟩ := p
  obtain ⟨⟨c1, c2, c3, c4, c5, c6, c7⟩, C⟩ :=
    cut_core h.core hi.1 hn hlt (h.core.small i hi.1 (.inl (hm hlt))) hc
  have ne : ∀ k, used s k → k ≠ j := fun k hk e => c2 (e ▸ hk)
  have hij := ne i hi.1
  have I1 : Inv cap min B (upd own j (own i)) s1 := by
    refine ⟨C, (h.lists.frame c4 (fun k hk => ?_)).congr (fun k => ?_),
      (h.empties.frame (fun k hk => ?_)).congr (fun k => ?_)⟩
    · have a := c7 k (.inl hk.1)
      have : k ≠ i := fun e => hk.2.1 (e ▸ hi.2)
      exact ⟨a.2.2.1 this, a.2.2.2.1, a.2.2.2.2.1⟩
    · simp only [listed, c3]
      by_cases e : k = j
      · subst e; rw [c5]; simp [c2, fresh]
      · by_cases e' : k = i
        · subst e'; rw [(c7 k (.inl hi.1)).1]; simp [hi.2]
        · by_cases u : used s k
          · rw [(c7 k (.inl u)).1, (c7 k (.inl u)).2.2.1 e']; simp [e]
          · simp [u, e]
    · have a := c7 k (by rcases hk with a | a; exact .inr a; exact .inl a.1)
      exact ⟨a.2.2.2.2.2.1, a.2.2.2.2.2.2.1⟩
    · simp only [empty, c3]
      by_cases e : k = j
      · subst e; rw [c5]; simp [c2, fresh]
      · by_cases e' : k = i
        · subst e'; rw [(c7 k (.inl hi.1)).1]; simp [hi.2]
        · by_cases u : used s k
          · have a := c7 k (.inl u)
            rw [a.1, a.2.2.2.2.2.2.2.1, a.2.2.2.2.2.2.2.2, ite_eq_right e']
            by_cases e2 : k = (s.r i).nextB
            · rw [ite_eq_left e2]
              have b := (h.core.next i hi.1).resolve_left (by rw [← e2]; exact u.1)
              rw [← e2] at b
              simp [c1, b.2.2.2, hi.1.1]
            · rw [ite_eq_right e2]; simp [e]
          · simp [u, e]
  have lj : live s1 j := ⟨(c3 j).mpr (.inr rfl), by rw [c5]; rfl⟩
  have B := link_inv I1 lj (by rw [c5]; simp [fresh, hi.1.1])
  have oj : upd own j (own i) j = own i := by simp [upd]
  rw [oj] at B
  have K : Keeps (fun k => k ≠ i) own s (upd own j (own i)) s1 := by
    intro k hk hl
    have a := c7 k (.inl hl.1)
    exact ⟨⟨(c3 k).mpr (.inl hl.1), a.1.trans hl.2⟩, a.2.1, a.2.2.1 hk, by simp [upd, ne k hl.1]⟩
  have a := c7 i (.inl hi.1)
  have li : live s1 i := ⟨(c3 i).mpr (.inl hi.1), a.1.trans hi.2⟩
  have Bi := B.2 i hij li
  refine ⟨_, B.1, Bi.1, by simp [upd, hij], Bi.2.1.trans a.2.1, by rw [Bi.2.2.1, c6]; exact Nat.le_refl _, ?_⟩
  intro k hk hl
  obtain ⟨k1, k2, k3, k4⟩ := K k hk hl
  obtain ⟨b1, b2, b3, b4⟩ := B.2 k (ne k hl.1) k1
  exact ⟨b1, b2.trans k2, b3.trans k3, b4.trans k4⟩

end UzuSpec.Allocator

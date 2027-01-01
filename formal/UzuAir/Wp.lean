import UzuAir.Group
import UzuAir.Steps
/-!
# What has to hold for a block to do its work

`wp` walks over the code of a block and collects what has to be true: every access inside its buffer, no division by
zero, no broken promise of the compiler, and at the end the given condition. It is a function, so `simp` computes it
from the code of a kernel, and only arithmetic is left to prove. Loops are done by induction over `Goes`.
-/
namespace UzuAir

variable {f : Fn} {size : Nat → Nat} {R W : Bytes} {Q : Mem → Prop}

/-- From `s` and `m` the thread alone gets to its end, and the memory then satisfies `Q`. -/
def Goes (f : Fn) (size : Nat → Nat) (R W : Bytes) (Q : Mem → Prop) (s : State) (m : Mem) : Prop :=
  ∃ m', Run f size R W s m .done m' ∧ Q m'

theorem Goes.mono {Q' : Mem → Prop} {s : State} {m : Mem} (h : Goes f size R W Q s m) (hq : ∀ m, Q m → Q' m) :
    Goes f size R W Q' s m := by
  obtain ⟨m', a, b⟩ := h
  exact ⟨m', a, hq _ b⟩

/-- When an operation on integers has a result. -/
def Bin.Defined (op : Bin) (w a b : Nat) : Prop :=
  match op with
  | .udiv | .urem => b ≠ 0
  | .shl | .lshr => b < w
  | .lshrExact => b < w ∧ a % 2 ^ b = 0
  | _ => True

/-- `a % 2 ^ w`. It is opaque because the kernel, when it compares two terms with a remainder by `2 ^ 32`, may unfold it
and count down from there. -/
opaque wrapped : { f : Nat → Nat → Nat // ∀ w a, f w a = a % 2 ^ w } := ⟨fun w a => a % 2 ^ w, fun _ _ => rfl⟩

def wrap (w a : Nat) : Nat := wrapped.1 w a

theorem wrap_eq (w a : Nat) : wrap w a = a % 2 ^ w := wrapped.2 w a

theorem wrap_of_lt {w a : Nat} (h : a < 2 ^ w) : wrap w a = a := by rw [wrap_eq, Nat.mod_eq_of_lt h]

/-- `a - b` modulo `2 ^ w`. -/
def wrapSub (w a b : Nat) : Nat := wrap w (a + 2 ^ w - b)

theorem wrapSub_of_le {w a b : Nat} (h : b ≤ a) (ha : a < 2 ^ w) : wrapSub w a b = a - b := by
  rw [wrapSub, wrap_eq, show a + 2 ^ w - b = a - b + 2 ^ w by omega, Nat.add_mod_right]
  exact Nat.mod_eq_of_lt (by omega)

def Bin.result (op : Bin) (w a b : Nat) : Nat :=
  match op with
  | .add => wrap w (a + b)
  | .sub => wrapSub w a b
  | .mul => wrap w (a * b)
  | .udiv => a / b
  | .urem => a % b
  | .and => a &&& b
  | .or => a ||| b
  | .xor => a ^^^ b
  | .shl => wrap w (a * 2 ^ b)
  | .lshr | .lshrExact => a / 2 ^ b
  | .umin => min a b
  | .umax => max a b
  | .usubSat => a - b
  | .smin => if toSigned w a ≤ toSigned w b then a else b
  | .smax => if toSigned w a ≤ toSigned w b then b else a

theorem Bin.eval_eq {op : Bin} {w a b : Nat} (h : op.Defined w a b) : op.eval w a b = some (op.result w a b) := by
  cases op <;> simp_all [Bin.Defined, Bin.eval, Bin.result, wrapSub, wrap_eq] <;> omega

def wp (size : Nat → Nat) (R W : Bytes) : List Ins → (Nat → Val) → Mem → ((Nat → Val) → Mem → Prop) → Prop
  | [], ρ, m, k => k ρ m
  | .load d n p :: rest, ρ, m, k => match p.eval ρ with
    | .ptr b o => Fits (size b) o n ∧ (∀ o', o ≤ o' → o' < o + n → R b o') ∧
        wp size R W rest (set ρ d (.int (load m b o n))) m k
    | _ => False
  | .store n v p :: rest, ρ, m, k => match v.eval ρ, p.eval ρ with
    | .int x, .ptr b o => Fits (size b) o n ∧ (∀ o', o ≤ o' → o' < o + n → W b o') ∧
        wp size R W rest ρ (store m b o n x) k
    | _, _ => False
  | .loadVec d n l align p :: rest, ρ, m, k => match p.eval ρ with
    | .ptr b o => FitsVec (size b) o n l align ∧ (∀ o', o ≤ o' → o' < o + n * l → R b o') ∧
        wp size R W rest (set ρ d (.vec (loadVec m b o n l))) m k
    | _ => False
  | .storeVec n l align v p :: rest, ρ, m, k => match v.eval ρ, p.eval ρ with
    | .vec x, .ptr b o => x.length = l ∧ FitsVec (size b) o n l align ∧ (∀ o', o ≤ o' → o' < o + n * l → W b o') ∧
        wp size R W rest ρ (storeVec m b o n x) k
    | _, _ => False
  | .bin d op w a b :: rest, ρ, m, k => match a.eval ρ, b.eval ρ with
    | .int a, .int b => op.Defined w a b ∧ wp size R W rest (set ρ d (.int (op.result w a b))) m k
    | _, _ => False
  | .nowrap d op bits a b :: rest, ρ, m, k => match a.eval ρ, b.eval ρ with
    | .int a, .int b => match op.exact a b with
      | some v => v < 2 ^ bits ∧ wp size R W rest (set ρ d (.int v)) m k
      | none => False
    | _, _ => False
  | .signedNowrap d op w a b :: rest, ρ, m, k => match a.eval ρ, b.eval ρ with
    | .int a, .int b => match op.signedExact (toSigned w a) (toSigned w b) with
      | some v => (-2 ^ (w - 1) ≤ v ∧ v < 2 ^ (w - 1)) ∧
          wp size R W rest (set ρ d (.int (v % 2 ^ w).toNat)) m k
      | none => False
    | _, _ => False
  | i :: rest, ρ, m, k => match i.value ρ with
    | some (d, v) => wp size R W rest (set ρ d v) m k
    | none => False

def wpTerm (f : Fn) (size : Nat → Nat) (R W : Bytes) (Q : Mem → Prop) (label : Nat) (t : Term) (ρ : Nat → Val)
    (m : Mem) : Prop :=
  match t with
  | .ret => Q m
  | .br b => Goes f size R W Q (enter f ρ label b) m
  | .cond c b b' => match c.eval ρ with
    | .int v => (v ≠ 0 → Goes f size R W Q (enter f ρ label b) m) ∧
        (v = 0 → Goes f size R W Q (enter f ρ label b') m)
    | _ => False

theorem Goes.code {term : Term} {label : Nat} {code : List Ins} {ρ : Nat → Val} {m : Mem}
    (h : wp size R W code ρ m (wpTerm f size R W Q label term)) :
    Goes f size R W Q (.run ⟨ρ, code, term, label⟩) m := by
  induction code generalizing ρ m with
  | nil =>
    simp only [wp, wpTerm] at h
    split at h
    · exact ⟨m, .ret, h⟩
    · obtain ⟨m', r, q⟩ := h; exact ⟨m', .br r, q⟩
    · split at h
      · rename_i v hc
        by_cases hv : v = 0
        · obtain ⟨m', r, q⟩ := h.2 hv; exact ⟨m', .cond hc (by rw [ite_eq_left hv]; exact r), q⟩
        · obtain ⟨m', r, q⟩ := h.1 hv; exact ⟨m', .cond hc (by rw [ite_eq_right hv]; exact r), q⟩
      · exact h.elim
  | cons i rest ih =>
    cases i
    case load =>
      simp only [wp] at h
      split at h
      · rename_i hp; obtain ⟨m', r, q⟩ := ih h.2.2; exact ⟨m', .load hp h.1 h.2.1 r, q⟩
      · exact h.elim
    case store =>
      simp only [wp] at h
      split at h
      · rename_i hv hp; obtain ⟨m', r, q⟩ := ih h.2.2; exact ⟨m', .store hv hp h.1 h.2.1 r, q⟩
      · exact h.elim
    case loadVec =>
      simp only [wp] at h
      split at h
      · rename_i hp
        obtain ⟨m', r, q⟩ := ih h.2.2
        refine ⟨m', .step (by simp only [UzuAir.step, hp, ite_eq_left h.1]) ?_ ?_ r, q⟩
        · intro b' o' h'; simp only [reads, hp, spanVec] at h'; obtain ⟨rfl, h1, h2⟩ := h'; exact h.2.1 o' h1 h2
        · simp [writes]
      · exact h.elim
    case storeVec =>
      simp only [wp] at h
      split at h
      · rename_i hv hp
        obtain ⟨m', r, q⟩ := ih h.2.2.2
        refine ⟨m', .step (by simp only [UzuAir.step, hv, hp, ite_eq_left (And.intro h.1 h.2.1)]) ?_ ?_ r, q⟩
        · simp [reads]
        · intro b' o' h'; simp only [writes, hp, spanVec] at h'; obtain ⟨rfl, h1, h2⟩ := h'; exact h.2.2.1 o' h1 h2
      · exact h.elim
    case bin =>
      simp only [wp] at h
      split at h
      · rename_i ha hb
        obtain ⟨m', r, q⟩ := ih h.2
        exact ⟨m', .pure (by simp only [Ins.value, ha, hb, Bin.eval_eq h.1, Option.map_some]) r, q⟩
      · exact h.elim
    case nowrap =>
      simp only [wp] at h
      split at h
      · rename_i ha hb
        split at h
        · rename_i hv
          obtain ⟨m', r, q⟩ := ih h.2
          exact ⟨m', .pure (by simp only [Ins.value, ha, hb, hv, Option.bind_some, ite_eq_left h.1]) r, q⟩
        · exact h.elim
      · exact h.elim
    case signedNowrap =>
      simp only [wp] at h
      split at h
      · rename_i ha hb
        split at h
        · rename_i hv
          obtain ⟨m', r, q⟩ := ih h.2
          exact ⟨m', .pure (by simp only [Ins.value, ha, hb, hv, Option.bind_some, ite_eq_left h.1]) r, q⟩
        · exact h.elim
      · exact h.elim
    all_goals
      simp only [wp] at h
      split at h
      · rename_i hv; obtain ⟨m', r, q⟩ := ih h; exact ⟨m', .pure hv r, q⟩
      · exact h.elim

/-- Threads that need no barrier: all threads of a dispatch, in however many groups. Each does what it does alone. -/
theorem Good.alone {n : Nat} {R W : Fin n → Bytes} {start : Fin n → State} {m0 : Mem} {post : Mem → Prop}
    {Q : Fin n → Mem → Prop} (hd : Disjoint R W) (h : ∀ t, Goes f size (R t) (W t) (Q t) (start t) m0)
    (hp : ∀ (m1 : Fin n → Mem) m, (∀ t, Q t (m1 t)) → Merged W m0 m1 m → post m) : Good f size post start m0 :=
  .last R W (fun t => (h t).choose) hd (fun t => (h t).choose_spec.1) fun m hm => hp _ m (fun t => (h t).choose_spec.2) hm

/-- The bytes of thread `t` in buffer `B`: `len` bytes at `place t`. -/
def own (B : Nat) (place : Nat → Nat) (len t : Nat) : Bytes := span B (place t) len

/-- All other buffers, and the thread's own bytes. -/
def others (B : Nat) (place : Nat → Nat) (len t : Nat) : Bytes := fun b o => b ≠ B ∨ own B place len t b o

/-- **Each thread fills its own slot of one buffer.** Then the order of the threads does not matter, each slot holds
what its thread computed from the memory before the dispatch, and nothing else changes. -/
theorem Good.slots {n : Nat} (B : Nat) (place : Nat → Nat) (len : Nat) {start : Fin n → State} {m0 : Mem}
    {Q : Nat → Mem → Prop} (apart : ∀ t u, t < n → u < n → t ≠ u → place t + len ≤ place u ∨ place u + len ≤ place t)
    (depends : ∀ t m m', t < n → (∀ o : Int, place t ≤ o → o < place t + len → m' B o = m B o) → Q t m → Q t m')
    (h : ∀ t : Fin n, Goes f size (others B place len t) (own B place len t) (Q t) (start t) m0) :
    Good f size (n := n) (fun m => (∀ t, t < n → Q t m) ∧
      ∀ b o, (∀ t, t < n → ¬ own B place len t b o) → m b o = m0 b o) start m0 := by
  refine Good.alone (R := fun t => others B place len t) (W := fun t => own B place len t) (Q := fun t => Q t) ?_
    h fun m1 m hq hm => ⟨fun t ht => ?_, fun b o hb => hm.rest b o fun t => hb t t.2⟩
  · intro t u htu b o hw
    have := apart t u t.2 u.2 (fun e => htu (Fin.ext e))
    simp only [own, others, span] at hw ⊢
    omega
  · exact depends t (m1 ⟨t, ht⟩) m ht (fun o h1 h2 => hm.written ⟨t, ht⟩ B o ⟨rfl, h1, h2⟩) (hq ⟨t, ht⟩)

theorem places (n : Nat) : ∀ t u : Nat, t ≠ u → n * t + n ≤ n * u ∨ n * u + n ≤ n * t := by
  intro t u h
  rcases Nat.lt_or_gt_of_ne h with h | h
  · left; rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ h
  · right; rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ h

/-! ## Addresses and numbers as `simp` should see them -/

/-- Number `i` of the 16-bit numbers in a buffer. -/
def word16 (m : Mem) (b i : Nat) : Nat := load m b (2 * i : Nat) 2

theorem load_word (m : Mem) (b i : Nat) : load m b (4 * i : Nat) 4 = word m b i := rfl
theorem load_word_zero (m : Mem) (b : Nat) : load m b 0 4 = word m b 0 := rfl
theorem load_word16 (m : Mem) (b i : Nat) : load m b (2 * i : Nat) 2 = word16 m b i := rfl

theorem scaled (i n : Nat) : (i : Int) * (n : Nat) = (n * i : Nat) := by rw [Nat.mul_comm]; rfl
theorem scaled_add (n a b : Nat) : ((n * a : Nat) : Int) + (n * b : Nat) = (n * (a + b) : Nat) := by
  rw [Nat.mul_add]; rfl

theorem word16_lt (m : Mem) (b i : Nat) : word16 m b i < 2 ^ 16 := load_lt m b _ 2

theorem word16_store (m : Mem) (b i v : Nat) (h : v < 2 ^ 16) : word16 (store m b (2 * i : Nat) 2 v) b i = v := by
  unfold word16; rw [load_store]; exact Nat.mod_eq_of_lt h

theorem word16_congr {m m' : Mem} {b i : Nat} (h : ∀ o : Int, (2 * i : Nat) ≤ o → o < (2 * i : Nat) + (2 : Nat) → m' b o = m b o) :
    word16 m' b i = word16 m b i := load_congr fun o h1 h2 => h o h1 h2

theorem word_keep {m m' : Mem} {b i v : Nat} (h : ∀ o : Int, (4 * i : Nat) ≤ o → o < (4 * i : Nat) + 4 → m' b o = m b o)
    (e : word m b i = v) : word m' b i = v := (load_congr fun o h1 h2 => h o h1 h2).trans e

theorem word16_keep {m m' : Mem} {b i v : Nat}
    (h : ∀ o : Int, (2 * i : Nat) ≤ o → o < (2 * i : Nat) + 2 → m' b o = m b o) (e : word16 m b i = v) :
    word16 m' b i = v := (load_congr fun o h1 h2 => h o h1 h2).trans e

theorem word_lt' {m : Mem} {b i n : Nat} (h : word m b i = n) : n < 2 ^ 32 := h ▸ word_lt m b i

theorem signed_of_lt {v : Nat} (h : v < 2 ^ 63) : signed v = v := by unfold signed; rw [ite_eq_left h]

theorem store_flt (m : Mem) (b i : Nat) (op : String) (l : List Nat) :
    word (store m b (4 * i : Nat) 4 (flt op l)) b i = flt op l := word_store _ _ _ _ (flt_lt _ _)

theorem store_word (m m' : Mem) (b i b' i' : Nat) :
    word (store m b (4 * i : Nat) 4 (word m' b' i')) b i = word m' b' i' := word_store _ _ _ _ (word_lt _ _ _)

theorem store_word16 (m m' : Mem) (b i b' i' : Nat) :
    word16 (store m b (2 * i : Nat) 2 (word16 m' b' i')) b i = word16 m' b' i' := word16_store _ _ _ _ (word16_lt _ _ _)

theorem loadVec_words (m : Mem) (b i : Nat) :
    loadVec m b (16 * i : Nat) 4 4 = [word m b (4 * i), word m b (4 * i + 1), word m b (4 * i + 2), word m b (4 * i + 3)] := by
  simp only [loadVec, word]
  rw [show ((16 * i : Nat) : Int) = (4 * (4 * i) : Nat) by omega]
  rw [show ((4 * (4 * i) : Nat) : Int) + (4 : Nat) = (4 * (4 * i + 1) : Nat) by omega]
  rw [show ((4 * (4 * i + 1) : Nat) : Int) + (4 : Nat) = (4 * (4 * i + 2) : Nat) by omega]
  rw [show ((4 * (4 * i + 2) : Nat) : Int) + (4 : Nat) = (4 * (4 * i + 3) : Nat) by omega]

theorem storeVec_words (m : Mem) (b i x0 x1 x2 x3 : Nat) :
    storeVec m b (4 * i : Nat) 4 [x0, x1, x2, x3] =
      store (store (store (store m b (4 * i : Nat) 4 x0) b (4 * (i + 1) : Nat) 4 x1) b (4 * (i + 2) : Nat) 4 x2) b
        (4 * (i + 3) : Nat) 4 x3 := by
  simp only [storeVec]
  rw [show ((4 * i : Nat) : Int) + (4 : Nat) = (4 * (i + 1) : Nat) by omega]
  rw [show ((4 * (i + 1) : Nat) : Int) + (4 : Nat) = (4 * (i + 2) : Nat) by omega]
  rw [show ((4 * (i + 2) : Nat) : Int) + (4 : Nat) = (4 * (i + 3) : Nat) by omega]

/-- Turns `Goes` from the start of a block, whose code `hs` gives, into what has to hold. -/
macro "air" "[" hs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (refine Goes.code ?_; simp (config := { decide := false }) only [wp, wpTerm, Ins.value, Opd.eval, set,
    enter, lanewise, insertLane, Bin.Defined, Bin.result, Bin.exact, Bin.signedExact, Cmp.eval, SCmp.eval, List.foldl,
    List.find?, List.map, List.length, Option.map_some, Option.getD_some, Option.bind_some, reduceIte, Nat.reduceEqDiff,
    Nat.reducePow, Nat.reduceMul, Nat.reduceAdd, Nat.reduceLT, Nat.reduceLeDiff, decide_true, decide_false, true_and, and_true,
    List.set, List.nil_append, List.cons_append, List.getElem?_cons_zero, List.getElem?_cons_succ, List.zipWith, List.mapM_cons, List.mapM_nil,
    Option.bind_eq_bind, Option.pure_def, List.length_cons, List.length_nil,
    BEq.beq, $hs,*]))

/-- Removes wrapping that cannot happen, as far as `omega` can see that. -/
macro "tidy" "[" hs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| simp (disch := omega) only [signed_of_lt, wrap_of_lt, wrapSub_of_le, Nat.mod_eq_of_lt, Nat.mod_mod, Int.zero_add,
    scaled, scaled_add, Nat.add_zero, Nat.zero_add, load_word, load_word_zero, load_word16, word_store, word_store_ne, word16_store, store_flt, store_word, store_word16, $hs,*])

/-- Splits what `air` left and proves the accesses. `hs` unfolds the bytes a thread may touch. -/
macro "accesses" "[" hs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (repeat' apply And.intro) <;> first
    | trivial
    | omega
    | (intro o _ _; simp only [own, others, span, spanVec, true_and, ne_eq, not_true_eq_false, false_or, true_or,
        Nat.reduceEqDiff, not_false_eq_true, $hs,*]; done)
    | (intro o _ _; simp only [own, others, span, spanVec, true_and, ne_eq, not_true_eq_false, false_or, true_or,
        Nat.reduceEqDiff, not_false_eq_true, $hs,*]; omega)
    | skip)

end UzuAir

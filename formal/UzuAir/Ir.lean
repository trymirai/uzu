/-!
# AIR, the code Metal kernels compile to

The subset of AIR (LLVM for Apple GPUs) that the proved kernels use, and what one thread does with it. Kernels are not
written here by hand: `extract.py` copies them from the compiled `.metallib`, and refuses an instruction that is not
listed below.

An instruction whose behaviour LLVM leaves undefined has no step: an access outside a buffer or off its alignment, a
division by zero, a pointer used as a number. A thread without a step that is not finished has failed, so a proof that
threads finish also shows that none of this happens.
-/
namespace UzuAir

inductive Val where
  | int (v : Nat)
  /-- A byte offset in a buffer. -/
  | ptr (buf : Nat) (off : Int)
  | vec (l : List Nat)
  | undef
deriving Inhabited, Repr, DecidableEq

inductive Opd where
  | reg (r : Nat)
  | lit (v : Nat)
deriving Repr

inductive Bin where
  | add | sub | mul | udiv | urem | and | or | xor | shl | lshr | umin | umax | usubSat
deriving Repr

inductive Cmp where
  | eq | ne | ult | ule | ugt | uge
deriving Repr

/-- `w` is a width in bits, `n` a size in bytes, `d` the register written. -/
inductive Ins where
  | bin (d : Nat) (op : Bin) (w : Nat) (a b : Opd)
  /-- The same with the compiler's promise that the result needs at most `bits` bits: `w` for `nuw`, one less for
  `nuw nsw`. A broken promise is a failure, which is stricter than LLVM. -/
  | nowrap (d : Nat) (op : Bin) (bits : Nat) (a b : Opd)
  | cmp (d : Nat) (c : Cmp) (a b : Opd)
  | zext (d : Nat) (a : Opd)
  | trunc (d w : Nat) (a : Opd)
  | select (d : Nat) (c a b : Opd)
  | extract (d : Nat) (v : Opd) (i : Nat)
  /-- `p + i * n`, with `i` a signed 64-bit number. The compiler promises `inbounds`, so the sum does not wrap. -/
  | gep (d : Nat) (p : Opd) (n : Nat) (i : Opd)
  | load (d n : Nat) (p : Opd)
  | store (n : Nat) (v p : Opd)
  /-- `air.wg.barrier` with its memory flags: 0 orders the threads only, 1 also device memory. -/
  | barrier (flags : Nat)
deriving Repr

inductive Term where
  | br (t : Nat)
  | cond (c : Opd) (t f : Nat)
  | ret
deriving Repr

structure Block where
  /-- Register, and its value for each block control can come from. -/
  phis : List (Nat × List (Nat × Opd))
  body : List Ins
  term : Term
deriving Repr

/-- Blocks by label. -/
abbrev Fn := Nat → Block

/-! ## Memory -/

/-- Bytes by buffer and offset. -/
abbrev Mem := Nat → Int → BitVec 8

/-- Little-endian number in `n` bytes. -/
def load (m : Mem) (b : Nat) (o : Int) : Nat → Nat
  | 0 => 0
  | n + 1 => (m b o).toNat + 256 * load m b (o + 1) n

def store (m : Mem) (b : Nat) (o : Int) (n v : Nat) : Mem := fun b' o' =>
  if b' = b ∧ o ≤ o' ∧ o' < o + n then BitVec.ofNat 8 (v / 256 ^ (o' - o).toNat) else m b' o'

theorem load_congr {m m' : Mem} {b : Nat} {o : Int} {n : Nat}
    (h : ∀ o', o ≤ o' → o' < o + n → m b o' = m' b o') : load m b o n = load m' b o n := by
  induction n generalizing o with
  | zero => rfl
  | succ n ih =>
    simp only [load]
    rw [h o (by omega) (by omega), ih (fun o' h1 h2 => h o' (by omega) (by omega))]

theorem load_lt (m : Mem) (b : Nat) (o : Int) (n : Nat) : load m b o n < 256 ^ n := by
  induction n generalizing o with
  | zero => simp [load]
  | succ n ih => have := ih (o + 1); have := (m b o).isLt; simp only [load, Nat.pow_succ]; omega

theorem load_store (m : Mem) (b : Nat) (o : Int) (n v : Nat) : load (store m b o n v) b o n = v % 256 ^ n := by
  have key : ∀ k i, i + k = n → load (store m b o n v) b (o + i) k = v / 256 ^ i % 256 ^ k := by
    intro k
    induction k with
    | zero => intro i _; simp [load, Nat.mod_one]
    | succ k ih =>
      intro i hi
      have := ih (i + 1) (by omega)
      simp only [load]
      rw [show o + (i : Int) + 1 = o + ((i + 1 : Nat) : Int) by omega, this]
      have e : store m b o n v b (o + i) = BitVec.ofNat 8 (v / 256 ^ i) := by
        have c : b = b ∧ o ≤ o + (i : Int) ∧ o + (i : Int) < o + n := ⟨rfl, by omega, by omega⟩
        unfold store; rw [ite_eq_left c]; congr 3; omega
      rw [e, BitVec.toNat_ofNat, Nat.pow_succ 256 i, ← Nat.div_div_eq_div_mul, Nat.pow_succ 256 k,
        Nat.mul_comm (256 ^ k), Nat.mod_mul]
  simpa using key n 0 (by omega)

theorem load_store_ne {m : Mem} {b b' : Nat} {o o' : Int} {n n' v : Nat}
    (h : b' ≠ b ∨ o' + n' ≤ o ∨ o + n ≤ o') : load (store m b o n v) b' o' n' = load m b' o' n' := by
  apply load_congr
  intro x h1 h2
  simp only [store]
  rw [ite_eq_right (by omega)]

/-! ## One thread -/

structure Thread where
  regs : Nat → Val
  code : List Ins
  term : Term
  label : Nat

inductive State where
  | run (t : Thread)
  | done

def set (ρ : Nat → Val) (d : Nat) (v : Val) : Nat → Val := fun r => if r = d then v else ρ r

def Opd.eval (ρ : Nat → Val) : Opd → Val
  | .reg r => ρ r
  | .lit v => .int v

def Bin.eval (op : Bin) (w a b : Nat) : Option Nat :=
  match op with
  | .add => some ((a + b) % 2 ^ w)
  | .sub => some ((a + 2 ^ w - b) % 2 ^ w)
  | .mul => some (a * b % 2 ^ w)
  | .udiv => if b = 0 then none else some (a / b)
  | .urem => if b = 0 then none else some (a % b)
  | .and => some (a &&& b)
  | .or => some (a ||| b)
  | .xor => some (a ^^^ b)
  | .shl => if w ≤ b then none else some (a * 2 ^ b % 2 ^ w)
  | .lshr => if w ≤ b then none else some (a / 2 ^ b)
  | .umin => some (min a b)
  | .umax => some (max a b)
  | .usubSat => some (a - b)

/-- The result without wrapping, for the instructions that can carry the promise. -/
def Bin.exact (op : Bin) (a b : Nat) : Option Nat :=
  match op with
  | .add => some (a + b)
  | .mul => some (a * b)
  | .shl => some (a * 2 ^ b)
  | _ => none

def Cmp.eval (c : Cmp) (a b : Nat) : Bool :=
  match c with
  | .eq => a == b
  | .ne => a != b
  | .ult => decide (a < b)
  | .ule => decide (a ≤ b)
  | .ugt => decide (b < a)
  | .uge => decide (b ≤ a)

/-- A 64-bit number read as signed. -/
def signed (v : Nat) : Int := if v < 2 ^ 63 then v else v - 2 ^ 64

/-- What a pure instruction writes to its register. -/
def Ins.value (ρ : Nat → Val) : Ins → Option (Nat × Val)
  | .bin d op w a b => match a.eval ρ, b.eval ρ with
    | .int a, .int b => (op.eval w a b).map fun v => (d, .int v)
    | _, _ => none
  | .nowrap d op bits a b => match a.eval ρ, b.eval ρ with
    | .int a, .int b => (op.exact a b).bind fun v => if v < 2 ^ bits then some (d, .int v) else none
    | _, _ => none
  | .cmp d c a b => match a.eval ρ, b.eval ρ with
    | .int a, .int b => some (d, .int (c.eval a b).toNat)
    | _, _ => none
  | .zext d a => match a.eval ρ with
    | .int a => some (d, .int a)
    | _ => none
  | .trunc d w a => match a.eval ρ with
    | .int a => some (d, .int (a % 2 ^ w))
    | _ => none
  | .select d c a b => match c.eval ρ with
    | .int c => some (d, if c = 0 then b.eval ρ else a.eval ρ)
    | _ => none
  | .extract d v i => match v.eval ρ with
    | .vec l => l[i]?.map fun v => (d, .int v)
    | _ => none
  | .gep d p n i => match p.eval ρ, i.eval ρ with
    | .ptr b o, .int i => some (d, .ptr b (o + signed i * n))
    | _, _ => none
  | .load .. | .store .. | .barrier .. => none

/-- Entering `target` from `source`: all phis read the old registers. -/
def enter (f : Fn) (ρ : Nat → Val) (source target : Nat) : State :=
  let regs := (f target).phis.foldl (init := ρ) fun new (d, sources) =>
    set new d (((sources.find? (·.1 = source)).map (·.2.eval ρ)).getD .undef)
  .run { regs, code := (f target).body, term := (f target).term, label := target }

/-- `n` bytes at `o` are inside a buffer of `size` bytes and aligned. -/
def Fits (size : Nat) (o : Int) (n : Nat) : Prop := 0 ≤ o ∧ o + n ≤ size ∧ o % n = 0
instance : Decidable (Fits size o n) := inferInstanceAs (Decidable (_ ∧ _ ∧ _))

/-- One step of a thread. `size` gives the bytes of each buffer. A thread at a barrier has no step of its own. -/
def step (f : Fn) (size : Nat → Nat) (s : State) (m : Mem) : Option (State × Mem) :=
  match s with
  | .done => none
  | .run t => match t.code with
    | [] => match t.term with
      | .ret => some (.done, m)
      | .br b => some (enter f t.regs t.label b, m)
      | .cond c b b' => match c.eval t.regs with
        | .int v => some (enter f t.regs t.label (if v = 0 then b' else b), m)
        | _ => none
    | .barrier _ :: _ => none
    | .load d n p :: rest => match p.eval t.regs with
      | .ptr b o => if Fits (size b) o n then
          some (.run { t with regs := set t.regs d (.int (load m b o n)), code := rest }, m) else none
      | _ => none
    | .store n v p :: rest => match v.eval t.regs, p.eval t.regs with
      | .int v, .ptr b o => if Fits (size b) o n then some (.run { t with code := rest }, store m b o n v) else none
      | _, _ => none
    | i :: rest => (i.value t.regs).map fun (d, v) => (.run { t with regs := set t.regs d v, code := rest }, m)

/-- A set of bytes. -/
abbrev Bytes := Nat → Int → Prop

def span (b : Nat) (o : Int) (n : Nat) : Bytes := fun b' o' => b' = b ∧ o ≤ o' ∧ o' < o + n

/-- The bytes the next step reads. -/
def reads : State → Bytes
  | .run { regs, code := .load _ n p :: _, .. } => match p.eval regs with
    | .ptr b o => span b o n
    | _ => fun _ _ => False
  | _ => fun _ _ => False

/-- The bytes the next step writes. -/
def writes : State → Bytes
  | .run { regs, code := .store n _ p :: _, .. } => match p.eval regs with
    | .ptr b o => span b o n
    | _ => fun _ _ => False
  | _ => fun _ _ => False

/-- A step changes only the bytes in `writes`. -/
theorem step_frame {f : Fn} {size : Nat → Nat} {s s' : State} {m m' : Mem} (h : step f size s m = some (s', m'))
    {b : Nat} {o : Int} (hw : ¬ writes s b o) : m' b o = m b o := by
  unfold step at h
  split at h
  · simp at h
  · rename_i t
    obtain ⟨ρ, code, term, label⟩ := t
    simp only at h
    split at h
    · split at h
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [h.2]
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [h.2]
      · split at h
        · simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [h.2]
        · simp at h
    · simp at h
    · split at h
      · split at h
        · simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [h.2]
        · simp at h
      · simp at h
    · rename_i n v p rest
      split at h
      · rename_i vv b' o' hv hp
        split at h
        · simp only [Option.some.injEq, Prod.mk.injEq] at h
          simp only [writes, hp, span] at hw
          rw [← h.2]; simp only [store]; rw [ite_eq_right hw]
        · simp at h
      · simp at h
    · simp only [Option.map_eq_some_iff, Prod.mk.injEq] at h
      obtain ⟨_, _, _, h⟩ := h; rw [h]

/-- A step depends on memory only through `reads`, and writes the same bytes. -/
theorem step_local {f : Fn} {size : Nat → Nat} {s s' : State} {m m1 m' : Mem} (h : step f size s m = some (s', m1))
    (hr : ∀ b o, reads s b o → m' b o = m b o) :
    ∃ m1', step f size s m' = some (s', m1') ∧ ∀ b o, writes s b o → m1' b o = m1 b o := by
  unfold step at h ⊢
  split at h
  · simp at h
  · rename_i t
    obtain ⟨ρ, code, term, label⟩ := t
    simp only at h ⊢
    split at h
    · split at h
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact ⟨m', by simp [h.1], by simp [writes]⟩
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact ⟨m', by simp [h.1], by simp [writes]⟩
      · split at h
        · rename_i hc
          simp only [Option.some.injEq, Prod.mk.injEq] at h; exact ⟨m', by simp [h.1], by simp [writes]⟩
        · simp at h
    · simp at h
    · rename_i d n p rest
      split at h
      · rename_i b o hp
        split at h
        · rename_i hf
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          simp only [reads, hp, span] at hr
          have e := load_congr (m := m') (m' := m) (b := b) (o := o) (n := n) (fun o' h1 h2 => hr b o' ⟨rfl, h1, h2⟩)
          exact ⟨m', by simp [hf, e, h.1], by simp [writes]⟩
        · simp at h
      · simp at h
    · rename_i n v p rest
      split at h
      · rename_i vv b o hv hp
        split at h
        · rename_i hf
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          refine ⟨store m' b o n vv, by simp [hf, h.1], ?_⟩
          intro b' o' hw
          simp only [writes, hp, span] at hw
          rw [← h.2]; simp only [store]; rw [ite_eq_left hw, ite_eq_left hw]
        · simp at h
      · simp at h
    · rename_i i rest h1 h2 h3
      simp only [Option.map_eq_some_iff, Prod.mk.injEq] at h
      obtain ⟨⟨d, v⟩, e, h, _⟩ := h
      refine ⟨m', by simp [e, h], ?_⟩
      intro b o hw
      cases i <;> simp [writes] at hw
      exact absurd rfl (h3 _ _ _)

end UzuAir

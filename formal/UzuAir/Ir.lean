/-!
# AIR, the code Metal kernels compile to

The subset of AIR (LLVM for Apple GPUs) that the proved kernels use, and what one thread does with it. Kernels are not
written here by hand: `extract.py` copies them from the compiled `.metallib`, and refuses an instruction that is not
listed below.

An instruction whose behaviour LLVM leaves undefined has no step: an access outside a buffer or off its alignment, a
division by zero, a pointer used as a number. A thread without a step that is not finished has failed, so a proof that
threads finish also shows that none of this happens.

`extract.py` copies an instruction it has no notation for as `other`, which has no step either. So a proof can be about
a kernel that contains such instructions, but only for arguments with which no thread gets to them.

Numbers with a fraction are kept as the bits that stand for them. What an operation on them gives is `flt`, about which
proofs know nothing except that the same operands give the same result. So they say which operations are applied to
which operands and in which order, not how the result is rounded. The compiled code allows the GPU to reorder such
operations (`fast`); if it does, the result differs from the proved one by rounding.
-/
namespace UzuAir

inductive Val where
  | int (v : Nat)
  /-- A byte offset in a buffer. -/
  | ptr (buf : Nat) (off : Int)
  /-- Lanes from the first. Lanes that are not there have no value yet. -/
  | vec (l : List Nat)
  | undef
deriving Inhabited, Repr, DecidableEq

inductive Opd where
  | reg (r : Nat)
  | lit (v : Nat)
  | lanes (l : List Nat)
deriving Repr

inductive Bin where
  | add | sub | mul | udiv | urem | and | or | xor | shl | lshr | umin | umax | usubSat | smin | smax
  /-- With the promise that only zeros are shifted out. -/
  | lshrExact
deriving Repr

inductive Cmp where
  | eq | ne | ult | ule | ugt | uge
deriving Repr

inductive SCmp where
  | slt | sle | sgt | sge
deriving Repr

/-- `w` is a width in bits, `n` a size in bytes, `d` the register written. -/
inductive Ins where
  | bin (d : Nat) (op : Bin) (w : Nat) (a b : Opd)
  /-- The same with the compiler's promise that the result needs at most `bits` bits: `w` for `nuw`, one less for
  `nuw nsw`. A broken promise is a failure, which is stricter than LLVM. -/
  | nowrap (d : Nat) (op : Bin) (bits : Nat) (a b : Opd)
  /-- The same with the promise that the result also fits as a signed number of `w` bits (`nsw`). -/
  | signedNowrap (d : Nat) (op : Bin) (w : Nat) (a b : Opd)
  | cmp (d : Nat) (c : Cmp) (a b : Opd)
  /-- Compares numbers of `w` bits as signed. -/
  | scmp (d : Nat) (c : SCmp) (w : Nat) (a b : Opd)
  | mov (d : Nat) (a : Opd)
  | zext (d : Nat) (a : Opd)
  /-- From `w` to `w'` bits, keeping the sign. -/
  | sext (d w w' : Nat) (a : Opd)
  | trunc (d w : Nat) (a : Opd)
  | select (d : Nat) (c a b : Opd)
  | extract (d : Nat) (v : Opd) (i : Nat)
  /-- Lane `i` becomes `x`. Vectors are filled from the first lane. -/
  | insert (d : Nat) (v x : Opd) (i : Nat)
  /-- The listed lanes of `v`. -/
  | shuffle (d : Nat) (v : Opd) (lanes : List Nat)
  /-- An operation on numbers with a fraction, lane by lane. -/
  | float (d : Nat) (op : String) (args : List Opd)
  /-- A comparison of numbers with a fraction. -/
  | fcmp (d : Nat) (op : String) (a b : Opd)
  /-- `p + i * n`, with `i` a signed 64-bit number. The compiler promises `inbounds`, so the sum does not wrap. -/
  | gep (d : Nat) (p : Opd) (n : Nat) (i : Opd)
  | load (d n : Nat) (p : Opd)
  | store (n : Nat) (v p : Opd)
  /-- `k` lanes of `n` bytes at an address divisible by `align`. -/
  | loadVec (d n k align : Nat) (p : Opd)
  | storeVec (n k align : Nat) (v p : Opd)
  /-- `air.wg.barrier` with its memory flags: 0 orders the threads only, 1 also device memory. -/
  | barrier (flags : Nat)
  /-- Not modelled. -/
  | other (text : String)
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

def loadVec (m : Mem) (b : Nat) (o : Int) (n : Nat) : Nat → List Nat
  | 0 => []
  | k + 1 => load m b o n :: loadVec m b (o + n) n k

def storeVec (m : Mem) (b : Nat) (o : Int) (n : Nat) : List Nat → Mem
  | [] => m
  | v :: l => storeVec (store m b o n v) b (o + n) n l

theorem loadVec_congr {m m' : Mem} {b : Nat} {o : Int} {n k : Nat}
    (h : ∀ o', o ≤ o' → o' < o + n * k → m b o' = m' b o') : loadVec m b o n k = loadVec m' b o n k := by
  induction k generalizing o with
  | zero => rfl
  | succ k ih =>
    have e : (n : Int) * ((k + 1 : Nat) : Int) = n * k + n := by rw [Int.natCast_add, Int.mul_add]; simp
    have : (0 : Int) ≤ n * k := Int.mul_nonneg (by omega) (by omega)
    simp only [loadVec]
    rw [load_congr (fun o' h1 h2 => h o' h1 (by omega)), ih (fun o' h1 h2 => h o' (by omega) (by omega))]

theorem storeVec_out {m : Mem} {b b' : Nat} {o o' : Int} {n : Nat} {l : List Nat}
    (h : ¬ (b' = b ∧ o ≤ o' ∧ o' < o + n * l.length)) : storeVec m b o n l b' o' = m b' o' := by
  induction l generalizing m o with
  | nil => rfl
  | cons v l ih =>
    have e : (n : Int) * (((v :: l).length : Nat) : Int) = n * l.length + n := by
      rw [List.length_cons, Int.natCast_add, Int.mul_add]; simp
    have : (0 : Int) ≤ n * l.length := Int.mul_nonneg (by omega) (by omega)
    simp only [storeVec]
    rw [ih (by omega)]
    simp only [store]; rw [ite_eq_right (by omega)]

theorem storeVec_in {m m' : Mem} {b : Nat} {o o' : Int} {n : Nat} {l : List Nat}
    (h : o ≤ o' ∧ o' < o + n * l.length) : storeVec m b o n l b o' = storeVec m' b o n l b o' := by
  induction l generalizing m m' o with
  | nil => simp at h; omega
  | cons v l ih =>
    have e : (n : Int) * (((v :: l).length : Nat) : Int) = n * l.length + n := by
      rw [List.length_cons, Int.natCast_add, Int.mul_add]; simp
    simp only [storeVec]
    by_cases c : o + n ≤ o'
    · exact ih (by omega)
    · rw [storeVec_out (by omega), storeVec_out (by omega)]
      have c : b = b ∧ o ≤ o' ∧ o' < o + n := ⟨rfl, h.1, by omega⟩
      unfold store; rw [ite_eq_left c, ite_eq_left c]

/-! ## Numbers with a fraction -/

/-- Runs `op` with the numbers of this computer, for `AirCheck.lean`. Proofs do not see it. -/
def fltRun (op : String) (args : List Nat) : Nat :=
  let f (n : Nat) := Float32.ofBits n.toUInt32
  let out (x : Float32) := x.toBits.toNat
  match op, args with
  | "fadd.32", [a, b] => out (f a + f b)
  | "fsub.32", [a, b] => out (f a - f b)
  | "fmul.32", [a, b] => out (f a * f b)
  | "fdiv.32", [a, b] => out (f a / f b)
  | "fneg.32", [a] => out (-f a)
  | "convert.u.i32.32", [a] => out (Float32.ofNat a)
  | "convert.bf16.32", [a] => a * 65536
  | "convert.32.bf16", [a] =>
    let (q, r) := (a / 65536, a % 65536)
    if r > 32768 ∨ (r = 32768 ∧ q % 2 = 1) then q + 1 else q
  | "fcmp.olt.32", [a, b] => (f a < f b : Bool).toNat
  | "fcmp.ogt.32", [a, b] => (f b < f a : Bool).toNat
  | _, _ => dbgTrace s!"no {op}" fun _ => 0

@[implemented_by fltRun]
opaque fltBits (op : String) (args : List Nat) : Nat

def flt (op : String) (args : List Nat) : Nat := fltBits op args % 2 ^ 32

theorem flt_lt (op : String) (args : List Nat) : flt op args < 2 ^ 32 := Nat.mod_lt _ (by decide)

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
  | .lanes l => .vec l

/-- A number of `w` bits read as signed. -/
def toSigned (w v : Nat) : Int := if 2 * v < 2 ^ w then v else v - 2 ^ w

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
  | .lshrExact => if w ≤ b ∨ a % 2 ^ b ≠ 0 then none else some (a / 2 ^ b)
  | .umin => some (min a b)
  | .umax => some (max a b)
  | .usubSat => some (a - b)
  | .smin => some (if toSigned w a ≤ toSigned w b then a else b)
  | .smax => some (if toSigned w a ≤ toSigned w b then b else a)

/-- The result without wrapping, for the instructions that can carry the promise. -/
def Bin.exact (op : Bin) (a b : Nat) : Option Nat :=
  match op with
  | .add => some (a + b)
  | .mul => some (a * b)
  | .shl => some (a * 2 ^ b)
  | _ => none

/-- The result without wrapping, of operands read as signed. -/
def Bin.signedExact (op : Bin) (a b : Int) : Option Int :=
  match op with
  | .add => some (a + b)
  | .sub => some (a - b)
  | .mul => some (a * b)
  | _ => none

def SCmp.eval (c : SCmp) (a b : Int) : Bool :=
  match c with
  | .slt => decide (a < b)
  | .sle => decide (a ≤ b)
  | .sgt => decide (b < a)
  | .sge => decide (b ≤ a)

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

/-- `op` lane by lane. -/
def lanewise (op : String) : List Val → Option Val
  | [.int a] => some (.int (flt op [a]))
  | [.int a, .int b] => some (.int (flt op [a, b]))
  | [.int a, .int b, .int c] => some (.int (flt op [a, b, c]))
  | [.vec a] => some (.vec (a.map fun x => flt op [x]))
  | [.vec a, .vec b] => if a.length = b.length then some (.vec (a.zipWith (fun x y => flt op [x, y]) b)) else none
  | [.vec a, .vec b, .vec c] => if a.length = b.length ∧ b.length = c.length then
      some (.vec ((a.zip b).zipWith (fun x y => flt op [x.1, x.2, y]) c)) else none
  | _ => none

/-- Lane `i` of `l` becomes `x`. -/
def insertLane (l : List Nat) (i x : Nat) : Option (List Nat) :=
  if i < l.length then some (l.set i x) else if i = l.length then some (l ++ [x]) else none

/-- What a pure instruction writes to its register. -/
def Ins.value (ρ : Nat → Val) : Ins → Option (Nat × Val)
  | .bin d op w a b => match a.eval ρ, b.eval ρ with
    | .int a, .int b => (op.eval w a b).map fun v => (d, .int v)
    | _, _ => none
  | .nowrap d op bits a b => match a.eval ρ, b.eval ρ with
    | .int a, .int b => (op.exact a b).bind fun v => if v < 2 ^ bits then some (d, .int v) else none
    | _, _ => none
  | .signedNowrap d op w a b => match a.eval ρ, b.eval ρ with
    | .int a, .int b => (op.signedExact (toSigned w a) (toSigned w b)).bind fun v =>
      if -2 ^ (w - 1) ≤ v ∧ v < 2 ^ (w - 1) then some (d, .int (v % 2 ^ w).toNat) else none
    | _, _ => none
  | .scmp d c w a b => match a.eval ρ, b.eval ρ with
    | .int a, .int b => some (d, .int (c.eval (toSigned w a) (toSigned w b)).toNat)
    | _, _ => none
  | .mov d a => some (d, a.eval ρ)
  | .sext d w w' a => match a.eval ρ with
    | .int a => some (d, .int (toSigned w a % 2 ^ w').toNat)
    | _ => none
  | .insert d v x i => match v.eval ρ, x.eval ρ with
    | .vec l, .int x => (insertLane l i x).map fun l => (d, .vec l)
    | _, _ => none
  | .shuffle d v lanes => match v.eval ρ with
    | .vec l => (lanes.mapM fun i => l[i]?).map fun l => (d, .vec l)
    | _ => none
  | .float d op args => (lanewise op (args.map (·.eval ρ))).map fun v => (d, v)
  | .fcmp d op a b => match a.eval ρ, b.eval ρ with
    | .int a, .int b => some (d, .int (flt op [a, b] % 2))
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
  | .load .. | .store .. | .loadVec .. | .storeVec .. | .barrier .. | .other .. => none

/-- Entering `target` from `source`: all phis read the old registers. -/
def enter (f : Fn) (ρ : Nat → Val) (source target : Nat) : State :=
  let regs := (f target).phis.foldl (init := ρ) fun new (d, sources) =>
    set new d (((sources.find? (·.1 = source)).map (·.2.eval ρ)).getD .undef)
  .run { regs, code := (f target).body, term := (f target).term, label := target }

/-- `n` bytes at `o` are inside a buffer of `size` bytes and aligned. -/
def Fits (size : Nat) (o : Int) (n : Nat) : Prop := 0 ≤ o ∧ o + n ≤ size ∧ o % n = 0
instance : Decidable (Fits size o n) := inferInstanceAs (Decidable (_ ∧ _ ∧ _))

def FitsVec (size : Nat) (o : Int) (n k align : Nat) : Prop := 0 ≤ o ∧ o + n * k ≤ size ∧ o % align = 0
instance : Decidable (FitsVec size o n k align) := inferInstanceAs (Decidable (_ ∧ _ ∧ _))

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
    | .loadVec d n k align p :: rest => match p.eval t.regs with
      | .ptr b o => if FitsVec (size b) o n k align then
          some (.run { t with regs := set t.regs d (.vec (loadVec m b o n k)), code := rest }, m) else none
      | _ => none
    | .storeVec n k align v p :: rest => match v.eval t.regs, p.eval t.regs with
      | .vec l, .ptr b o => if l.length = k ∧ FitsVec (size b) o n k align then
          some (.run { t with code := rest }, storeVec m b o n l) else none
      | _, _ => none
    | i :: rest => (i.value t.regs).map fun (d, v) => (.run { t with regs := set t.regs d v, code := rest }, m)

/-- A set of bytes. -/
abbrev Bytes := Nat → Int → Prop

def span (b : Nat) (o : Int) (n : Nat) : Bytes := fun b' o' => b' = b ∧ o ≤ o' ∧ o' < o + n

def spanVec (b : Nat) (o : Int) (n k : Nat) : Bytes := fun b' o' => b' = b ∧ o ≤ o' ∧ o' < o + n * k

/-- The bytes the next step reads. -/
def reads : State → Bytes
  | .run { regs, code := .load _ n p :: _, .. } => match p.eval regs with
    | .ptr b o => span b o n
    | _ => fun _ _ => False
  | .run { regs, code := .loadVec _ n k _ p :: _, .. } => match p.eval regs with
    | .ptr b o => spanVec b o n k
    | _ => fun _ _ => False
  | _ => fun _ _ => False

/-- The bytes the next step writes. -/
def writes : State → Bytes
  | .run { regs, code := .store n _ p :: _, .. } => match p.eval regs with
    | .ptr b o => span b o n
    | _ => fun _ _ => False
  | .run { regs, code := .storeVec n k _ _ p :: _, .. } => match p.eval regs with
    | .ptr b o => spanVec b o n k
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
    · split at h
      · split at h
        · simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [h.2]
        · simp at h
      · simp at h
    · rename_i n k align v p rest
      split at h
      · rename_i l b' o' hv hp
        split at h
        · rename_i hf
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          simp only [writes, hp, spanVec] at hw
          rw [← h.2]; exact storeVec_out (by rw [hf.1]; exact hw)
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
    · rename_i d n k align p rest
      split at h
      · rename_i b o hp
        split at h
        · rename_i hf
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          simp only [reads, hp, spanVec] at hr
          have e := loadVec_congr (m := m') (m' := m) (b := b) (o := o) (n := n) (k := k)
            (fun o' h1 h2 => hr b o' ⟨rfl, h1, h2⟩)
          exact ⟨m', by simp [hf, e, h.1], by simp [writes]⟩
        · simp at h
      · simp at h
    · rename_i n k align v p rest
      split at h
      · rename_i l b o hv hp
        split at h
        · rename_i hf
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          refine ⟨storeVec m' b o n l, by simp [hf, h.1], ?_⟩
          intro b' o' hw
          simp only [writes, hp, spanVec] at hw
          obtain ⟨rfl, hw⟩ := hw
          rw [← h.2]; exact storeVec_in (by rw [hf.1]; exact hw)
        · simp at h
      · simp at h
    · rename_i i rest h1 h2 h3 h4 h5
      simp only [Option.map_eq_some_iff, Prod.mk.injEq] at h
      obtain ⟨⟨d, v⟩, e, h, _⟩ := h
      refine ⟨m', by simp [e, h], ?_⟩
      intro b o hw
      cases i <;> simp [writes] at hw
      · exact absurd rfl (h3 _ _ _)
      · exact absurd rfl (h5 _ _ _ _ _)

end UzuAir

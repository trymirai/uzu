import UzuAir.Footprint.Families
/-!
# The checker

`checkSite` takes a store and a certificate that `footprint.py` found, and answers whether the certificate proves that
the store stays inside its columns. `checkSite_sound` in `Sound.lean` says that a yes can be believed. Nothing here
searches: a wrong certificate only makes the answer no.

A certificate is a tree. Its branches split on the alternatives of a node or a condition. At a leaf, every `Step` adds
one linear inequality to the known ones, and the goal is a combination of these.
-/
namespace UzuAir.Footprint

/-! ## Combinations of inequalities -/

def addTerm (c : Int) (a : Nat) : List (Int × Nat) → List (Int × Nat)
  | [] => [(c, a)]
  | (d, b) :: l => if a.beq b then (c + d, b) :: l else if a.ble b then (c, a) :: (d, b) :: l else (d, b) :: addTerm c a l

def addScaled (k : Int) : List (Int × Nat) → List (Int × Nat) → List (Int × Nat)
  | [], acc => acc
  | (c, a) :: l, acc => addScaled k l (addTerm (k * c) a acc)

def nonneg : Int → Bool
  | .ofNat _ => true
  | .negSucc _ => false

def allNonneg : List (Int × Nat) → Bool
  | [] => true
  | (c, _) :: l => nonneg c && allNonneg l

/-- `scale * goal ≤ Σ factor * fact`; the facts are numbers in the list of known ones. -/
structure Comb where
  scale : Nat
  parts : List (Nat × Nat)
deriving Repr

def total (facts : List Lin) : List (Nat × Nat) → Option Lin
  | [] => some ⟨0, []⟩
  | (l, j) :: r =>
    match facts[j]?, total facts r with
    | some f, some t => some ⟨l * f.const + t.const, addScaled l f.terms t.terms⟩
    | _, _ => none

def Comb.proves (c : Comb) (facts : List Lin) (goal : Lin) : Bool :=
  match c.scale, total facts c.parts with
  | k + 1, some t =>
    nonneg (t.const + Int.negOfNat (k + 1) * goal.const) && allNonneg (addScaled (Int.negOfNat (k + 1)) goal.terms t.terms)
  | _, _ => false

def provesAll (facts : List Lin) : List Comb → List Lin → Bool
  | [], [] => true
  | c :: cs, g :: gs => c.proves facts g && provesAll facts cs gs
  | _, _ => false

/-! ## What a node says -/

/-- `a + c ≤ b` -/
def below (a b : Nat) (c : Int) : Lin := ⟨c, [(1, a), (-1, b)]⟩
/-- `x = a + c`, as two inequalities -/
def same (x a : Nat) (c : Int) : List Lin := [⟨-c, [(1, x), (-1, a)]⟩, ⟨c, [(-1, x), (1, a)]⟩]

def litOf (P : List Node) (i : Nat) : Option Nat :=
  match P[i]? with
  | some (.lit n) => some n
  | _ => none

/-- Nodes that are divisible by a number, because the engine promises it or a flag of it says so. -/
abbrev Divs := List (Nat × Nat)

/-- Whether `2 ^ t` divides node `i`. -/
def dvd (P : List Node) (D : Divs) : Nat → Nat → Nat → Bool
  | 0, _, _ => false
  | fuel + 1, i, t =>
    t.beq 0 || D.any (fun d => d.1.beq i && (d.2 % 2 ^ t).beq 0) ||
    match P[i]? with
    | some (.lit n) => (n % 2 ^ t).beq 0
    | some (.copy a) => dvd P D fuel a t
    | some (.bin (.ir .shl) w _ b) => match litOf P b with
      | some c => c.blt w && t.ble w && (t.ble c || (match P[i]? with
        | some (.bin _ _ a _) => dvd P D fuel a (t - c)
        | _ => false))
      | none => false
    | some (.bin (.ir .and) _ a b) => dvd P D fuel b t || dvd P D fuel a t
    | some (.bin (.ir .or) _ a b) => dvd P D fuel a t && dvd P D fuel b t
    | some (.bin (.ir .add) w a b) => t.ble w && dvd P D fuel a t && dvd P D fuel b t
    | some (.bin (.ir .mul) w a b) => t.ble w && (dvd P D fuel a t || dvd P D fuel b t)
    | some (.trunc _ w' a) => t.ble w' && dvd P D fuel a t
    | some (.stride a d w) => t.ble w && (d % 2 ^ t).beq 0 && dvd P D fuel a t
    | _ => false

/-- The bit `j` of node `i` comes from this bit of this node. -/
def origin (P : List Node) : Nat → Nat → Nat → Nat × Nat
  | 0, i, j => (i, j)
  | fuel + 1, i, j =>
    match P[i]? with
    | some (.copy a) => origin P fuel a j
    | some (.trunc _ _ a) => origin P fuel a j
    | some (.bin (.ir .and) _ a _) => origin P fuel a j
    | some (.bin (.ir .lshr) w a b) => match litOf P b with
      | some c => bif c.blt w then origin P fuel a (j + c) else (i, j)
      | none => (i, j)
    | _ => (i, j)

def isBin (P : List Node) (i : Nat) (op : Bin) (a b : Nat) : Bool :=
  match P[i]? with
  | some (.bin (.ir op') w a' b') => decide (op' = op) && w.beq 32 && a'.beq a && b'.beq b
  | _ => false

/-- The nodes by which the tail-biting decoder visits its panels in bands of two. With `panels` across and `columns`
down, group `(x, y)` has the number `panels * y + x`. `first` is the first panel of its band, `rest` the number inside
the band and `width` how many panels the band has; the panel is `first + rest % width`, the column `rest / width`. -/
structure Band where
  columns : Nat
  panels : Nat
  x : Nat
  y : Nat
  first : Nat
  rest : Nat
  width : Nat
  number : Nat
  before : Nat
  two : Nat
  left : Nat
  line : Nat
  half : Nat
  one : Nat
  double : Nat
deriving Repr

def Band.holds (b : Band) (P : List Node) : Bool :=
  isBin P b.rest .sub b.number b.before && isBin P b.width .umin b.two b.left && isBin P b.number .add b.line b.x &&
  isBin P b.line .mul b.panels b.y && isBin P b.before .mul b.first b.columns && isBin P b.first .shl b.half b.one &&
  isBin P b.half .udiv b.number b.double && isBin P b.double .shl b.columns b.one && isBin P b.left .sub b.panels b.first &&
  litOf P b.one == some 1 && litOf P b.two == some 2

inductive Rule where
  /-- the plain meaning of the node, if it does not wrap -/
  | main
  /-- the meaning with one wrap, or of a negative number -/
  | wrap
  /-- a second bound, where the node has one -/
  | other
  /-- at most `n`, because all alternatives are -/
  | max (n : Nat)
  /-- at most `n`, and a multiple of `2 ^ t` -/
  | mask (n t : Nat)
  /-- `a ||| b = a + b`, as `2 ^ t` divides one (the second one if `swap`) and the other is smaller -/
  | join (t : Nat) (swap : Bool)
  /-- the counter does not pass this node -/
  | until (u : Nat)
  /-- `a / b` is less than `c`, because `a` is less than node `q`, which is `c * b` -/
  | quot (q : Nat)
  /-- the panel or the column of a group stays inside the grid -/
  | band (b : Band)
deriving Repr

/-- An alternative is at most `n` because of a condition on its own path. -/
def capped (P : List Node) (n v : Nat) (cs : List (Nat × Bool)) : Bool :=
  cs.any fun g => g.2 && match P[g.1]? with
    | some (.cmp (.u .ult) _ a b) => a.beq v && (match litOf P b with
      | some c => c.ble (n + 1)
      | none => false)
    | _ => false

/-- What has to hold, and what follows from it. -/
def rule (P : List Node) (D : Divs) (i : Nat) (r : Rule) : Option (List Lin × List Lin) :=
  match P[i]?, r with
  | some (.lit n), .main => some ([], [atMost i n, atLeast i n])
  | some (.copy a), .main => some ([], same i a 0)
  | some (.sel _ a b), .max n => some ([atMost a n, atMost b n], [atMost i n])
  | some (.phi alts), .max n =>
    some ((alts.filter fun alt => !capped P n alt.2 alt.1).map fun alt => atMost alt.2 n, [atMost i n])
  | some (.count a d k w _), .main =>
    if a < k ∧ 0 < d ∧ (k - a) % d = 0 ∧ k < 2 ^ w then some ([], [atMost i (k - d : Nat)]) else none
  | some (.count a d k w stop), .until u =>
    if a = 0 ∧ d = 1 ∧ 0 < k ∧ k < 2 ^ w ∧ stop.contains u then some ([], [below i u 0]) else none
  | some (.trunc _ w' a), .main => some ([atMost a (2 ^ w' - 1 : Nat)], same i a 0)
  | some (.trunc _ w' _), .other => some ([], [atMost i (2 ^ w' - 1 : Nat)])
  | some (.trunc w w' a), .wrap =>
    if w' ≤ w then some ([atLeast a (2 ^ w - 2 ^ w' : Nat)], same i a (-(2 ^ w - 2 ^ w' : Nat))) else none
  | some (.sext w w' a), .main =>
    if 0 < w ∧ w ≤ w' then some ([atMost a (2 ^ (w - 1) - 1 : Nat)], same i a 0) else none
  | some (.sext w w' a), .wrap =>
    if 0 < w ∧ w ≤ w' then some ([atLeast a (2 ^ (w - 1) : Nat)], same i a (2 ^ w' - 2 ^ w : Nat)) else none
  | some (.bin (.ir .add) w a b), .main =>
    some ([⟨-(2 ^ w - 1 : Nat), [(1, a), (1, b)]⟩], [⟨0, [(1, i), (-1, a), (-1, b)]⟩, ⟨0, [(-1, i), (1, a), (1, b)]⟩])
  | some (.bin (.ir .sub) _ a b), .main =>
    some ([below b a 0], [⟨0, [(1, i), (-1, a), (1, b)]⟩, ⟨0, [(-1, i), (1, a), (-1, b)]⟩])
  | some (.bin (.ir .sub) w a b), .wrap =>
    some ([below a b 1],
      [⟨-(2 ^ w : Nat), [(1, i), (-1, a), (1, b)]⟩, ⟨(2 ^ w : Nat), [(-1, i), (1, a), (-1, b)]⟩])
  | some (.bin (.ir .mul) w a b), .main => match litOf P b with
    | some c => some ([⟨-(2 ^ w - 1 : Nat), [(c, a)]⟩], [⟨0, [(1, i), (-c, a)]⟩, ⟨0, [(-1, i), (c, a)]⟩])
    | none => none
  | some (.bin (.ir .mul) _ a _), .wrap => some ([atMost a 0], [atMost i 0])
  | some (.bin (.ir .mul) _ _ b), .other => some ([atMost b 0], [atMost i 0])
  | some (.bin (.ir .mul) _ a b), .max _ => some ([atMost b 1], [below i a 0])
  | some (.bin (.ir .shl) w a b), .main => match litOf P b with
    | some c => if c < w then some ([⟨-(2 ^ w - 1 : Nat), [((2 ^ c : Nat), a)]⟩],
        [⟨0, [(1, i), (-(2 ^ c : Nat), a)]⟩, ⟨0, [(-1, i), ((2 ^ c : Nat), a)]⟩]) else none
    | none => none
  | some (.bin (.ir .lshr) w a b), .main => match litOf P b with
    | some c => if c < w then some ([], [⟨0, [((2 ^ c : Nat), i), (-1, a)]⟩]) else none
    | none => none
  | some (.bin (.ir .lshr) w a b), .other => match litOf P b with
    | some c => if c < w then some ([], [⟨-(2 ^ c - 1 : Nat), [(1, a), (-(2 ^ c : Nat), i)]⟩]) else none
    | none => none
  | some (.bin op w a b), .wrap => match op, P[a]?, litOf P b with
    -- shifting left and back
    | .ir .lshr, some (.bin (.ir .shl) w' y b'), some c =>
      if w' = w ∧ b' = b ∧ c + 1 < w then some ([atMost y (2 ^ (w - 1 - c) - 1 : Nat)], same i y 0) else none
    | .ashr, some (.bin (.ir .shl) w' y b'), some c =>
      if w' = w ∧ b' = b ∧ c + 1 < w then some ([atMost y (2 ^ (w - 1 - c) - 1 : Nat)], same i y 0) else none
    | .ir .smin, _, _ =>
      if 0 < w then some ([atMost a (2 ^ (w - 1) - 1 : Nat), atLeast b (2 ^ (w - 1) : Nat)], same i b 0) else none
    | .ir .usubSat, _, _ => some ([atLeast i 1], [⟨0, [(1, i), (1, b), (-1, a)]⟩])
    | .ir .add, _, _ => some ([⟨(2 ^ w : Nat), [(-1, a), (-1, b)]⟩],
        [⟨(2 ^ w : Nat), [(1, i), (-1, a), (-1, b)]⟩, ⟨-(2 ^ w : Nat), [(-1, i), (1, a), (1, b)]⟩])
    | _, _, _ => none
  | some (.bin (.ir .and) _ a b), .main => some ([], [below i b 0, below i a 0])
  | some (.bin (.ir .and) _ a b), .other => match litOf P b with
    | some c => if c + 1 = 2 ^ (c + 1).log2 then some ([atMost a c], [below a i 0]) else none
    | none => none
  | some (.bin (.ir .and) _ a b), .mask n t => match litOf P b with
    | some c => if c % 2 ^ t = 0 then some ([atMost a n], [atMost i (n / 2 ^ t * 2 ^ t : Nat)]) else none
    | none => none
  | some (.bin (.ir .or) _ a b), .main => some ([], [⟨0, [(1, i), (-1, a), (-1, b)]⟩])
  | some (.bin (.ir .or) _ a b), .join t swap =>
    if dvd P D P.length (bif swap then b else a) t then
      some ([atMost (bif swap then a else b) (2 ^ t - 1 : Nat)], [⟨0, [(-1, i), (1, a), (1, b)]⟩])
    else none
  | some (.bin (.ir .umin) _ a b), .main => some ([], [below i a 0, below i b 0])
  | some (.bin (.ir .smin) w a b), .main =>
    if 0 < w then some ([atMost a (2 ^ (w - 1) - 1 : Nat), atMost b (2 ^ (w - 1) - 1 : Nat)], [below i a 0, below i b 0]) else none
  | some (.bin (.ir .usubSat) _ a _), .main => some ([], [below i a 0])
  | some (.bin .srem w a b), .main => match litOf P b with
    | some c => if 0 < c ∧ 0 < w ∧ c < 2 ^ (w - 1) then
        some ([atMost a (2 ^ (w - 1) - 1 : Nat)], [below i a 0, atMost i (c - 1 : Nat)]) else none
    | none => none
  | some (.bin .srem w a b), .mask _ t => match litOf P b with
    | some c => if 0 < c ∧ 0 < w ∧ c < 2 ^ (w - 1) ∧ c % 2 ^ t = 0 ∧ dvd P D P.length a t then
        some ([atMost a (2 ^ (w - 1) - 1 : Nat)], [atMost i (c - 2 ^ t : Nat)]) else none
    | none => none
  | some (.bin .sdiv w a b), .main => match litOf P b with
    | some c => if 0 < c ∧ 0 < w ∧ c < 2 ^ (w - 1) then
        some ([atMost a (2 ^ (w - 1) - 1 : Nat)], [below i a 0]) else none
    | none => none
  | some (.bin (.ir .urem) _ _ b), .main => match litOf P b with
    | some c => if 0 < c then some ([], [atMost i (c - 1 : Nat)]) else none
    | none => none
  | some (.bin (.ir .urem) _ _ b), .other => some ([atLeast b 1], [below i b 1])
  | some (.bin (.ir .urem) w a b), .band g =>
    if g.holds P && w.beq 32 && a.beq g.rest && b.beq g.width then
      some ([below g.x g.panels 1, below g.y g.columns 1, atMost g.columns (2 ^ 31 - 1 : Nat)],
        [⟨1, [(1, i), (1, g.first), (-1, g.panels)]⟩]) else none
  | some (.bin (.ir .udiv) w a b), .band g =>
    if g.holds P && w.beq 32 && a.beq g.rest && b.beq g.width then
      some ([below g.x g.panels 1, below g.y g.columns 1, atMost g.columns (2 ^ 31 - 1 : Nat)],
        [below i g.columns 1]) else none
  | some (.bin (.ir .udiv) _ a b), .quot q => match P[q]? with
    | some (.bin (.ir .mul) _ c b') => if b' = b then some ([below a q 1], [below i c 1]) else none
    | _ => none
  | some (.bin (.ir .udiv) _ a b), .main => some ([atLeast b 1], [below i a 0])
  | _, _ => none

/-! ## What a condition says -/

/-- The same condition on another node: through copies, comparisons with zero, and negations. -/
def norm (P : List Node) : Nat → Nat × Bool → Nat × Bool
  | 0, g => g
  | fuel + 1, (i, t) =>
    match P[i]? with
    | some (.copy a) => norm P fuel (a, t)
    | some (.cmp (.u .eq) _ a b) => (match litOf P b with
      | some 0 => norm P fuel (a, !t)
      | _ => (i, t))
    | some (.cmp (.u .ne) _ a b) => (match litOf P b with
      | some 0 => norm P fuel (a, t)
      | _ => (i, t))
    | some (.bin (.ir .xor) 1 a b) => (match litOf P b with
      | some 1 => norm P fuel (a, !t)
      | _ => (i, t))
    | _ => (i, t)

/-- One half of a conjunction that holds, or of a disjunction that does not. -/
def half (P : List Node) : List Bool → Nat × Bool → Nat × Bool
  | [], g => norm P P.length g
  | second :: path, g =>
    let g := norm P P.length g
    match P[g.1]?, g.2 with
    | some (.bin (.ir .and) 1 a b), true => half P path (bif second then b else a, true)
    | some (.bin (.ir .or) 1 a b), false => half P path (bif second then b else a, false)
    | _, _ => g

def follow (P : List Node) : Nat → Nat → Nat
  | 0, i => i
  | fuel + 1, i => match P[i]? with
    | some (.copy a) => follow P fuel a
    | _ => i

/-- An order between two nodes: is it strict, is it signed, the width, and the nodes. -/
def orderOf (P : List Node) (g : Nat × Bool) : Option (Bool × Bool × Nat × Nat × Nat) :=
  match P[g.1]? with
  | some (.cmp p w a b) => match p, g.2 with
    | .u .ult, true | .u .uge, false => some (true, false, w, a, b)
    | .u .ule, true | .u .ugt, false => some (false, false, w, a, b)
    | .u .ugt, true | .u .ule, false => some (true, false, w, b, a)
    | .u .uge, true | .u .ult, false => some (false, false, w, b, a)
    | .s .slt, true | .s .sge, false => some (true, true, w, a, b)
    | .s .sle, true | .s .sgt, false => some (false, true, w, a, b)
    | .s .sgt, true | .s .sle, false => some (true, true, w, b, a)
    | .s .sge, true | .s .slt, false => some (false, true, w, b, a)
    | _, _ => none
  | _ => none

inductive GuardRule where
  /-- an order, or whether a node is zero -/
  | plain
  /-- an order whose right side is a difference -/
  | diff
  /-- the right side would be negative, so the condition cannot hold -/
  | negative
  /-- two nodes are equal, or differ although `≤` holds -/
  | equal | differ (swap : Bool)
deriving Repr

def b2i (b : Bool) : Int := bif b then 1 else 0

def guardRule (P : List Node) (g : Nat × Bool) (r : GuardRule) : Option (List Lin × List Lin) :=
  match r with
  | .plain => match orderOf P g with
    | some (strict, signed, w, x, y) => some (bif signed && (0).blt w then
        [atMost x (2 ^ (w - 1) - 1 : Nat), atMost y (2 ^ (w - 1) - 1 : Nat)]
        else bif signed then [⟨1, []⟩] else [], [below x y (b2i strict)])
    | none => some ([], [bif g.2 then atLeast g.1 1 else atMost g.1 0])
  | .negative => match orderOf P g with
    | some (_, true, w, x, y) => if 0 < w then
        some ([atMost x (2 ^ (w - 1) - 1 : Nat), atLeast y (2 ^ (w - 1) : Nat)], [⟨1, []⟩]) else none
    | _ => none
  | .diff => match orderOf P g with
    | some (strict, signed, w, x, y) => match P[follow P P.length y]? with
      | some (.bin (.ir .sub) w' a b) => if signed ∧ 0 < w ∧ w' = w then
          some ([atMost x (2 ^ (w - 1) - 1 : Nat), atMost a (2 ^ (w - 1) - 1 : Nat), atMost b (2 ^ (w - 1) - 1 : Nat)],
            [⟨b2i strict, [(1, x), (1, b), (-1, a)]⟩]) else none
      | some (.bin (.ir .usubSat) _ a b) => if strict ∧ (signed = false ∨ 0 < w) then
          some (if signed then [atMost x (2 ^ (w - 1) - 1 : Nat), atMost y (2 ^ (w - 1) - 1 : Nat)] else [],
            [⟨1, [(1, x), (1, b), (-1, a)]⟩]) else none
      | _ => none
    | none => none
  | .equal => match P[g.1]?, g.2 with
    | some (.cmp (.u .eq) _ a b), true | some (.cmp (.u .ne) _ a b), false => some ([], same a b 0)
    | _, _ => none
  | .differ swap => match P[g.1]?, g.2 with
    | some (.cmp (.u .eq) _ a b), false | some (.cmp (.u .ne) _ a b), true =>
      some ([bif swap then below b a 0 else below a b 0], [bif swap then below b a 1 else below a b 1])
    | _, _ => none

/-! ## Certificates -/

/-- What is known: a condition on a node, or an inequality from a split on a difference. -/
inductive Known where
  | guard (g : Nat × Bool)
  | fact (f : Lin)
deriving Repr

inductive Step where
  | hyp (j : Nat)
  | rule (i : Nat) (r : Rule) (c : Nat) (sides : List Comb)
  | guard (j : Nat) (path : List Bool) (r : GuardRule) (c : Nat) (sides : List Comb)
  | known (j : Nat)
  /-- a flag of the engine: the size is a multiple of the tile -/
  | flag (j : Nat) (path : List Bool) (a : Nat)
  /-- all terms of fact `j` are multiples of `2 ^ t`, so the constant can be rounded up to `c` -/
  | round (j t : Nat) (c : Int)
  | cut (f : Lin) (by' : Comb)
deriving Repr

inductive Tree where
  | leaf (steps : List Step) (ends : List Comb)
  | absurd (steps : List Step) (ends : Comb)
  /-- one subtree for each alternative of node `i` -/
  | split (i : Nat) (subs : List Tree)
  /-- node `i` is `a - b`: either `b ≤ a` or `a < b` -/
  | sign (i : Nat) (le gt : Tree)
  /-- condition `j` is a disjunction -/
  | either (j : Nat) (fst snd : Tree)
deriving Repr

/-- `|k|`'s number of trailing zeros, at most `t`. -/
def twos : Nat → Nat → Nat
  | 0, _ => 0
  | t + 1, k => if (k % 2).beq 0 then twos t (k / 2) + 1 else 0

def dvdTerms (P : List Node) (D : Divs) (t : Nat) : List (Int × Nat) → Bool
  | [] => true
  | (k, a) :: l => dvd P D P.length a (t - twos t k.natAbs) && dvdTerms P D t l

def addNth (facts : List Lin) (concl : List Lin) (c : Nat) : Option (List Lin) :=
  match concl[c]? with
  | some f => some (facts ++ [f])
  | none => none

def runStep (P : List Node) (K : List Known) (e : Setup) (D : Divs) (facts : List Lin) : Step → Option (Divs × List Lin)
  | .hyp j => match e.hyps[j]? with
    | some f => some (D, facts ++ [f])
    | none => none
  | .rule i r c sides => match rule P D i r with
    | some (need, concl) => if provesAll facts sides need then (addNth facts concl c).map (D, ·) else none
    | none => none
  | .guard j path r c sides => match K[j]? with
    | some (.guard g) => match guardRule P (half P path g) r with
      | some (need, concl) => if provesAll facts sides need then (addNth facts concl c).map (D, ·) else none
      | none => none
    | _ => none
  | .known j => match K[j]? with
    | some (.fact f) => some (D, facts ++ [f])
    | _ => none
  | .flag j path a => match K[j]?, e.aligns[a]? with
    | some (.guard g), some al =>
      let g := half P path g
      match P[g.1]?, g.2 with
      | some (.bin (.ir .and) _ x m), true => match litOf P m with
        | some m => if m = 2 ^ m.log2 ∧ origin P P.length x m.log2 = (al.flag, al.bit) then
            some ((al.size, al.tile) :: D, facts) else none
        | none => none
      | _, _ => none
    | _, _ => none
  | .round j t c => match facts[j]? with
    | some f => if c % (2 ^ t : Nat) = 0 ∧ c - f.const < (2 ^ t : Nat) ∧ dvdTerms P D t f.terms then
        some (D, facts ++ [⟨c, f.terms⟩]) else none
    | none => none
  | .cut f c => if c.proves facts f then some (D, facts ++ [f]) else none

def runSteps (P : List Node) (K : List Known) (e : Setup) : List Step → Divs → List Lin → Option (Divs × List Lin)
  | [], D, facts => some (D, facts)
  | s :: l, D, facts => match runStep P K e D facts s with
    | some (D, facts) => runSteps P K e l D facts
    | none => none

/-- What a leaf has to show: inequalities, and nodes divisible by a power of two. -/
structure Goal where
  facts : List Lin
  divs : List (Nat × Nat)
deriving Repr

def splitNode (P : List Node) (i : Nat) : Option (List (List (Nat × Bool) × Nat)) :=
  match P[i]? with
  | some (.phi alts) => some alts
  | some (.sel c a b) => some [([(c, true)], a), ([(c, false)], b)]
  | _ => none

mutual
def checkTree (e : Setup) (goal : Goal) (P : List Node) (K : List Known) : Tree → Bool
  | .leaf steps ends => match runSteps P K e steps e.mults [] with
    | some (D, facts) => provesAll facts ends goal.facts && goal.divs.all fun d => dvd P D P.length d.1 d.2
    | none => false
  | .absurd steps c => match runSteps P K e steps e.mults [] with
    | some (_, facts) => c.proves facts ⟨1, []⟩
    | none => false
  | .split i subs => match splitNode P i with
    | some alts => checkAlts e goal P K i alts subs
    | none => false
  | .sign i t u => match P[i]? with
    | some (.bin (.ir .sub) _ a b) =>
      checkTree e goal P (K ++ [.fact (below b a 0)]) t && checkTree e goal P (K ++ [.fact (below a b 1)]) u
    | _ => false
  | .either j t u => match K[j]? with
    | some (.guard g) =>
      let g := norm P P.length g
      match P[g.1]?, g.2 with
      | some (.bin (.ir .or) 1 a b), true =>
        checkTree e goal P (K ++ [.guard (a, true)]) t && checkTree e goal P (K ++ [.guard (b, true)]) u
      | some (.bin (.ir .and) 1 a b), false =>
        checkTree e goal P (K ++ [.guard (a, false)]) t && checkTree e goal P (K ++ [.guard (b, false)]) u
      | _, _ => false
    | _ => false
def checkAlts (e : Setup) (goal : Goal) (P : List Node) (K : List Known) (i : Nat) :
    List (List (Nat × Bool) × Nat) → List Tree → Bool
  | [], [] => true
  | alt :: alts, t :: ts =>
    checkTree e goal (P.set i (.copy alt.2)) (K ++ alt.1.map .guard) t && checkAlts e goal P K i alts ts
  | _, _ => false
end

/-! ## The address -/

/-- The parts of an address: nodes and a number that are multiplied by the distance between rows, and nodes that are not.
An `or` that puts two parts together also needs `2 ^ t` to divide the first node of a join and the second to be smaller. -/
structure Parts where
  rows : List Nat
  fixed : Nat
  cols : List Nat
  joins : List (Nat × Nat × Nat)
deriving Repr

def Parts.add (p q : Parts) : Parts := ⟨p.rows ++ q.rows, p.fixed + q.fixed, p.cols ++ q.cols, p.joins ++ q.joins⟩

def Parts.col (i : Nat) : Parts := ⟨[], 0, [i], []⟩
def Parts.row (i : Nat) : Parts := ⟨[i], 0, [], []⟩

/-- `joins` gives the power of two for each `or` that puts parts together, and whether it divides the second one. -/
def parts (P : List Node) (joins : List (Nat × Nat × Bool)) : Nat → Nat → Parts
  | 0, i => .col i
  | fuel + 1, i =>
    match P[i]? with
    | some (.copy a) => parts P joins fuel a
    | some (.bin (.ir .add) w a b) =>
      if 32 ≤ w then (parts P joins fuel a).add (parts P joins fuel b) else .col i
    | some (.bin (.ir .mul) w a b) =>
      if 32 ≤ w then (if a = 2 then .row b else if b = 2 then .row a else .col i) else .col i
    | some (.bin (.ir .shl) w a b) => match litOf P b with
      | some c => if 32 ≤ w ∧ a = 2 ∧ c < w then ⟨[], 2 ^ c, [], []⟩ else .col i
      | none => .col i
    | some (.sext w w' a) => if 32 ≤ w ∧ w ≤ w' then parts P joins fuel a else .col i
    | some (.bin (.ir .or) _ a b) => match joins.find? (·.1 == i) with
      | some (_, t, swap) => ((parts P joins fuel a).add (parts P joins fuel b)).add
          ⟨[], 0, [], [(bif swap then b else a, bif swap then a else b, t)]⟩
      | none => .col i
    | _ => .col i

def addrParts (P : List Node) (joins : List (Nat × Nat × Bool)) : List Nat → Parts
  | [] => ⟨[], 0, [], []⟩
  | a :: l => (parts P joins P.length a).add (addrParts P joins l)

structure Certificate where
  joins : List (Nat × Nat × Bool)
  row : Tree
  col : Tree
  join : Tree
deriving Repr

def ones (l : List Nat) : List (Int × Nat) := l.map fun a => (1, a)

def checkSite (s : Site) (e : Setup) (c : Certificate) : Bool :=
  let p := addrParts s.nodes c.joins s.addr
  let K := s.guards.map Known.guard
  (1).ble s.count && checkTree e ⟨[⟨(1 + p.fixed : Nat), ones p.rows ++ [(-1, 0)]⟩], []⟩ s.nodes K c.row &&
  checkTree e ⟨[⟨s.count, ones p.cols ++ [(-1, 1)]⟩], []⟩ s.nodes K c.col &&
  (p.joins.isEmpty || checkTree e ⟨p.joins.map fun j => atMost j.2.1 (2 ^ j.2.2 - 1 : Nat),
    p.joins.map fun j => (j.1, j.2.2)⟩ s.nodes K c.join)

/-- A store, how the engine uses the kernel, and why the store stays inside its columns. -/
structure Entry where
  family : Family
  site : Site
  cert : Certificate
deriving Repr

def checkAll : List Entry → Bool
  | [] => true
  | e :: l => checkSite e.site e.family.setup e.cert && checkAll l

end UzuAir.Footprint

import UzuAir.Ir
/-!
# Where a compiled kernel writes

`footprint.py` takes every store to the output of a compiled kernel and writes down, as a list of `Node`s, how its
address is computed and which comparisons have to hold for the store to happen. Whatever it does not know becomes `any`.
This file says what such a list means; `Check.lean` decides whether the store stays inside its own columns.

A node is a number of some width. Widening a number without sign does not change it, so it has no node of its own.
-/
namespace UzuAir.Footprint

deriving instance DecidableEq for Bin

inductive Op where
  | ir (op : Bin) | ashr | sdiv | srem
deriving Repr

inductive Pred where
  | u (c : Cmp) | s (c : SCmp)
deriving Repr

inductive Node where
  /-- a parameter, or a value we know nothing about -/
  | any
  | lit (n : Nat)
  | bin (op : Op) (w a b : Nat)
  | cmp (p : Pred) (w a b : Nat)
  | sel (c a b : Nat)
  | trunc (w w' a : Nat)
  | sext (w w' a : Nat)
  /-- the value depends on the path: one of the alternatives, each with the conditions of its path -/
  | phi (alts : List (List (Nat × Bool) × Nat))
  /-- a loop counter that starts at `a`, grows by `d`, and leaves the loop when it would become `k`. The loop is also
  left when the counter equals one of `until`, whose values do not change in the loop. -/
  | count (a d k w : Nat) (stop : List Nat)
  /-- a loop counter that starts at node `a` and grows by `d`, kept to `w` bits -/
  | stride (a d w : Nat)
  /-- the same value as another node -/
  | copy (a : Nat)
deriving Repr

def toBits (w : Nat) (z : Int) : Nat := (z % 2 ^ w).toNat

def Op.eval (op : Op) (w a b : Nat) : Option Nat :=
  match op with
  | .ir op => op.eval w a b
  | .ashr => if w ≤ b then none else some (toBits w (toSigned w a / 2 ^ b))
  | .sdiv => if b = 0 then none else some (toBits w ((toSigned w a).tdiv (toSigned w b)))
  | .srem => if b = 0 then none else some (toBits w ((toSigned w a).tmod (toSigned w b)))

def Pred.eval (p : Pred) (w a b : Nat) : Bool :=
  match p with
  | .u c => c.eval a b
  | .s c => c.eval (toSigned w a) (toSigned w b)

/-- A condition is a node and whether it is nonzero. -/
def Truth (v : Nat → Nat) (g : Nat × Bool) : Prop := (v g.1 ≠ 0) ↔ g.2 = true

/-- What a node says about its value `x`, when the other nodes have the values `v`. An operation without a result, such
as a division by zero, says nothing. -/
def Node.Holds (v : Nat → Nat) (x : Nat) : Node → Prop
  | .any => True
  | .lit n => x = n
  | .bin op w a b => v a < 2 ^ w ∧ v b < 2 ^ w ∧ ∀ y, op.eval w (v a) (v b) = some y → x = y
  | .cmp p w a b => v a < 2 ^ w ∧ v b < 2 ^ w ∧ x = (p.eval w (v a) (v b)).toNat
  | .sel c a b => x = if v c ≠ 0 then v a else v b
  | .trunc w w' a => v a < 2 ^ w ∧ x = v a % 2 ^ w'
  | .sext w w' a => v a < 2 ^ w ∧ x = toBits w' (toSigned w (v a))
  | .phi alts => ∃ alt ∈ alts, (∀ g ∈ alt.1, Truth v g) ∧ x = v alt.2
  | .count a d k w stop => ∃ j, x = (a + j * d) % 2 ^ w ∧ (∀ i < j, (a + (i + 1) * d) % 2 ^ w ≠ k) ∧
      ∀ u ∈ stop, ∀ i < j, (a + i * d) % 2 ^ w ≠ v u
  | .stride a d w => x = v a ∨ ∃ j, x = (v a + j * d) % 2 ^ w
  | .copy a => x = v a

/-- A bit of a flag word that the engine sets only when a size is a multiple of a tile size. -/
structure Align where
  flag : Nat
  bit : Nat
  size : Nat
  tile : Nat
deriving Repr

/-- `const + Σ coefficient * node`, read as `≤ 0`. -/
structure Lin where
  const : Int
  terms : List (Int × Nat)
deriving Repr, DecidableEq

def sumTerms (v : Nat → Nat) : List (Int × Nat) → Int
  | [] => 0
  | t :: l => t.1 * v t.2 + sumTerms v l

def Lin.eval (v : Nat → Nat) (f : Lin) : Int := f.const + sumTerms v f.terms

def sum (v : Nat → Nat) : List Nat → Nat
  | [] => 0
  | a :: l => v a + sum v l

/-- A store to the output: how the address comes about, when the store happens, and how many elements it writes.
Nodes 0, 1 and 2 are the rows, the columns and the distance between rows of the output. -/
structure Site where
  nodes : List Node
  guards : List (Nat × Bool)
  /-- the index of the first written element is the sum of these nodes -/
  addr : List Nat
  count : Nat
deriving Repr

/-- What the engine promises about the parameters. -/
structure Setup where
  hyps : List Lin
  aligns : List Align
  /-- nodes that are multiples of a number -/
  mults : List (Nat × Nat)
deriving Repr

def NodesHold (v : Nat → Nat) (P : List Node) : Prop := ∀ i (n : Node), P[i]? = some n → n.Holds v (v i)

/-- `v` is a run of the kernel that reaches the store. -/
structure Site.Runs (s : Site) (e : Setup) (v : Nat → Nat) : Prop where
  nodes : NodesHold v s.nodes
  guards : ∀ g ∈ s.guards, Truth v g
  hyps : ∀ f ∈ e.hyps, f.eval v ≤ 0
  aligns : ∀ a ∈ e.aligns, (v a.flag).testBit a.bit = true → a.tile ∣ v a.size
  mults : ∀ m ∈ e.mults, m.2 ∣ v m.1

/-- The store writes `count` elements next to each other in one row, all of them inside the columns. -/
def Site.Inside (s : Site) (v : Nat → Nat) : Prop :=
  ∃ row col, row < v 0 ∧ col + s.count ≤ v 1 ∧ sum v s.addr = row * v 2 + col

end UzuAir.Footprint

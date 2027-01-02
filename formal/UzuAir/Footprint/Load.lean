import Lean.Elab.Command
import UzuAir.Footprint.Sound
/-!
# Reading certificates

`footprint.py` writes stores and certificates as words: a number or a name for every constructor and field, and the
length before every list. `entries name "…"` turns such a text into a list of `Entry` and lets the kernel of Lean
compute `checkAll` on it. Nothing here is trusted: the theorem speaks of the list, not of the text.
-/
open Lean Elab Command

namespace UzuAir.Footprint.Load

/-! ## From words to values -/

abbrev Read := StateT (List String) (Except String)

def word : Read String := fun
  | [] => throw "the text ends too early"
  | w :: l => pure (w, l)

def nat : Read Nat := do
  let w ← word
  match w.toNat? with
  | some n => pure n
  | none => throw s!"{w} is not a number"

def int : Read Int := do
  let w ← word
  match w.toInt? with
  | some n => pure n
  | none => throw s!"{w} is not a number"

def bool : Read Bool := return (← nat) != 0

def list (item : Read α) : Read (List α) := do
  let n ← nat
  let mut l := []
  for _ in [0:n] do l := (← item) :: l
  return l.reverse

def cond : Read (Nat × Bool) := return (← nat, ← bool)

def node : Read Node := do
  let bin op := return Node.bin op (← nat) (← nat) (← nat)
  let cmp p := return Node.cmp p (← nat) (← nat) (← nat)
  match ← word with
  | "any" => return .any
  | "lit" => return .lit (← nat)
  | "sel" => return .sel (← nat) (← nat) (← nat)
  | "trunc" => return .trunc (← nat) (← nat) (← nat)
  | "sext" => return .sext (← nat) (← nat) (← nat)
  | "phi" => return .phi (← list (return (← list cond, ← nat)))
  | "count" => return .count (← nat) (← nat) (← nat) (← nat) (← list nat)
  | "stride" => return .stride (← nat) (← nat) (← nat)
  | "copy" => return .copy (← nat)
  | "add" => bin (.ir .add) | "sub" => bin (.ir .sub) | "mul" => bin (.ir .mul) | "shl" => bin (.ir .shl)
  | "lshr" => bin (.ir .lshr) | "and" => bin (.ir .and) | "or" => bin (.ir .or) | "xor" => bin (.ir .xor)
  | "udiv" => bin (.ir .udiv) | "urem" => bin (.ir .urem) | "umin" => bin (.ir .umin) | "smin" => bin (.ir .smin)
  | "usubSat" => bin (.ir .usubSat) | "ashr" => bin .ashr | "sdiv" => bin .sdiv | "srem" => bin .srem
  | "eq" => cmp (.u .eq) | "ne" => cmp (.u .ne) | "ult" => cmp (.u .ult) | "ule" => cmp (.u .ule)
  | "ugt" => cmp (.u .ugt) | "uge" => cmp (.u .uge) | "slt" => cmp (.s .slt) | "sle" => cmp (.s .sle)
  | "sgt" => cmp (.s .sgt) | "sge" => cmp (.s .sge)
  | w => throw s!"unknown node {w}"

def site : Read Site := return ⟨← list node, ← list cond, ← list nat, ← nat⟩

def rule : Read Rule := do
  match ← word with
  | "main" => return .main
  | "wrap" => return .wrap
  | "other" => return .other
  | "max" => return .max (← nat)
  | "mask" => return .mask (← nat) (← nat)
  | "join" => return .join (← nat) (← bool)
  | "until" => return .until (← nat)
  | "quot" => return .quot (← nat)
  | "band" => return .band ⟨← nat, ← nat, ← nat, ← nat, ← nat, ← nat, ← nat, ← nat, ← nat, ← nat, ← nat, ← nat, ← nat, ← nat,
      ← nat⟩
  | w => throw s!"unknown rule {w}"

def guardRule : Read GuardRule := do
  match ← word with
  | "plain" => return .plain
  | "diff" => return .diff
  | "negative" => return .negative
  | "equal" => return .equal
  | "differ" => return .differ (← bool)
  | w => throw s!"unknown rule for a condition {w}"

def comb : Read Comb := return ⟨← nat, ← list (return (← nat, ← nat))⟩

def step : Read Step := do
  match ← word with
  | "h" => return .hyp (← nat)
  | "r" => return .rule (← nat) (← rule) (← nat) (← list comb)
  | "g" => return .guard (← nat) (← list bool) (← guardRule) (← nat) (← list comb)
  | "k" => return .known (← nat)
  | "f" => return .flag (← nat) (← list bool) (← nat)
  | "u" => return .round (← nat) (← nat) (← int)
  | "c" => return .cut ⟨← int, ← list (return (← int, ← nat))⟩ (← comb)
  | w => throw s!"unknown step {w}"

partial def tree : Read Tree := do
  match ← word with
  | "leaf" => return .leaf (← list step) (← list comb)
  | "absurd" => return .absurd (← list step) (← comb)
  | "split" => return .split (← nat) (← list tree)
  | "sign" => return .sign (← nat) (← tree) (← tree)
  | "either" => return .either (← nat) (← tree) (← tree)
  | w => throw s!"unknown tree {w}"

def layout : Read Layout := do
  match ← word with
  | "plain" => return .plain
  | "tiled" => return .tiled
  | "interleaved" => return .interleaved
  | "gathered" => return .gathered
  | w => throw s!"unknown layout {w}"

def family : Read Family := do
  match ← word with
  | "gemm" => return .gemm (← nat) (← nat) (← nat) (← nat) (← nat) (← bool)
  | "gemv" => return .gemv (← nat) (← nat) (← nat) (← bool) (← layout)
  | "gemvTiled" => return .gemvTiled
  | "decode" => return .decode (← bool) (← bool)
  | "tailBiting" => return .tailBiting (← nat) (← bool)
  | "trellisReduce" => return .trellisReduce
  | "rotation" => return .rotation
  | w => throw s!"unknown family {w}"

def certificate : Read Certificate := return ⟨← list (return (← nat, ← nat, ← bool)), ← tree, ← tree, ← tree⟩

def entry : Read Entry := return ⟨← family, ← site, ← certificate⟩

/-! ## From values to terms

Numbers become bare literals, which the kernel computes with directly. -/

section
local instance (priority := high) : ToExpr Nat := ⟨mkRawNatLit, mkConst ``Nat⟩
local instance (priority := high) : ToExpr Int where
  toExpr
    | .ofNat n => mkApp (mkConst ``Int.ofNat) (mkRawNatLit n)
    | .negSucc n => mkApp (mkConst ``Int.negSucc) (mkRawNatLit n)
  toTypeExpr := mkConst ``Int

deriving instance ToExpr for Bin, Cmp, SCmp, Op, Pred, Node, Site, Layout, Family, Band, Rule, GuardRule, Lin, Comb, Step, Tree,
  Certificate, Entry
end

/-- `entries name "…"` defines the list `name` and proves `name.checked : checkAll name = true`. -/
elab "entries " name:ident text:str : command => do
  let words := (text.getString.splitToList fun c => c == ' ' || c == '\n').filter (· ≠ "")
  let read := do
    let l ← list entry
    unless (← get).isEmpty do throw "words after the last entry"
    return l
  match read.run' words with
  | .error e => throwErrorAt text e
  | .ok l =>
    let full := (← getCurrNamespace) ++ name.getId
    liftCoreM do
      let type := mkApp (mkConst ``List [0]) (mkConst ``Entry)
      addDecl <| .defnDecl
        { name := full, levelParams := [], type, value := toExpr l, hints := .abbrev, safety := .safe }
      let yes := mkConst ``Bool.true
      addDecl <| .thmDecl
        { name := full ++ `checked, levelParams := [],
          type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (mkApp (mkConst ``checkAll) (mkConst full)) yes
          value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) yes }

end UzuAir.Footprint.Load

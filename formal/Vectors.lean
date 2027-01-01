import UzuSpec

/-!
Prints golden vectors computed by the *proved* definitions. The `*_matches_formal_model` tests in
`crates/uzu-engine/unit` run the engine's own functions on the same inputs, which ties the
Lean model to the code. Regenerate with `lake exe vectors > vectors.txt`.
-/
open UzuSpec

def join (l : List Nat) : String := " ".intercalate (l.map toString)

/-- Deterministic pseudo-random stream. -/
def next (s : Nat) : Nat := (s * 6364136223846793005 + 1442695040888963407) % 2 ^ 64

def planLine (total B : Nat) : Option String :=
  if hB : 0 < B then some s!"plan {total} {B} | {join (PrefillPlan.plan total B hB)}" else none

def acceptLine (ctx : Nat) (ring : Option Nat) (a : List Nat) : String :=
  let cs := (KvAccept.copies ctx ring (fun i => a.getD i 0) a.length).filter (fun c => c.src != c.dst)
  s!"accept {ctx} {ring.getD 0} | {join a} | {join (cs.flatMap fun c => [c.src, c.dst])}"

def main : IO Unit := do
  for B in [1, 2, 3, 5, 7, 16, 100, 255, 256, 257, 512, 1000, 1024, 2048, 4096] do
    for total in [1, 2, 3, 4, 7, 15, 64, 255, 256, 257, 511, 512, 513, 700, 1023, 1024, 1025, 1433, 1434, 1599, 1600,
        1601, 2047, 2048, 2049, 2867, 3000, 4097, 5000] do
      if let some l := planLine total B then IO.println l
  for V in [1, 2, 1023, 1024, 1025, 4095, 4096, 4097, 65536, 128000, 151936, 262144] do
    for i in [0, 1, 1023, 1024, 4095, 4096, 65535, 100000, V - 1, V / 2, V / 3] do
      if i < V then
        let r := Gumbel.revidx i V
        IO.println s!"revidx {i} {V} | {r.1} {r.2}"
  for e in [6, 7, 10, 16, 20, 30, 36] do
    for d in [0, 64, 128, 2 ^ e / 2, 2 ^ e - 64] do
      if 64 ≤ 2 ^ e + d then IO.println s!"class {2 ^ e + d} | {Tlsf.index (2 ^ e + d)}"
  for m in List.range 200 do
    if 0 < m then IO.println s!"tile {m} | {Roofline.simdgroupQuantBlockM m}"
  for w in [1, 32, 64, 128, 512, 513, 1024, 1536, 1537, 3072, 3073] do
    IO.println s!"variant {w} | {(InterleavedRows.variant w).getD 0}"
  let mut s := 2027
  for _ in List.range 400 do
    s := next s; let ctx := s / 2 ^ 32 % 40
    s := next s; let cap := s / 2 ^ 32 % 12
    s := next s; let count := s / 2 ^ 32 % 20
    let mut a : List Nat := []
    let mut p := 0
    for _ in List.range count do
      s := next s
      p := p + s / 2 ^ 32 % 3
      a := a ++ [p]
      p := p + 1
    IO.println (acceptLine ctx (if cap = 0 then none else some cap) a)

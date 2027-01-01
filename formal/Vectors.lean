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

/-- Ring header and tokens before and after `n` pushes. Slots start as 900, 901, … so a stray write shows. -/
def ringLine (cap offset length : Nat) (input : List Nat) : String :=
  let r : ContextRing.Ring := ⟨offset, length, fun s => 900 + s⟩
  let r' := ContextRing.pushes cap r (fun i => input.getD i 0) input.length
  s!"ring {cap} {offset} {length} | {join input} | {join ([r'.offset, r'.length] ++ (List.range cap).map r'.tokens)}"

/-- Where the relayout of consecutive strips of numbered words takes some words from: the ends and pseudo-random ones. -/
def relayoutLine (rw strips : Nat) : String :=
  let n := 32 * rw
  let some := (List.range 40).foldl (init := ([], rw)) fun (l, s) _ => let s := next s; (s / 2 ^ 33 % (n * strips) :: l, s)
  let indices := [0, 1, n - 1, n * strips - 1] ++ some.1
  s!"relayout {rw} {strips} | {join indices} | {join (indices.map fun i =>
    i / n * n + InterleavedRows.source rw (i % n))}"

/-- Encodes pseudo-random dispatches: reads and writes of small ranges, and writes of some columns of a matrix. -/
def hazardLines (seed : Nat) : List String := Id.run do
  let mut s := seed
  let mut state : Hazards.State := ⟨[], []⟩
  let mut lines := []
  for first in [true, false, false, false, false, false] do
    let mut accesses : List Hazards.Access := []
    let mut rows : Option Hazards.RowWrites := none
    s := next s; let kind := s / 2 ^ 32 % 4
    if kind ≠ 0 then
      let stride := 8
      s := next s; let column := s / 2 ^ 32 % 7
      s := next s; let width := 1 + s / 2 ^ 32 % (stride - column)
      s := next s; let m := 1 + s / 2 ^ 32 % 5
      let a : Hazards.Access := ⟨column, column + (m - 1) * stride + width, true⟩
      accesses := [a]
      -- Sometimes the rows are of another buffer: then they must not be used.
      let shift := if kind = 3 then 64 else 0
      if width < stride then rows := some ⟨a.start + shift, a.stop + shift, width, stride⟩
    s := next s
    for _ in List.range (s / 2 ^ 32 % 3) do
      s := next s; let start := 40 + s / 2 ^ 32 % 30
      s := next s; let size := s / 2 ^ 32 % 6
      s := next s
      accesses := accesses ++ [⟨start, start + size, s / 2 ^ 32 % 3 = 0⟩]
    let (barrier, after) := Hazards.step state (Hazards.dispatchOf rows accesses)
    state := after
    let flat := accesses.flatMap fun a => [a.start, a.stop, a.write.toNat]
    let r := rows.elim [] fun r => [r.start, r.stop, r.rowBytes, r.stride]
    lines := lines ++ [s!"hazard {first.toNat} | {join flat} | {join r} | {barrier.toNat}"]
  return lines

def main : IO Unit := do
  for seed in List.range 150 do
    for line in hazardLines (next (seed + 1)) do IO.println line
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
  for (rw, strips) in [(1, 1), (5, 3), (32, 2), (40, 1), (513, 1), (1537, 1)] do
    IO.println (relayoutLine rw strips)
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
  for cap in [1, 2, 3, 7, 12] do
    for n in [0, 1, 2, 3, 8, 12, 13, 30] do
      for (offset, length) in [(0, 0), (0, cap / 2), (0, cap), (cap - 1, cap), (cap / 2, cap)] do
        IO.println (ringLine cap offset length (List.range n))
  -- More rows than one threadgroup of the Metal kernel has threads.
  for n in [257, 300, 601] do
    for (offset, length) in [(0, 0), (0, 150), (299, 300)] do
      IO.println (ringLine 300 offset length (List.range n))

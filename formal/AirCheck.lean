import UzuAir
import UzuAir.Run
import UzuSpec

/-!
Runs the compiled kernels in Lean on concrete inputs, with the same `step` the proofs are about. The expected results
are the golden vectors, which the Rust tests also compare with the real GPU. So this is a test of the definition of AIR
in `UzuAir/Ir.lean`, not of the kernels. Usage: `lake exe aircheck < vectors.txt`.
-/
open UzuAir

def checkRing (seed : Nat) (fields : List (List Nat)) : Except String Unit := do
  let [[cap, offset, length], input, expected] := fields | throw "malformed vector"
  let buffers := [input ++ [2 ^ 32 - 1], [offset, length] ++ (List.range cap).map (900 + ·), [cap], [input.length]]
  let sizes := (buffers.map (4 * ·.length)).toArray
  let threads := (Array.range 256).map ContextRing.begin
  let m ← runGroup Kernels.contextRingUpdate sizes seed threads (ofWords buffers)
  let got := (List.range (cap + 2)).map (word m 1)
  unless got = expected do throw s!"ring {cap} {offset} {length} {input.length}: got {got}, expected {expected}"

/-- `relayout row_words strips | index | word` : the words are numbered, so a word's value is where it came from. -/
def checkRelayout (seed : Nat) (fields : List (List Nat)) : Except String Unit := do
  let [[rw, strips], indices, expected] := fields | throw "malformed vector"
  let some V := UzuSpec.InterleavedRows.variant rw | throw "no variant"
  let words := (Array.range (32 * rw * strips))
  let mut m : Mem := fun b o =>
    if b = 0 then BitVec.ofNat 8 (words.getD (o.toNat / 4) 0 / 256 ^ (o.toNat % 4)) else
    if b = 1 then BitVec.ofNat 8 (rw / 256 ^ o.toNat) else 0xa5
  let sizes := #[4 * words.size, 4, 4] ++ Array.replicate 7 0 ++ Array.replicate 1024 (4 * V)
  let f := if V = 16 then Kernels.prepareInterleavedRows16 else if V = 48 then Kernels.prepareInterleavedRows48
    else Kernels.prepareInterleavedRows96
  for strip in List.range strips do
    let threads := (Array.range 1024).map fun t => enter f (InterleavedRows.args strip t) 0 5
    m ← runGroup f sizes seed threads m
  let got := indices.map (word m 0)
  unless got = expected do throw s!"relayout {rw} {strips}: got {got}, expected {expected}"

def main : IO UInt32 := do
  let lines := ((← (← IO.getStdin).readToEnd).splitOn "\n").map fun line =>
    (line.splitOn "|").map fun field => (field.splitOn " ").filter (· ≠ "")
  let mut tasks := #[]
  for line in lines do
    let (name :: first) :: rest := line | continue
    let check ← match name with
      | "ring" => pure checkRing
      | "relayout" => pure checkRelayout
      | _ => continue
    for seed in [0, 1, 2027] do
      tasks := tasks.push (seed, Task.spawn fun _ => check seed ((first :: rest).map (·.map String.toNat!)))
  for (seed, task) in tasks do
    if let .error e := task.get then
      IO.eprintln s!"seed {seed}: {e}"
      return 1
  IO.println s!"{tasks.size} runs of compiled kernels agree with the golden vectors"
  return if tasks.isEmpty then 1 else 0

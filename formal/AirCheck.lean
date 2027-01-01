import UzuAir
import UzuSpec
import Std.Data.HashMap

/-!
Runs the compiled kernels in Lean on concrete inputs, with the same `step` the proofs are about. The expected results
are the golden vectors, which the Rust tests also compare with the real GPU. So this is a test of the definition of AIR
in `UzuAir/Ir.lean`, not of the kernels. Usage: `lake exe aircheck < vectors.txt`.
-/
open UzuAir

abbrev Written := Std.HashMap (Nat × Int) (BitVec 8)

/-- Memory as the kernel changed it. The same as the closures `store` builds, but quick to read. -/
def view (start : Mem) (written : Written) : Mem := fun b o => written.getD (b, o) (start b o)

/-- Runs a group until all threads are done. `seed` picks the order: 0 is one thread after another, other values choose
a thread at random before every step. -/
partial def runGroup (f : Fn) (sizes : Array Nat) (seed : Nat) (threads : Array State) (start : Mem) :
    Except String Mem :=
  go seed (Array.range threads.size) threads {}
where
  go (seed : Nat) (live : Array Nat) (threads : Array State) (written : Written) : Except String Mem :=
    if live.isEmpty then
      let waiting := threads.filter fun | .run _ => true | .done => false
      if waiting.isEmpty then .ok (view start written)
      else if waiting.size = threads.size then go seed (Array.range threads.size) (threads.map pass) written
      else .error "some threads are done and others wait"
    else
      let pick := if seed = 0 then 0 else (seed / 2 ^ 33) % live.size
      let seed := if seed = 0 then 0 else (seed * 6364136223846793005 + 1442695040888963407) % 2 ^ 64
      let t := live[pick]!
      let s := threads.getD t .done
      let stopped := match s with | .done | .run { code := .barrier _ :: _, .. } => true | _ => false
      if stopped then go seed (live.swapIfInBounds pick (live.size - 1)).pop threads written else
      match step f (fun b => sizes.getD b 0) s (view start written) with
      | none => .error s!"thread {t} failed"
      | some (next, m) =>
        -- Listed before the table changes: `m` refers to the table, and a shared table would be copied.
        let bytes : List ((Nat × Int) × BitVec 8) := match s with
          | .run { regs, code := .store n _ p :: _, .. } => match p.eval regs with
            | .ptr b o => (List.range n).map fun (i : Nat) => ((b, o + i), m b (o + i))
            | _ => []
          | _ => []
        go seed live (threads.set! t next) (written.insertMany bytes)

def ofWords (buffers : List (List Nat)) : Mem := fun b o =>
  BitVec.ofNat 8 (((buffers.getD b []).getD (o.toNat / 4) 0) / 256 ^ (o.toNat % 4))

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

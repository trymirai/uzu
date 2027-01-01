import UzuAir.Group
import Std.Data.HashMap
/-!
# Running kernels

Runs compiled kernels on concrete inputs with the same `step` the proofs are about, to compare the definition of AIR
with the real GPU.
-/
namespace UzuAir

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
        let written' (regs : Nat → Val) (p : Opd) (n : Nat) := match p.eval regs with
          | .ptr b o => (List.range n).map fun (i : Nat) => ((b, o + i), m b (o + i))
          | _ => []
        let bytes : List ((Nat × Int) × BitVec 8) := match s with
          | .run { regs, code := .store n _ p :: _, .. } => written' regs p n
          | .run { regs, code := .storeVec n k _ _ p :: _, .. } => written' regs p (n * k)
          | _ => []
        go seed live (threads.set! t next) (written.insertMany bytes)

def ofWords (buffers : List (List Nat)) : Mem := fun b o =>
  BitVec.ofNat 8 (((buffers.getD b []).getD (o.toNat / 4) 0) / 256 ^ (o.toNat % 4))

end UzuAir

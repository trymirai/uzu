import UzuAir.Footprint.Basic
/-!
# What the engine promises

Every family is a way in which the engine uses a kind of kernel. `Family.setup` says what it promises about the
parameters then; `footprint.py` has the same list. `Promises.lean` states the promises in plain terms.
-/
namespace UzuAir.Footprint

/-- How the rows of the weights of a vector product lie: in order, in tiles of 32, in groups of 32, or picked by a list. -/
inductive Layout where
  | plain | tiled | interleaved | gathered
deriving Repr, DecidableEq

inductive Family where
  /-- a matrix product with tiles of `rows × columns`, of which the kernel needs `alignedRows × alignedColumns` to be
  full for its short path. `inGrid`: the tiles are visited row by row, not in Morton order. -/
  | gemm (rows columns alignedRows alignedColumns simdgroups : Nat) (inGrid : Bool)
  /-- a vector product with tiles of `rows × columns`. `full`: all tiles are full. -/
  | gemv (rows columns simdgroups : Nat) (full : Bool) (layout : Layout)
  | gemvTiled
  /-- the decoder of trellis weights. `one`: one row in each panel. -/
  | decode (full one : Bool)
  /-- the decoder of tail-biting trellis weights, with `tokens` rows in each panel -/
  | tailBiting (tokens : Nat) (full : Bool)
  /-- adds up the parts of a trellis product -/
  | trellisReduce
  /-- the rotation of an output in place -/
  | rotation
deriving Repr, DecidableEq

/-! The first nodes of every store: the sizes, the position of the thread, and the constants of the pipeline. -/
namespace At
abbrev rows := 0
abbrev columns := 1
abbrev stride := 2
abbrev groupX := 3
abbrev groupY := 4
abbrev groupZ := 5
abbrev lane := 6
abbrev simdGroup := 7
abbrev threadX := 8
abbrev threadY := 9
abbrev groupsPerRow := 10
abbrev groupsPerColumn := 11
abbrev alignment := 12
abbrev halfM := 13
abbrev partitionCount := 14
abbrev outputTransform := 15
abbrev fullTile := 16
abbrev layout := 17
abbrev gathered := 18
abbrev panelSize := 19
abbrev operation := 20
abbrev inPlace := 21
/-- the columns with those that fill up the last group of 32; no kernel knows it -/
abbrev padded := 22
end At

/-- `a ≤ c` -/
def atMost (a : Nat) (c : Int) : Lin := ⟨-c, [(1, a)]⟩
/-- `c ≤ a` -/
def atLeast (a : Nat) (c : Int) : Lin := ⟨c, [(-1, a)]⟩
/-- `a = c` -/
def exactly (a : Nat) (c : Nat) : List Lin := [atMost a c, atLeast a c]
/-- `tile * group + more ≤ size` -/
def tiles (tile group : Nat) (more : Int) (size : Nat) : Lin := ⟨more, [(tile, group), (-1, size)]⟩

/-- No output has more rows or columns. -/
def most : Nat := 2 ^ 20

def always : List Lin :=
  [atLeast At.rows 1, atLeast At.columns 1, atMost At.rows most, atMost At.columns most, atMost At.lane 31]

/-- The first index of a thread is its place in a SIMD group. -/
def simd : List Lin := always ++ [atMost At.threadX 31]

/-- The engine rotates outputs only in blocks of 32 columns. -/
def rotated : Align := ⟨At.outputTransform, 2, At.columns, 32⟩

def Family.setup : Family → Setup
  | .gemm rows columns alignedRows alignedColumns simdgroups inGrid =>
    { hyps := simd ++ [atMost At.groupZ 0, atMost At.partitionCount 1, atMost At.simdGroup ((simdgroups : Int) - 1), atLeast At.groupsPerRow 1,
          atLeast At.groupsPerColumn 1, tiles columns At.groupsPerRow (1 - columns) At.columns,
          tiles rows At.groupsPerColumn (1 - rows) At.rows] ++
        bif inGrid then [tiles columns At.groupX 1 At.columns, tiles rows At.groupY 1 At.rows] else []
      aligns := [⟨At.alignment, 0, At.rows, alignedRows⟩, ⟨At.alignment, 1, At.columns, alignedColumns⟩, rotated]
      mults := [] }
  | .gemv rows columns simdgroups full layout =>
    { hyps := simd ++ atMost At.threadY ((simdgroups : Int) - 1) :: exactly At.fullTile full.toNat ++
        (match layout with
          | .plain => exactly At.gathered 0 ++ exactly At.layout 0
          | .tiled => exactly At.gathered 0 ++ exactly At.layout 1
          | .interleaved => exactly At.gathered 0 ++ exactly At.layout 2
          | .gathered => exactly At.gathered 1) ++
        (match full, layout with
          | true, _ => [tiles rows At.groupX rows At.rows, tiles columns At.groupY columns At.columns]
          | false, .tiled => [tiles rows At.groupX 1 At.rows, tiles columns At.groupY 1 At.padded,
              ⟨-31, [(1, At.padded), (-1, At.columns)]⟩]
          | false, _ => [tiles rows At.groupX 1 At.rows, tiles columns At.groupY 1 At.columns])
      aligns := [rotated]
      mults := match full, layout with
        | true, .tiled => [(At.columns, 32)]
        | false, .tiled => [(At.padded, 32)]
        | _, _ => [] }
  | .gemvTiled => { hyps := simd ++ [tiles 32 At.groupX 32 At.columns], aligns := [], mults := [] }
  | .decode full one =>
    { hyps := simd ++ atMost At.threadY 3 :: exactly At.fullTile full.toNat ++
        tiles 16 At.groupY (bif full then 16 else 1) At.columns ::
        bif one then exactly At.panelSize 1 ++ [tiles 1 At.groupX 1 At.rows]
        else exactly At.groupX 0 ++ [tiles 1 At.panelSize 0 At.rows]
      aligns := []
      mults := [] }
  | .tailBiting tokens full =>
    { hyps := simd ++ exactly At.fullTile full.toNat ++ [tiles tokens At.groupX 1 At.rows, tiles 16 At.groupY 1 At.columns]
      aligns := []
      mults := bif full then [(At.rows, tokens), (At.columns, 16)] else [] }
  | .trellisReduce => { hyps := always ++ [atMost At.threadX 255, atLeast At.columns 4], aligns := [], mults := [(At.columns, 4)] }
  | .rotation =>
    { hyps := always ++ atMost At.threadX 127 :: atMost At.operation 1 :: exactly At.inPlace 1 ++
        [tiles 512 At.groupX 1 At.columns, tiles 1 At.groupY 1 At.rows]
      aligns := []
      mults := [(At.columns, 4)] }

end UzuAir.Footprint

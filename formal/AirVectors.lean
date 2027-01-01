import UzuAir
import UzuAir.Run

/-!
Prints what compiled kernels do, according to our definition of AIR, on small inputs. The Rust tests run the same kernels
on the real GPU with the same inputs and compare every bit. So this tests the definition of AIR, above all the vectors
and the floats, which the older vectors do not use. Usage: `lake exe airvectors > air_vectors.txt`.

The floats are small multiples of 1/4, so sums and products are exact and cannot depend on rounding or on the order of
the additions, which the compiler may change.
-/
open UzuAir Kernels

/-- Repeatable pseudorandom numbers below `n`. -/
def noise (seed i n : Nat) : Nat := ((seed * 7919 + i) * 2654435761 % 2 ^ 32) / 2 ^ 12 % n

def quarters (k : Int) : Nat := (Float32.ofInt k / 4).toBits.toNat
def floats (seed n : Nat) : List Nat := (List.range n).map fun i => quarters (noise seed i 127 - 63 : Int)
def halves (l : List Nat) : List Nat :=
  (List.range ((l.length + 1) / 2)).map fun i => l.getD (2 * i) 0 + 65536 * l.getD (2 * i + 1) 0
/-- The same numbers as `bfloat`. -/
def bfloats (seed n : Nat) : List Nat := (floats seed n).map (· / 65536)

/-- Runs all threads in three orders, which have to agree, and returns buffer `out`. -/
def dispatch (f : Fn) (buffers : List (List Nat)) (threads : Nat) (start : Nat → State) (out : Nat) :
    Except String (List Nat) := do
  let run (seed : Nat) := do
    let m ← runGroup f ((buffers.map (4 * ·.length)).toArray) seed ((Array.range threads).map start) (ofWords buffers)
    return (List.range (buffers.getD out []).length).map (word m out)
  let first ← run 0
  for seed in [1, 2027] do
    unless (← run seed) = first do throw "the result depends on the order of the threads"
  return first

def line (name : String) (numbers : List Nat) (fields : List (List Nat)) : String :=
  let text (l : List Nat) := " ".intercalate (l.map toString)
  s!"{name} {text numbers} | {" | ".intercalate (fields.map text)}"

def old (n : Nat) : List Nat := List.replicate n (quarters 1000)

def addBias (inPlace : Bool) : Except String String := do
  let (columns, n) := (5, 23)
  let (input, bias, output) := (floats 1 n, floats 2 columns, floats 3 n)
  let r ← dispatch tensorAddBias [input, bias, output, [columns], [n]] n
    (fun t => enter tensorAddBias (TensorAddBias.args inPlace.toNat t) 0 6) 2
  return line "air_add_bias" [inPlace.toNat, columns] [input, bias, output, r]

def addScale (inPlace hasBias : Bool) : Except String String := do
  let (columns, n, scale) := (12, 36, quarters 6)
  let (input, bias, output) := (floats 4 n, floats 5 columns, floats 6 n)
  let r ← dispatch tensorAddScale [input, bias, output, [columns], [n], [scale]] (n / 4)
    (fun t => enter tensorAddScale (TensorAddScale.args inPlace.toNat hasBias.toNat t) 0 7) 2
  return line "air_add_scale" [inPlace.toNat, hasBias.toNat, columns, scale] [input, bias, output, r]

def expand : Except String String := do
  let (dim, streams, tokens) := (5, 3, 4)
  let input := (List.range (dim * tokens)).map (noise 7 · 65536)
  let n := tokens * (streams * dim)
  let r ← dispatch gatedResidualExpand [halves input, List.replicate (n / 2) 0, [tokens]] n
    (fun t => enter gatedResidualExpand (GatedResidualExpand.args dim streams t) 0 4) 1
  return line "air_expand" [dim, streams, tokens] [halves input, r]

def gather : Except String String := do
  let (vocabulary, columns, rows) := (50, 7, 3)
  let (input, tokens) := (floats 8 (vocabulary * rows), (List.range columns).map (noise 9 · vocabulary))
  let r ← dispatch gatherVocabularyLogits [input, tokens, old (columns * rows), [vocabulary], [columns], [rows]]
    (columns * rows) (fun t => enter gatherVocabularyLogits (GatherVocabularyLogits.args (t % columns) (t / columns)) 0 7) 2
  return line "air_gather" [vocabulary, columns, rows] [input, tokens, r]

def mapTokens : Except String String := do
  let (n, vocabulary) := (40, 16)
  let (ids, table) := ((List.range n).map (noise 10 · 24), (List.range vocabulary).map (noise 11 · 1000))
  let r ← dispatch mapTokenIds [ids, table, old n, [n], [vocabulary]] n
    (fun t => enter mapTokenIds (MapTokenIds.args t) 0 6) 2
  return line "air_map_tokens" [vocabulary] [ids, table, r]

def logits : Except String String := do
  let (n, scale) := (19, quarters 10)
  let input := floats 12 n
  let r ← dispatch logitTransform [input, [n], [scale], [0]] n
    (fun t => enter logitTransform (LogitTransform.args false t) 0 5) 0
  return line "air_logits" [scale] [input, r]

def pooling (len : Nat) : Except String String := do
  let (dim, batch) := (7, 3)
  let input := floats 13 (len * batch * dim)
  let r ← dispatch poolingMean [input, old (dim * batch), [len], [dim], [batch]] (dim * batch)
    (fun t => enter poolingMean (PoolingMean.args (t % dim) (t / dim)) 0 6) 1
  return line "air_pooling" [len, dim, batch] [input, r]

def convPack : Except String String := do
  let (state, suffix, stride, dim) := (3, 5, 20, 6)
  let (kept, projected) := (floats 14 (state * dim), floats 15 (stride * suffix))
  let n := dim * (state + suffix)
  let r ← dispatch shortConvPack [kept, projected, old n, [state], [suffix], [stride], [dim]] n
    (fun t => enter shortConvPack (ShortConvPack.args (t % dim) (t / dim)) 0 8) 2
  return line "air_conv_pack" [state, suffix, stride, dim] [kept, projected, r]

def splitK (two scale bias : Bool) (parts columns stride rows : Nat) : Except String String := do
  let count := columns * rows
  let (partials, biases, factor) := (floats 16 (parts * count), bfloats 17 columns, quarters 6)
  let buffers := [partials, old (stride * rows), halves biases, [0], [count], [parts], [1], [columns], [stride], [factor],
    [quarters 4]]
  let r ← dispatch gemmSplitKReduce buffers 256
    (fun t => enter gemmSplitKReduce (SplitKReduce.args (SplitKReduce.flags scale bias false) two 32 8 t) 0 17) 1
  return line "air_split_k" [two.toNat, scale.toNat, bias.toNat, parts, columns, stride, rows, factor]
    [partials, halves biases, r]

/-- A tree where each node hangs on one of the nodes before it. Only the height and the parent matter here. -/
def tree (n : Nat) : List Nat := Id.run do
  let mut heights := #[0]
  let mut words := [0, 0, 0, 2 ^ 32 - 1, 0]
  for i in List.range' 1 (n - 1) do
    let parent := i - 1 - noise 18 i (min i 6)
    heights := heights.push (heights[parent]! + 1)
    words := words ++ [i, i, heights[i]!, parent, 0]
  return words

def draft (trie : Bool) (n before ratio : Nat) : Except String String := do
  let nodes := if trie then tree n else []
  let r ← dispatch prepareDraftBlocks [nodes, old (n * ratio), [n], [before], [ratio]] (128 * ((n + 127) / 128))
    (fun t => enter prepareDraftBlocks (DraftBlocks.args trie t) 0 7) 1
  return line "air_draft_blocks" [trie.toNat, n, before, ratio] [nodes, r]

def main : IO UInt32 := do
  let cases := [addBias false, addBias true, addScale false false, addScale false true, addScale true false,
    addScale true true, expand, gather, mapTokens, logits, pooling 1, pooling 4, convPack,
    splitK false false false 3 8 12 3, splitK false true false 1 6 6 2, splitK false false true 2 8 8 4,
    splitK false true true 4 12 16 5, splitK true true true 2 8 12 3, draft false 9 2 4, draft true 9 2 4,
    draft true 150 7 3, draft false 130 0 2]
  for case in cases do
    match case with
    | .ok text => IO.println text
    | .error e => IO.eprintln e; return 1
  return 0

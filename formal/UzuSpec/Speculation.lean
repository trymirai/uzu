/-!
# Speculative decoding gives the same tokens as plain decoding

A draft is a tree of guessed tokens. The engine runs all its rows in one pass, and `trie::accepted_rows`
(`crates/uzu-engine/src/trie/accepted_rows.rs`) walks from the root along the children the sampler agrees with. This
module shows that the tokens it keeps are exactly the ones plain decoding would produce one at a time.

`f` is the whole of model and sampler: the next token as a function of the tokens before it. Greedy decoding is such a
function. So is a seeded sampler whose random numbers depend only on the position. What the theorem needs from the GPU
is the field `output`: a row's result is the one plain decoding would compute after the same tokens.
-/
namespace UzuSpec.Speculation

/-- Plain decoding: `k` tokens after `ctx`, one at a time. -/
def decode (f : List Nat → Nat) : Nat → List Nat → List Nat
  | 0, _ => []
  | k + 1, ctx => f ctx :: decode f k (ctx ++ [f ctx])

theorem decode_add (f : List Nat → Nat) (a b : Nat) (ctx : List Nat) :
    decode f (a + b) ctx = decode f a ctx ++ decode f b (ctx ++ decode f a ctx) := by
  induction a generalizing ctx with
  | zero => simp [decode]
  | succ a ih => rw [Nat.succ_add]; simp [decode, ih, List.append_assoc]

/-- What one pass over a draft with `n` rows computes. `path i` are the tokens up to and including row `i`. -/
structure Pass (f : List Nat → Nat) (ctx : List Nat) (n : Nat) (parent : Nat → Int) (input output : Nat → Nat) where
  path : Nat → List Nat
  root : path 0 = ctx ++ [input 0]
  child : ∀ c p, p < c → c < n → parent c = p → path c = path p ++ [input c]
  output : ∀ i, i < n → output i = f (path i)

/-- `Walk row rows`: the walk continues after `row` with `rows`. -/
inductive Walk (n : Nat) (parent : Nat → Int) (input output : Nat → Nat) : Nat → List Nat → Prop
  | stop (row) : Walk n parent input output row []
  | next {row c rows} : row < c → c < n → parent c = row → input c = output row →
      Walk n parent input output c rows → Walk n parent input output row (c :: rows)

variable {f : List Nat → Nat} {ctx : List Nat} {n : Nat} {parent : Nat → Int} {input output : Nat → Nat}

theorem walk_decode (p : Pass f ctx n parent input output) {row : Nat} {rows : List Nat} (hr : row < n)
    (w : Walk n parent input output row rows) :
    (row :: rows).map output = decode f (rows.length + 1) (p.path row) := by
  induction w with
  | stop row => simp [decode, p.output row hr]
  | @next row c rows h1 h2 h3 h4 _ ih =>
    have ih := ih h2
    rw [p.child c row h1 h2 h3, h4, p.output row hr] at ih
    rw [List.map_cons, ih, p.output row hr]; rfl

/-- The accepted inputs are the root and the accepted outputs without the last one, so the cache holds exactly the
tokens that were generated. -/
theorem walk_inputs {row : Nat} {rows : List Nat} (w : Walk n parent input output row rows) :
    (row :: rows).map input = input row :: ((row :: rows).map output).dropLast := by
  induction w with
  | stop row => simp
  | @next row c rows _ _ _ h4 _ ih =>
    rw [List.map_cons, ih, h4]; simp

/-- **One pass**: the accepted outputs are what plain decoding gives after the context and the root token. -/
theorem pass_exact (p : Pass f ctx n parent input output) {rows : List Nat} (hn : 0 < n)
    (w : Walk n parent input output 0 rows) :
    (0 :: rows).map output = decode f (rows.length + 1) (ctx ++ [input 0]) := by
  rw [walk_decode p hn w, p.root]

/-- `Generated f ctx out`: some sequence of passes after `ctx` produced `out`. Each pass starts from all tokens so far,
and keeps at least one new one. -/
inductive Generated (f : List Nat → Nat) (ctx : List Nat) : List Nat → Prop
  | nil : Generated f ctx []
  | pass {out} (k : Nat) : Generated f ctx out → Generated f ctx (out ++ decode f (k + 1) (ctx ++ out))

/-- **Whole generation**: whatever the drafts were, the output is the one of plain decoding. -/
theorem generated_exact {out : List Nat} (h : Generated f ctx out) : out = decode f out.length ctx := by
  induction h with
  | nil => rfl
  | @pass out k _ ih =>
    have e : (decode f (k + 1) (ctx ++ out)).length = k + 1 := by
      have : ∀ k ctx, (decode f k ctx).length = k := by
        intro k; induction k with
        | zero => intro _; rfl
        | succ k ih => intro ctx; simp [decode, ih]
      exact this _ _
    rw [List.length_append, e, decode_add f out.length (k + 1), ← ih]

end UzuSpec.Speculation

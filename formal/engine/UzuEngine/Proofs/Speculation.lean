import UzuEngine.Funs
import UzuSpec.Speculation
/-!
# Speculative decoding, on the translated walk

`accepted_rows` keeps exactly the tokens plain decoding would give. That a row's result is what the sampler gives after
the same tokens (`Pass.output`) is a statement about the GPU kernels and is assumed here.
-/
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine
open trie.accepted_rows UzuSpec.Speculation

abbrev Node := backends.common.gpu_types.trie.TrieNode

/-- The arrays have one entry per row, and every subtree ends inside them. -/
structure Fits (nodes : Slice Node) (out : Slice U64) (inp : Slice U32) : Prop where
  pos : 0 < nodes.val.length
  small : nodes.val.length ≤ 2 ^ 31
  out : out.val.length = nodes.val.length
  inp : inp.val.length = nodes.val.length
  ends : ∀ i (h : i < nodes.val.length), nodes.val[i].trie_end.val < nodes.val.length

def parentOf (nodes : Slice Node) (i : Nat) : Int := (nodes.val[i]?.map (·.parent.val)).getD (-1)
def inputOf (inp : Slice U32) (i : Nat) : Nat := (inp.val[i]?.map (·.val)).getD 0
def outputOf (out : Slice U64) (i : Nat) : Nat := (out.val[i]?.map (·.val)).getD 0
def endOf (nodes : Slice Node) (i : Nat) : Nat := (nodes.val[i]?.map (·.trie_end.val)).getD 0

theorem row_cast {row : Usize} (h : row.val < 2 ^ 31) : (UScalar.hcast .I32 row).val = (row.val : Int) := by
  rw [UScalar.hcast_val_eq]
  exact Int.bmod_eq_of_le (by simp) (by simp; omega)

theorem parentOf_eq {nodes : Slice Node} {i : Nat} (h : i < nodes.val.length) :
    parentOf nodes i = nodes.val[i].parent.val := by simp [parentOf, h]
theorem inputOf_eq {inp : Slice U32} {i : Nat} (h : i < inp.val.length) : inputOf inp i = inp.val[i].val := by
  simp [inputOf, h]
theorem outputOf_eq {out : Slice U64} {i : Nat} (h : i < out.val.length) : outputOf out i = out.val[i].val := by
  simp [outputOf, h]
theorem endOf_eq {nodes : Slice Node} {i : Nat} (h : i < nodes.val.length) :
    endOf nodes i = nodes.val[i].trie_end.val := by simp [endOf, h]

/-- `child` continues the walk at `row` with the token `token`. -/
def Matches (nodes : Slice Node) (inp : Slice U32) (row token child : Nat) : Prop :=
  row < child ∧ child ≤ endOf nodes row ∧ parentOf nodes child = row ∧ inputOf inp child = token

/-- The search ends without a panic and finds the first matching child, if there is one. -/
theorem matching_child_spec {nodes : Slice Node} {out : Slice U64} {inp : Slice U32} (F : Fits nodes out inp)
    {row : Usize} {token : U64} (hr : row.val < nodes.val.length) :
    matching_child nodes inp row token ⦃ r => match r with
      | none => ∀ c, ¬ Matches nodes inp row.val token.val c
      | some c => Matches nodes inp row.val token.val c.val ⦄ := by
  have hend := F.ends row.val hr
  have hsm := F.small
  unfold matching_child
  step as ⟨n, hn⟩
  have he : (UScalar.cast .Usize n.trie_end).val = endOf nodes row.val := by
    rw [endOf_eq hr, hn, UScalar.cast_val_eq]
    refine Nat.mod_eq_of_lt (lt_of_lt_of_le (b := 2 ^ 32) (by scalar_tac) (Nat.pow_le_pow_right (by decide) ?_))
    cases System.Platform.numBits_eq <;> simp [*]
  rw [← endOf_eq hr] at hend
  simp only [lift, Std.bind_ok]
  step as ⟨c0, hc0⟩
  unfold matching_child_loop
  generalize UScalar.cast .Usize n.trie_end = e at he ⊢
  apply loop.spec_decr_nat (measure := fun c : Usize => nodes.val.length + 1 - c.val)
    (inv := fun c => row.val < c.val ∧ c.val ≤ nodes.val.length ∧ ∀ d, d < c.val → ¬ Matches nodes inp row.val token.val d)
  · intro c ⟨h1, h2, h3⟩
    unfold matching_child_loop.body
    by_cases hc : c ≤ e
    · have hc' : c.val ≤ endOf nodes row.val := by rw [← he]; exact hc
      have hcn : c.val < nodes.val.length := by omega
      have hci : c.val < inp.val.length := by rw [F.inp]; exact hcn
      have next : ¬ Matches nodes inp row.val token.val c.val → ∀ d, d < c.val + 1 →
          ¬ Matches nodes inp row.val token.val d := by
        intro hm d hd
        rcases Nat.lt_succ_iff_lt_or_eq.mp hd with h | h
        · exact h3 d h
        · rw [h]; exact hm
      simp only [hc, ite_true]
      step as ⟨m, hm⟩
      have pe : parentOf nodes c.val = m.parent.val := by rw [parentOf_eq hcn, hm]
      have re := row_cast (row := row) (by omega)
      simp only [lift, Std.bind_ok]
      split
      · rename_i hp
        have hp : parentOf nodes c.val = row.val := by rw [pe, hp, re]
        step as ⟨t, ht⟩
        have te : inputOf inp c.val = (core.convert.num.FromU64U32.from t).val := by
          rw [inputOf_eq hci, ht]; simp
        split
        · rename_i hq
          simp only [WP.spec_ok]
          exact ⟨h1, hc', hp, by rw [te, hq]⟩
        · rename_i hq
          step as ⟨c1, hc1⟩
          refine ⟨by omega, by omega, ?_, by omega⟩
          rw [hc1]; exact next (fun hM => hq (UScalar.eq_of_val_eq (by rw [← te]; exact hM.2.2.2)))
      · rename_i hp
        step as ⟨c1, hc1⟩
        refine ⟨by omega, by omega, ?_, by omega⟩
        rw [hc1]; exact next (fun hM => hp (IScalar.eq_of_val_eq (by rw [re, ← pe]; exact hM.2.2.1)))
    · simp only [hc, ite_false, WP.spec_ok]
      intro d hM
      have : endOf nodes row.val < c.val := by rw [← he]; scalar_tac
      exact h3 d (by have := hM.2.1; omega) hM
  · refine ⟨by omega, by omega, fun d hd hM => ?_⟩
    have := hM.1; omega

/-- A walk in the order the rows are found: the last row comes last. -/
inductive Path (nodes : Slice Node) (out : Slice U64) (inp : Slice U32) : List Nat → Nat → Prop
  | root : Path nodes out inp [0] 0
  | snoc {rows row c} : Path nodes out inp rows row → Matches nodes inp row (outputOf out row) c →
      Path nodes out inp (rows ++ [c]) c

theorem Path.walk {nodes : Slice Node} {out : Slice U64} {inp : Slice U32} (F : Fits nodes out inp) {rows : List Nat}
    {row : Nat} (h : Path nodes out inp rows row) : row < nodes.val.length ∧
      ∀ rest, Walk nodes.val.length (parentOf nodes) (inputOf inp) (outputOf out) row rest →
        ∃ t, rows ++ rest = 0 :: t ∧ Walk nodes.val.length (parentOf nodes) (inputOf inp) (outputOf out) 0 t := by
  induction h with
  | root => exact ⟨F.pos, fun rest w => ⟨rest, rfl, w⟩⟩
  | @snoc rows row c _ hm ih =>
    have hc : c < nodes.val.length := by
      have := F.ends row ih.1; rw [← endOf_eq ih.1] at this; exact lt_of_le_of_lt hm.2.1 this
    refine ⟨hc, fun rest w => ?_⟩
    have := ih.2 (c :: rest) (.next hm.1 hc hm.2.2.1 hm.2.2.2 w)
    simpa using this

/-- The walk ends without a panic. Its rows are a path from the root that no child of the last row continues. -/
theorem accepted_rows_spec {nodes : Slice Node} {out : Slice U64} {inp : Slice U32} (F : Fits nodes out inp) :
    accepted_rows nodes out inp ⦃ r => ∃ last, Path nodes out inp (r.val.map (·.val)) last ∧
      ∀ c, ¬ Matches nodes inp last (outputOf out last) c ⦄ := by
  have hsm := F.small
  unfold accepted_rows accepted_rows_loop
  apply loop.spec_decr_nat (measure := fun p : alloc.vec.Vec Usize × Usize => nodes.val.length - p.2.val)
    (inv := fun p => p.1.val.length ≤ p.2.val ∧ p.2.val < nodes.val.length ∧
      Path nodes out inp (p.1.val.map (·.val) ++ [p.2.val]) p.2.val)
  · rintro ⟨rows, cur⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3 ⊢
    have ho : cur.val < out.val.length := by rw [F.out]; exact h2
    unfold accepted_rows_loop.body
    step as ⟨rows1, hr⟩
    step as ⟨tok, ht⟩
    have te : outputOf out cur.val = tok.val := by rw [outputOf_eq ho, ht]
    refine WP.spec_bind (matching_child_spec F h2) ?_
    intro o ho
    cases o with
    | none =>
      simp only [WP.spec_ok]
      refine ⟨cur.val, ?_, by rw [te]; exact ho⟩
      rw [hr]; simpa using h3
    | some c =>
      simp only at ho
      have hc : c.val < nodes.val.length := by
        have := F.ends cur.val h2; rw [← endOf_eq h2] at this; exact lt_of_le_of_lt ho.2.1 this
      have h4 := ho.1
      simp only [WP.spec_ok]
      refine ⟨?_, hc, ?_, by omega⟩
      · rw [hr, List.length_append, List.length_singleton]; omega
      · rw [hr]; simpa using Path.snoc h3 (by rw [te]; exact ho)
  · exact ⟨by simp, F.pos, by simpa using Path.root⟩

/-- **The accepted tokens are the ones plain decoding gives**, for the translated walk and any draft tree. -/
theorem accepted_rows_exact {nodes : Slice Node} {out : Slice U64} {inp : Slice U32} (F : Fits nodes out inp)
    {f : List Nat → Nat} {ctx : List Nat}
    (p : Pass f ctx nodes.val.length (parentOf nodes) (inputOf inp) (outputOf out)) :
    accepted_rows nodes out inp ⦃ r => r.val ≠ [] ∧
      r.val.map (fun i => outputOf out i.val) = decode f r.val.length (ctx ++ [inputOf inp 0]) ⦄ := by
  refine WP.spec_mono (accepted_rows_spec F) ?_
  rintro r ⟨last, hp, -⟩
  obtain ⟨t, ht, w⟩ := (hp.walk F).2 [] (.stop _)
  rw [List.append_nil] at ht
  have e := pass_exact p F.pos w
  have hl : r.val.length = t.length + 1 := by have := congrArg List.length ht; simpa using this
  refine ⟨fun h => by rw [h] at hl; simp at hl, ?_⟩
  rw [hl, ← e, ← ht, List.map_map]; rfl

end UzuEngine

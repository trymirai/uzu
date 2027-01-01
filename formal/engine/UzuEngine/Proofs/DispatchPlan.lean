import UzuEngine.Proofs.AllocatorCode
import UzuEngine.Funs
import UzuSpec.Partition
/-!
# Every GEMM plan splits K evenly

`GemmProblem::select_split_k` gives the split of every plan, whatever tile and target the tuned policy asked for. The
theorem is about all shapes, engines, tiles and targets for which the call returns; that it cannot overflow is not
proved here.
-/
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine
open backends.metal.kernel.matmul.gemm backends.metal.kernel.matmul.gemm.selection backends.metal.gpu_types.gemm
open backends.common.kernel.matmul.routing
open UzuEngine.Allocator (IfOk ifOk_ok ifOk_bind ifOk_self bind_eq_ok loop_ok)

theorem mul_ok {x y z : U32} (h : x * y = ok z) : z.val = x.val * y.val := by
  have := UScalar.mul_equiv x y
  rw [show UScalar.mul x y = ok z from h] at this; exact this.2.1

theorem split_loop_ok {k align s r : U32} (hs : 0 < s.val) (h : largest_even_split k align s = ok r) :
    r.val = 1 ∨ (1 < r.val ∧ k.val % (r.val * align.val) = 0) := by
  unfold largest_even_split largest_even_split_loop at h
  refine loop_ok (fun x : U32 => 0 < x.val)
    (fun r : U32 => r.val = 1 ∨ (1 < r.val ∧ k.val % (r.val * align.val) = 0)) ?_ hs h
  intro x y hx hy
  unfold largest_even_split_loop.body core.num.U32.is_multiple_of at hy
  split at hy
  · rename_i h1
    have h1 : 1 < x.val := by scalar_tac
    rw [bind_eq_ok] at hy; obtain ⟨i, hi, hy⟩ := hy
    have hi := mul_ok hi
    rw [bind_eq_ok] at hy; obtain ⟨b, hb, hy⟩ := hy
    simp only [UScalar.is_multiple_of, hi] at hb
    split at hy
    · rename_i hbt
      simp only [ok.injEq] at hy; subst hy
      right; refine ⟨h1, ?_⟩
      subst hbt; simpa [lift] using hb
    · rw [bind_eq_ok] at hy; obtain ⟨z, hz, hy⟩ := hy
      have hz : x.val = z.val + 1 := by
        have := UScalar.sub_equiv x 1#u32
        rw [show (x - 1#u32 : Result U32) = ok z from hz] at this; simpa using this.2.1
      simp only [ok.injEq] at hy; subst hy
      simp only; omega
  · simp only [ok.injEq] at hy; subst hy
    left; scalar_tac

/-- What the kernels need from a split of `k` into `r` parts: each part is a whole number of `align` steps. -/
def Even (p : GemmProblem) (engine : GemmEngine) (tiling : GemmTiling) (r : Nat) : Prop :=
  r = 1 ∨ (1 < r ∧ ∃ (trellis : Bool) (step align groups : U32), outer_block_k p.shape engine tiling = ok (some step) ∧
    tiling.simdgroups_k = ok groups ∧
    p.shape.is_open_trellis = ok trellis ∧
    align.val = (if trellis then 64 else max step.val 128 * groups.val) ∧ p.shape.k.val % (r * align.val) = 0)

theorem max_one_pos {x y : U32} (h : lift (core.cmp.impls.OrdU32.max x 1#u32) = ok y) : 0 < y.val := by
  simp only [lift, ok.injEq] at h; subst h
  simp only [core.cmp.impls.OrdU32.max]; split <;> scalar_tac

theorem min_pos {x y : U32} (hx : 0 < x.val) (hy : 0 < y.val) : 0 < (core.cmp.impls.OrdU32.min x y).val := by
  simp only [core.cmp.impls.OrdU32.min]; split <;> assumption

/-- The end of `select_split_k`, with every value that reaches it. -/
theorem split_even {p : GemmProblem} {engine : GemmEngine} {tiling : GemmTiling} {is sp w2 tr b9 : Bool}
    {X : Result Bool} {sh : MatmulShape} {wf : WeightFormat} {step al i4 i5 i6 i7 ms ms1 r : U32}
    (h1 : (if is = true then ok (p.shape, true) else do let b1 ← X; ok (p.shape, b1)) = ok (sh, sp))
    (h2 : (match sh.b with
      | WeightFormat.FullPrecision => ok (WeightFormat.FullPrecision, false)
      | WeightFormat.Affine q => do
        let b3 ← if q.bits = 2#u32 then ok true else ok false
        ok (sh.b, b3)
      | WeightFormat.Trellis _ => ok (sh.b, false)) = ok (wf, w2))
    (h3 : outer_block_k { sh with b := wf } engine tiling = ok (some step))
    (h4 : MatmulShape.is_open_trellis { sh with b := wf } = ok tr)
    (h5 : (if tr = true then ok TRELLIS_K_STEP else do
      let i4 ← lift (core.cmp.impls.OrdU32.max step
        backends.common.kernel.activation_transform.ACTIVATION_SCALE_GROUP_SIZE)
      let i5 ← tiling.simdgroups_k
      i4 * i5) = ok al)
    (h6 : lift (core.cmp.impls.OrdU32.max i4 1#u32) = ok i5)
    (h7 : lift (core.cmp.impls.OrdU32.max i6 1#u32) = ok i7)
    (h8 : lift (core.cmp.impls.OrdU32.min i5 i7) = ok ms)
    (h9 : (if b9 = true then do
        let b10 ← GemmEngine.Insts.CoreCmpPartialEqGemmEngine.eq engine GemmEngine.Mxu
        if b10 = true then do
          let i8 ← tiling.block_k
          if (i8 != 0#u32) = true then do
            let i9 ← sh.k / i8
            let i10 ← lift (core.cmp.impls.OrdU32.max i9 1#u32)
            ok (core.cmp.impls.OrdU32.min ms i10)
          else ok ms
        else ok ms
      else ok ms) = ok ms1)
    (h10 : largest_even_split sh.k al ms1 = ok r) : Even p engine tiling r.val := by
  have e1 : sh = p.shape := by
    split at h1
    · simp only [ok.injEq, Prod.mk.injEq] at h1; exact h1.1.symm
    · rw [bind_eq_ok] at h1; obtain ⟨_, -, h1⟩ := h1
      simp only [ok.injEq, Prod.mk.injEq] at h1; exact h1.1.symm
  subst e1
  have e2 : wf = p.shape.b := by
    split at h2
    · rename_i e; simp only [ok.injEq, Prod.mk.injEq] at h2; rw [e]; exact h2.1.symm
    · rw [bind_eq_ok] at h2; obtain ⟨_, -, h2⟩ := h2
      simp only [ok.injEq, Prod.mk.injEq] at h2; exact h2.1.symm
    · simp only [ok.injEq, Prod.mk.injEq] at h2; exact h2.1.symm
  subst e2
  have m0 : 0 < ms.val := by
    simp only [lift, ok.injEq] at h8; subst h8; exact min_pos (max_one_pos h6) (max_one_pos h7)
  have m1 : 0 < ms1.val := by
    split at h9
    · rw [bind_eq_ok] at h9; obtain ⟨_, -, h9⟩ := h9
      split at h9
      · rw [bind_eq_ok] at h9; obtain ⟨_, -, h9⟩ := h9
        split at h9
        · rw [bind_eq_ok] at h9; obtain ⟨_, -, h9⟩ := h9
          rw [bind_eq_ok] at h9; obtain ⟨_, h, h9⟩ := h9
          simp only [ok.injEq] at h9; subst h9; exact min_pos m0 (max_one_pos h)
        · simp only [ok.injEq] at h9; subst h9; exact m0
      · simp only [ok.injEq] at h9; subst h9; exact m0
    · simp only [ok.injEq] at h9; subst h9; exact m0
  rcases split_loop_ok m1 h10 with h | ⟨h, hk⟩
  · exact .inl h
  · have g : ∃ groups, tiling.simdgroups_k = ok groups := by cases tiling <;> exact ⟨_, rfl⟩
    obtain ⟨groups, hg⟩ := g
    refine .inr ⟨h, tr, step, al, groups, h3, hg, h4, ?_, hk⟩
    split at h5 <;> rename_i ht <;> simp only [ht]
    · simp only [ok.injEq] at h5; subst h5; simp [TRELLIS_K_STEP]
    · simp only [hg, lift, Std.bind_ok] at h5
      rw [mul_ok h5]; congr 1
      simp only [core.cmp.impls.OrdU32.max, backends.common.kernel.activation_transform.ACTIVATION_SCALE_GROUP_SIZE]
      split <;> scalar_tac

theorem ifOk_ite {α : Type _} {c : Prop} [Decidable c] {x y : Result α} {p : α → Prop} (hx : IfOk x p)
    (hy : IfOk y p) : IfOk (if c then x else y) p := by split <;> assumption

set_option maxHeartbeats 1000000 in
theorem select_split_k_even (p : GemmProblem) (engine : GemmEngine) (tiling : GemmTiling) (target : U32) :
    IfOk (GemmProblem.select_split_k p engine tiling target) (fun r => Even p engine tiling r.val) := by
  have one : IfOk (ok 1#u32) (fun r : U32 => Even p engine tiling r.val) := ifOk_ok.mpr (.inl rfl)
  rcases p with ⟨⟨m, n, k, a, b, bt, bl, g, d⟩, wt, ot, mx, gc⟩
  cases b
  all_goals
    unfold GemmProblem.select_split_k
    repeat' first
      | exact one
      | (refine ifOk_bind (ifOk_self _) ?_
         first
           | (rintro ⟨_, _⟩ _; simp only [uncurry_apply_pair])
           | (intro _ _))
      | apply ifOk_ite
  all_goals
    refine ifOk_ok.mpr ?_
    apply split_even
    case h10 => assumption
    case h9 => assumption
    case h8 => assumption
    case h7 => assumption
    case h6 => assumption
    case h5 => assumption
    case h4 => assumption
    case h3 => assumption
    case h2 => assumption
    case h1 => assumption

/-- **The parts of a split add up to K and are aligned**, for whatever `select_split_k` returns. -/
theorem split_parts {p : GemmProblem} {engine : GemmEngine} {tiling : GemmTiling} {target r : U32}
    (h : GemmProblem.select_split_k p engine tiling target = ok r) :
    p.shape.k.val / r.val * r.val = p.shape.k.val ∧ Even p engine tiling r.val := by
  have e := select_split_k_even p engine tiling target
  rw [h, ifOk_ok] at e
  refine ⟨?_, e⟩
  rcases e with e | ⟨h1, _, _, _, _, _, _, _, _, hk⟩
  · rw [e]; omega
  · exact (UzuSpec.Partition.slices (by omega) hk).1

end UzuEngine

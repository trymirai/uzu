import UzuEngine.Proofs.AllocatorCode
/-!
# The two searches of the allocator return a region that fits

`find_free_region` does not look at the size of the region it returns. It relies on the bitmaps only to choose a class
above the requested one, and every region of such a class is large enough. A stale bit can at worst lead to an empty
list, so nothing about the bitmaps has to be assumed.
-/
open Aeneas Aeneas.Std Result ControlFlow
namespace UzuEngine.Allocator
open backends.common.allocator.block.state backends.common.allocator.block.region
open UzuSpec.Allocator (St cls Lists Empties Inv listed empty)

variable {T : Type}

theorem shl_ok {ty tys : UScalarTy} {x z : UScalar ty} {s : UScalar tys} (h : x <<< s = ok z) :
    z.val = (x.val <<< s.val) % 2 ^ ty.numBits := by
  change UScalar.shiftLeft x s.val = ok z at h
  unfold UScalar.shiftLeft at h
  split at h
  · simp only [ok.injEq] at h; subst h
    change (x.bv <<< s.val).toNat = _
    rw [BitVec.toNat_shiftLeft]; rfl
  · simp at h

theorem shr_ok {ty tys : UScalarTy} {x z : UScalar ty} {s : UScalar tys} (h : x >>> s = ok z) :
    z.val = x.val / 2 ^ s.val := by
  change UScalar.shiftRight x s.val = ok z at h
  unfold UScalar.shiftRight at h
  split at h
  · simp only [ok.injEq] at h; subst h
    change (x.bv >>> s.val).toNat = _
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]; rfl
  · simp at h

theorem tryMk_ok {ty : UScalarTy} {x : Nat} {z : UScalar ty} (h : UScalar.tryMk ty x = ok z) : z.val = x := by
  have := UScalar.tryMkOpt_eq ty x
  unfold UScalar.tryMk at h
  cases e : UScalar.tryMkOpt ty x with
  | none => simp [e] at h
  | some y => rw [e] at this; simp only [e, Result.ofOption, ok.injEq] at h; subst h; exact this.1

theorem trailingZeros_bit {bits x : Nat} (h : trailingZeros bits x < bits) : x.testBit (trailingZeros bits x) := by
  unfold trailingZeros at h ⊢
  cases e : (List.range bits).find? (x.testBit ·) with
  | none => simp [e] at h
  | some k => simpa using List.find?_some e

theorem trailingZeros_lt {bits x : Nat} (hx : x ≠ 0) (hb : x < 2 ^ bits) : trailingZeros bits x < bits := by
  unfold trailingZeros
  cases e : (List.range bits).find? (x.testBit ·) with
  | none =>
    exfalso
    rw [List.find?_eq_none] at e
    obtain ⟨k, hk⟩ := Nat.exists_testBit_of_ne_zero hx
    have : k < bits := by
      by_contra hn
      have := Nat.testBit_lt_two_pow (lt_of_lt_of_le hb (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hn)))
      rw [this] at hk; cases hk
    exact e k (List.mem_range.mpr this) hk
  | some k => simpa using List.mem_range.mp (List.mem_of_find?_eq_some e)

theorem cast_usize {ty : UScalarTy} {x : UScalar ty} (h : x.val ≤ 64) : (UScalar.cast .Usize x).val = x.val := by
  rw [UScalar.cast_val_eq]
  refine Nat.mod_eq_of_lt (lt_of_le_of_lt h ?_)
  cases System.Platform.numBits_eq <;> simp [*]

theorem bits_val : (SECOND_LEVEL_INDEX_BITS : Usize).val = 3 := by simp [SECOND_LEVEL_INDEX_BITS]

theorem count_val {c : Usize} (h : SECOND_LEVEL_COUNT = ok c) : c.val = 8 := by
  unfold SECOND_LEVEL_COUNT at h
  rw [shl_ok h, bits_val]
  cases System.Platform.numBits_eq <;> simp [*]

/-- A head of a class above the requested one fits. -/
theorem head_fits {cap : Buffer T → Nat} {min : Nat} {B : Buffer T → Prop} {own : Nat → Buffer T} {s : State T}
    (I : Inv cap min B own (view s)) {need : Nat} (hn : 8 ≤ need) {c i : Usize} (hc : cls need < c.val)
    (hi : s.free_list_heads.index_usize c = ok i) :
    i.val = 0 ∨ (listed min (view s) i.val ∧ need ≤ ((view s).r i.val).size) := by
  have a := head_view s hi
  by_cases e : i.val = 0
  · exact .inl e
  · right
    have b := I.lists.head c.val (by rw [a]; exact e)
    rw [a] at b
    refine ⟨b.1, UzuSpec.Tlsf.higher_class_fits hn ?_ (lt_of_lt_of_eq hc b.2.1.symm)⟩
    have := I.core.size i.val b.1.1; omega

theorem find_free_ok {cap : Buffer T → Nat} {min : Nat} {B : Buffer T → Prop} {own : Nat → Buffer T} {s : State T}
    (I : Inv cap min B own (view s)) {need i : Usize} (hn : 8 ≤ need.val)
    (h : State.find_free_region s need = ok i) :
    i.val = 0 ∨ (listed min (view s) i.val ∧ need.val ≤ ((view s).r i.val).size) := by
  unfold State.find_free_region at h
  step1 h c hc
  have hc := free_list_index_ok hc hn
  step1 h o ho
  read h x hx
  split at h
  · rename_i e
    simp only [ok.injEq] at h; subst h
    have e : need.val ≤ x.size.val := by scalar_tac
    have a := head_view s ho
    have vx : (view s).r o.val = viewR x := viewV_of hx
    have sz : ((view s).r o.val).size = x.size.val := by rw [vx]; rfl
    have : o.val ≠ 0 := by
      intro e0; have := I.core.dsize; rw [← e0, sz] at this; omega
    right
    have b := I.lists.head c.val (by rw [a]; exact this)
    rw [a] at b
    exact ⟨b.1, by rw [sz]; exact e⟩
  · step1 h t ht
    have ht := usize_add ht
    have ht : t.val = c.val + 1 := by simpa using ht
    step1 h f hf
    have hf := shr_ok hf
    rw [bits_val] at hf
    step1 h k hk
    have hk := count_val hk
    step1 h k1 hk1
    have hk1 := usize_sub hk1
    have hk1 : k1.val = 7 := by simp at hk1; omega
    simp only [lift, Std.bind_ok] at h
    have hg : (t &&& k1).val = t.val % 8 := by
      rw [UScalar.val_and, hk1]; exact Nat.and_two_pow_sub_one_eq_mod _ 3
    step1 h m hm
    step1 h n hn'
    have hn' := shl_ok hn'
    split at h
    · rename_i e
      step1 h u hu
      have hu := shl_ok hu
      step1 h z hz
      have hz := tryMk_ok hz
      have hne : (m &&& n).val ≠ 0 := by
        intro e0; exact (bne_iff_ne.mp e) ((UScalar.eq_equiv _ _).mpr (e0.trans (by rfl)))
      have hlt := trailingZeros_lt (bits := 8) hne (by have := (m &&& n).hBounds; simpa using this)
      have hb := trailingZeros_bit hlt
      rw [← hz] at hb hlt
      rw [UScalar.val_and, Nat.testBit_and, hn', Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft] at hb
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hb
      have hge := hb.2.2.1
      refine head_fits I hn ?_ h
      rw [UScalar.val_or, cast_usize (by omega), hu, bits_val]
      have hsmall : f.val <<< 3 % 2 ^ UScalarTy.Usize.numBits = f.val <<< 3 := by
        apply Nat.mod_eq_of_lt
        have := t.hBounds
        rw [Nat.shiftLeft_eq]; omega
      rw [hsmall, ← Nat.shiftLeft_add_eq_or_of_lt (i := 3) (by omega), Nat.shiftLeft_eq]
      omega
    · step1 h n1 hn1
      have hn1 := shl_ok hn1
      split at h
      · simp only [ok.injEq] at h; subst h; exact .inl dummy_val
      · rename_i e
        step1 h z hz
        have hz := tryMk_ok hz
        have hne : (s.first_level_bitmap &&& n1).val ≠ 0 := by
          intro e0; exact e ((UScalar.eq_equiv _ _).mpr (by simpa using e0))
        have hlt := trailingZeros_lt (bits := 64) hne (by have := (s.first_level_bitmap &&& n1).hBounds; simpa using this)
        have hb := trailingZeros_bit hlt
        rw [← hz] at hb hlt
        rw [UScalar.val_and, Nat.testBit_and, hn1, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft] at hb
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hb
        have hge := hb.2.2.1
        have hgt : f.val < z.val := by
          rcases Nat.lt_or_ge f.val z.val with h1 | h1
          · exact h1
          · exfalso
            have e0 : z.val - f.val = 0 := by omega
            have := hb.2.2.2
            rw [e0] at this
            exact absurd this (by decide)
        have hzc := cast_usize (x := z) (by omega)
        step1 h m' hm'
        step1 h w hw
        step1 h u hu
        have hu := shl_ok hu
        refine head_fits I hn ?_ h
        rw [UScalar.val_or]
        refine lt_of_lt_of_le ?_ Nat.left_le_or
        rw [hu, bits_val, hzc, Nat.shiftLeft_eq]
        have hz8 : z.val * 2 ^ 3 < 2 ^ UScalarTy.Usize.numBits := by
          have : z.val < 64 := hlt
          refine lt_of_lt_of_le (show z.val * 2 ^ 3 < 2 ^ 32 by omega) (Nat.pow_le_pow_right (by decide) ?_)
          cases System.Platform.numBits_eq <;> simp [*]
        rw [Nat.mod_eq_of_lt hz8]
        omega

theorem find_empty_ok {cap : Buffer T → Nat} {min : Nat} {B : Buffer T → Prop} {own : Nat → Buffer T} {s : State T}
    (I : Inv cap min B own (view s)) {need i : Usize} (h : State.find_empty_backing_buffer s need = ok i) :
    i.val = 0 ∨ (empty (view s) i.val ∧ ((view s).r i.val).size = need.val) := by
  unfold State.find_empty_backing_buffer at h
  read h x hx
  rw [dummy_val] at hx
  have vx : (view s).r 0 = viewR x := viewV_of hx
  unfold State.find_empty_backing_buffer_loop at h
  refine loop_ok (fun c : Usize => c.val = 0 ∨ empty (view s) c.val)
    (fun i : Usize => i.val = 0 ∨ (empty (view s) i.val ∧ ((view s).r i.val).size = need.val)) ?_ ?_ h
  · intro c y hc hy
    unfold State.find_empty_backing_buffer_loop.body at hy
    have e0 : (c != DUMMY_REGION) = true ↔ c.val ≠ 0 := by
      rw [← dummy_val, bne_iff_ne, Ne, UScalar.eq_equiv]
    split at hy
    · rename_i e
      have e := e0.mp e
      have hc := hc.resolve_left e
      read hy z hz
      have vz : (view s).r c.val = viewR z := viewV_of hz
      split at hy
      · simp only [ok.injEq] at hy; subst hy
        have := (I.empties.prev c.val (.inr hc)).1
        rw [vz] at this; exact this
      · rename_i e1
        simp only [ok.injEq] at hy; subst hy
        right; refine ⟨hc, ?_⟩
        rw [vz]; have : z.size.val = need.val := by simpa using e1
        rw [← this]; rfl
    · rename_i e
      simp only [ok.injEq] at hy; subst hy
      left; by_contra hn; exact e (e0.mpr hn)
  · have := (I.empties.prev 0 (.inl rfl)).1
    rw [vx] at this; exact this

end UzuEngine.Allocator

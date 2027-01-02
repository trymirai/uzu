import UzuAir.Footprint.Check
/-! # A yes of the checker can be believed -/
namespace UzuAir.Footprint

/-! ## Combinations -/

theorem sumTerms_append (v : Nat → Nat) (l m : List (Int × Nat)) :
    sumTerms v (l ++ m) = sumTerms v l + sumTerms v m := by
  induction l with
  | nil => simp [sumTerms]
  | cons t l ih => simp only [List.cons_append, sumTerms, ih]; omega

theorem sumTerms_addTerm (v : Nat → Nat) (c : Int) (a : Nat) (l : List (Int × Nat)) :
    sumTerms v (addTerm c a l) = c * v a + sumTerms v l := by
  induction l with
  | nil => simp [addTerm, sumTerms]
  | cons t l ih =>
    obtain ⟨d, b⟩ := t
    unfold addTerm
    split
    · next h =>
      have : a = b := Nat.eq_of_beq_eq_true h
      subst this; simp only [sumTerms, Int.add_mul]; omega
    · split
      · simp [sumTerms]
      · simp only [sumTerms, ih]; omega

theorem sumTerms_addScaled (v : Nat → Nat) (k : Int) (l acc : List (Int × Nat)) :
    sumTerms v (addScaled k l acc) = k * sumTerms v l + sumTerms v acc := by
  induction l generalizing acc with
  | nil => simp [addScaled, sumTerms]
  | cons t l ih =>
    obtain ⟨c, a⟩ := t
    simp only [addScaled, ih, sumTerms_addTerm, sumTerms, Int.mul_add, Int.mul_assoc]; omega

theorem nonneg_iff {z : Int} : nonneg z = true ↔ 0 ≤ z := by
  cases z <;> simp [nonneg] <;> omega

theorem sumTerms_nonneg {v : Nat → Nat} {l : List (Int × Nat)} (h : allNonneg l = true) : 0 ≤ sumTerms v l := by
  induction l with
  | nil => simp [sumTerms]
  | cons t l ih =>
    simp only [allNonneg, Bool.and_eq_true, nonneg_iff] at h
    have := Int.mul_nonneg h.1 (Int.natCast_nonneg (v t.2))
    have := ih h.2
    simp only [sumTerms]; omega

def AllHold (v : Nat → Nat) (facts : List Lin) : Prop := ∀ f ∈ facts, f.eval v ≤ 0

theorem AllHold.nil {v : Nat → Nat} : AllHold v [] := by simp [AllHold]

theorem AllHold.snoc {v : Nat → Nat} {facts : List Lin} {f : Lin} (h : AllHold v facts) (hf : f.eval v ≤ 0) :
    AllHold v (facts ++ [f]) := by
  intro g hg
  rcases List.mem_append.1 hg with hg | hg
  · exact h g hg
  · rw [List.mem_singleton.1 hg]; exact hf

theorem total_le {v : Nat → Nat} {facts : List Lin} (h : AllHold v facts) :
    ∀ {l : List (Nat × Nat)} {t : Lin}, total facts l = some t → t.eval v ≤ 0
  | [], t, e => by simp only [total, Option.some.injEq] at e; subst e; simp [Lin.eval, sumTerms]
  | (l, j) :: r, t, e => by
    unfold total at e
    split at e
    · next f s hf hs =>
      have h1 := h f (List.mem_of_getElem? hf)
      have h2 := total_le h hs
      simp only [Option.some.injEq] at e
      subst e
      have h3 : (l : Int) * f.eval v ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (Int.natCast_nonneg l) h1
      simp only [Lin.eval, Int.mul_add] at h1 h2 h3 ⊢
      rw [sumTerms_addScaled]; omega
    · simp at e

theorem Comb.proves_sound {v : Nat → Nat} {facts : List Lin} {c : Comb} {goal : Lin} (h : AllHold v facts)
    (hc : c.proves facts goal = true) : goal.eval v ≤ 0 := by
  unfold Comb.proves at hc
  split at hc
  · next k t _ ht =>
    have h1 := total_le h ht
    simp only [Bool.and_eq_true, nonneg_iff] at hc
    have h2 := sumTerms_nonneg (v := v) hc.2
    rw [sumTerms_addScaled] at h2
    have h3 := hc.1
    have e : Int.negOfNat (k + 1) = -((k : Int) + 1) := by simp [Int.negOfNat]; rfl
    rw [e] at h2 h3
    simp only [Lin.eval] at h1 ⊢
    have h4 : ((k : Int) + 1) * (goal.const + sumTerms v goal.terms) ≤ 0 := by
      rw [Int.mul_add]
      rw [Int.neg_mul] at h2 h3
      omega
    by_cases hp : goal.const + sumTerms v goal.terms ≤ 0
    · exact hp
    · exfalso
      have : 0 < ((k : Int) + 1) * (goal.const + sumTerms v goal.terms) := Int.mul_pos (by omega) (by omega)
      omega
  · simp at hc

theorem provesAll_sound {v : Nat → Nat} {facts : List Lin} (h : AllHold v facts) :
    ∀ {cs : List Comb} {gs : List Lin}, provesAll facts cs gs = true → AllHold v gs
  | [], [], _ => AllHold.nil
  | c :: cs, g :: gs, e => by
    simp only [provesAll, Bool.and_eq_true] at e
    intro f hf
    rcases List.mem_cons.1 hf with rfl | hf
    · exact Comb.proves_sound h e.1
    · exact provesAll_sound h e.2 f hf
  | [], _ :: _, e => by simp [provesAll] at e
  | _ :: _, [], e => by simp [provesAll] at e

/-! ## Reading the small facts -/

section
variable {v : Nat → Nat} {a b x : Nat} {c : Int}

theorem atMost_iff : (atMost a c).eval v ≤ 0 ↔ (v a : Int) ≤ c := by
  simp only [atMost, Lin.eval, sumTerms]; omega
theorem atLeast_iff : (atLeast a c).eval v ≤ 0 ↔ c ≤ (v a : Int) := by
  simp only [atLeast, Lin.eval, sumTerms]; omega
theorem below_iff : (below a b c).eval v ≤ 0 ↔ (v a : Int) + c ≤ v b := by
  simp only [below, Lin.eval, sumTerms]; omega
theorem same_iff : AllHold v (same x a c) ↔ (v x : Int) = v a + c := by
  simp only [same, AllHold, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Lin.eval, sumTerms]
  omega
end

theorem allHold_cons {v : Nat → Nat} {f : Lin} {l : List Lin} : AllHold v (f :: l) ↔ f.eval v ≤ 0 ∧ AllHold v l := by
  simp [AllHold]

theorem litOf_eq {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {i n : Nat} (h : litOf P i = some n) : v i = n := by
  unfold litOf at h
  split at h
  · next m hm => simp only [Option.some.injEq] at h; subst h; exact hP i _ hm
  · simp at h

/-! ## Divisibility -/

def DivsHold (v : Nat → Nat) (D : Divs) : Prop := ∀ d ∈ D, d.2 ∣ v d.1

theorem dvd_mod_two_pow {t w x : Nat} (h : t ≤ w) (hx : 2 ^ t ∣ x) : 2 ^ t ∣ x % 2 ^ w :=
  (Nat.dvd_mod_iff (Nat.pow_dvd_pow 2 h)).2 hx

theorem dvd_and_left {t x y : Nat} (h : 2 ^ t ∣ x) : 2 ^ t ∣ x &&& y := by
  rw [Nat.dvd_iff_mod_eq_zero] at h ⊢
  rw [Nat.and_mod_two_pow, h, Nat.zero_and]

theorem dvd_and_right {t x y : Nat} (h : 2 ^ t ∣ y) : 2 ^ t ∣ x &&& y := by
  rw [Nat.and_comm]; exact dvd_and_left h

theorem dvd_or {t x y : Nat} (h : 2 ^ t ∣ x) (h' : 2 ^ t ∣ y) : 2 ^ t ∣ x ||| y := by
  rw [Nat.dvd_iff_mod_eq_zero] at h h' ⊢
  rw [Nat.or_mod_two_pow, h, h', Nat.zero_or]

theorem dvd_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {D : Divs} (hD : DivsHold v D) :
    ∀ {fuel i t : Nat}, dvd P D fuel i t = true → 2 ^ t ∣ v i
  | 0, _, _, h => by simp [dvd] at h
  | fuel + 1, i, t, h => by
    have ih := fun {i t : Nat} => @dvd_sound v P hP D hD fuel i t
    unfold dvd at h
    simp only [Bool.or_eq_true] at h
    rcases h with (h | h) | h
    · rw [Nat.eq_of_beq_eq_true h]; simp
    · obtain ⟨d, hd, h⟩ := List.any_eq_true.1 h
      simp only [Bool.and_eq_true] at h
      rw [← Nat.eq_of_beq_eq_true h.1]
      exact Nat.dvd_trans (Nat.dvd_of_mod_eq_zero (Nat.eq_of_beq_eq_true h.2)) (hD d hd)
    · split at h
      · next n hn => rw [show v i = n from hP i _ hn]; exact Nat.dvd_of_mod_eq_zero (Nat.eq_of_beq_eq_true h)
      · next a hn => rw [show v i = v a from hP i _ hn]; exact ih h
      · next w a b hn =>
        have hh := hP i _ hn
        split at h
        · next c hc =>
          rw [hn] at h
          simp only [Bool.and_eq_true, Bool.or_eq_true] at h
          obtain ⟨_, _, hh⟩ := hh
          have hw := Nat.le_of_ble_eq_true h.1.2
          have hcw : ¬ w ≤ v b := by
            rw [litOf_eq hP hc]; simpa [Nat.blt_eq] using h.1.1
          · rw [hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right hcw])]
            apply dvd_mod_two_pow hw
            rw [litOf_eq hP hc]
            rcases h.2 with h2 | h2
            · exact Nat.dvd_trans (Nat.pow_dvd_pow 2 (Nat.le_of_ble_eq_true h2)) (Nat.dvd_mul_left _ _)
            · have := Nat.mul_dvd_mul (ih h2) (Nat.dvd_refl (2 ^ c))
              rw [← Nat.pow_add] at this
              exact Nat.dvd_trans (Nat.pow_dvd_pow 2 (by omega)) this
        · simp at h
      · next w a b hn =>
        obtain ⟨_, _, hh⟩ := hP i _ hn
        rw [hh _ rfl]
        rcases Bool.or_eq_true _ _ ▸ h with h | h
        · exact dvd_and_right (ih h)
        · exact dvd_and_left (ih h)
      · next w a b hn =>
        obtain ⟨_, _, hh⟩ := hP i _ hn
        rw [hh _ rfl]
        simp only [Bool.and_eq_true] at h
        exact dvd_or (ih h.1) (ih h.2)
      · next w a b hn =>
        obtain ⟨_, _, hh⟩ := hP i _ hn
        rw [hh _ rfl]
        simp only [Bool.and_eq_true] at h
        exact dvd_mod_two_pow (Nat.le_of_ble_eq_true h.1.1) (Nat.dvd_add (ih h.1.2) (ih h.2))
      · next w a b hn =>
        obtain ⟨_, _, hh⟩ := hP i _ hn
        rw [hh _ rfl]
        simp only [Bool.and_eq_true, Bool.or_eq_true] at h
        apply dvd_mod_two_pow (Nat.le_of_ble_eq_true h.1)
        rcases h.2 with h | h
        · exact Nat.dvd_mul_right_of_dvd (ih h) _
        · exact Nat.dvd_mul_left_of_dvd (ih h) _
      · next w w' a hn =>
        obtain ⟨_, hh⟩ := hP i _ hn
        rw [hh]
        simp only [Bool.and_eq_true] at h
        exact dvd_mod_two_pow (Nat.le_of_ble_eq_true h.1) (ih h.2)
      · next a d w hn =>
        have hh := hP i _ hn
        simp only [Bool.and_eq_true] at h
        have hd := Nat.dvd_of_mod_eq_zero (Nat.eq_of_beq_eq_true h.1.2)
        rcases hh with hh | ⟨j, hh⟩ <;> rw [hh]
        · exact ih h.2
        · exact dvd_mod_two_pow (Nat.le_of_ble_eq_true h.1.1) (Nat.dvd_add (ih h.2) (Nat.dvd_mul_left_of_dvd hd _))
      · simp at h

/-! ## What a node says -/

theorem toSigned_small {w x : Nat} (hw : 0 < w) (h : x ≤ 2 ^ (w - 1) - 1) : toSigned w x = x := by
  have : 2 ^ w = 2 * 2 ^ (w - 1) := by rw [← Nat.pow_succ']; congr 1; omega
  have := Nat.two_pow_pos (w - 1)
  unfold toSigned
  rw [ite_eq_left]
  omega

theorem toSigned_large {w x : Nat} (hw : 0 < w) (h : 2 ^ (w - 1) ≤ x) : toSigned w x = (x : Int) - 2 ^ w := by
  have : 2 ^ w = 2 * 2 ^ (w - 1) := by rw [← Nat.pow_succ']; congr 1; omega
  unfold toSigned
  rw [ite_eq_right]
  omega

theorem toBits_nat {w x : Nat} (h : x < 2 ^ w) : toBits w (x : Int) = x := by
  unfold toBits
  rw [show ((2 : Int) ^ w) = ((2 ^ w : Nat) : Int) by simp, ← Int.natCast_emod, Int.toNat_natCast, Nat.mod_eq_of_lt h]

theorem half_lt {w : Nat} (hw : 0 < w) : 2 ^ (w - 1) - 1 < 2 ^ w := by
  have := Nat.pow_le_pow_right (n := 2) (by omega) (show w - 1 ≤ w by omega)
  have := Nat.two_pow_pos (w - 1)
  omega

theorem count_lt {a d k w j : Nat} (hak : a < k) (hm : (k - a) % d = 0) (hk : k < 2 ^ w)
    (h : ∀ i < j, (a + (i + 1) * d) % 2 ^ w ≠ k) : a + j * d + d ≤ k := by
  obtain ⟨q, hq⟩ := Nat.dvd_of_mod_eq_zero hm
  have hq0 : 0 < q := by
    rcases Nat.eq_zero_or_pos q with h0 | h0
    · subst h0; omega
    · exact h0
  have hjq : j < q := by
    rcases Nat.lt_or_ge j q with h1 | h1
    · exact h1
    · exfalso
      apply h (q - 1) (by omega)
      rw [show q - 1 + 1 = q by omega, Nat.mul_comm, ← hq, show a + (k - a) = k by omega, Nat.mod_eq_of_lt hk]
  have : (j + 1) * d ≤ q * d := Nat.mul_le_mul_right d hjq
  rw [Nat.mul_comm q d, ← hq, Nat.add_mul] at this
  omega

theorem shl_back {w c y : Nat} (hc : c + 1 < w) (h : y ≤ 2 ^ (w - 1 - c) - 1) :
    y * 2 ^ c ≤ 2 ^ (w - 1) - 1 ∧ y * 2 ^ c / 2 ^ c = y := by
  have h1 := Nat.two_pow_pos (w - 1 - c)
  have h2 := Nat.two_pow_pos c
  have h3 : (y + 1) * 2 ^ c ≤ 2 ^ (w - 1 - c) * 2 ^ c := Nat.mul_le_mul_right _ (by omega)
  rw [← Nat.pow_add, show w - 1 - c + c = w - 1 by omega, Nat.add_mul] at h3
  exact ⟨by omega, Nat.mul_div_cancel _ h2⟩

theorem le_mask {x n t : Nat} (h : x ≤ n) (hd : 2 ^ t ∣ x) : x ≤ n / 2 ^ t * 2 ^ t := by
  obtain ⟨q, rfl⟩ := hd
  have : q ≤ n / 2 ^ t := (Nat.le_div_iff_mul_le (Nat.two_pow_pos t)).2 (by rw [Nat.mul_comm]; exact h)
  rw [Nat.mul_comm]; exact Nat.mul_le_mul_right _ this

theorem or_eq_add {x y t : Nat} (h : 2 ^ t ∣ x) (hy : y < 2 ^ t) : x ||| y = x + y := by
  obtain ⟨q, rfl⟩ := h
  exact (Nat.two_pow_add_eq_or_of_lt hy q).symm

theorem dvd_le_sub {x n k : Nat} (hx : k ∣ x) (hn : k ∣ n) (h : x < n) : x ≤ n - k := by
  obtain ⟨p, rfl⟩ := hx
  obtain ⟨q, rfl⟩ := hn
  have : p < q := Nat.lt_of_mul_lt_mul_left h
  have : k * (p + 1) ≤ k * q := Nat.mul_le_mul_left k this
  rw [Nat.mul_add] at this; omega

/-- A capped alternative obeys the bound because its own conditions hold. -/
theorem capped_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {n a : Nat} {cs : List (Nat × Bool)}
    (h : capped P n a cs = true) (hc : ∀ g ∈ cs, Truth v g) : v a ≤ n := by
  obtain ⟨g, hg, h⟩ := List.any_eq_true.1 h
  have ht := hc g hg
  simp only [Bool.and_eq_true] at h
  obtain ⟨h1, h⟩ := h
  split at h
  · next w x y hn =>
    obtain ⟨_, _, hv⟩ := hP _ _ hn
    simp only [Bool.and_eq_true] at h
    obtain ⟨h2, h⟩ := h
    split at h
    · next c hl =>
      rw [Truth, h1, hv] at ht
      have := litOf_eq hP hl
      have hlt : v x < v y := by simpa [Pred.eval, Cmp.eval] using ht
      have := Nat.le_of_ble_eq_true h
      rw [Nat.eq_of_beq_eq_true h2] at hlt
      omega
    · simp at h
  · simp at h

theorem isBin_eq {P : List Node} {i : Nat} {op : Bin} {a b : Nat} (h : isBin P i op a b = true) :
    P[i]? = some (.bin (.ir op) 32 a b) := by
  unfold isBin at h
  split at h
  · next op' w a' b' e =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := h
    rw [e, h1, Nat.eq_of_beq_eq_true h2, Nat.eq_of_beq_eq_true h3, Nat.eq_of_beq_eq_true h4]
  · simp at h

/-- The arithmetic of the bands: with `p` panels and `b` columns, group `n < p * b` lies in the band that starts at
panel `2 * k`. -/
theorem band_bounds {p b n k : Nat} (hb : 0 < b) (hn : n < p * b) (hk : k = n / (b * 2)) :
    k * 2 < p ∧ k * 2 * b ≤ n ∧ (n - k * 2 * b) / min 2 (p - k * 2) < b ∧
      (n - k * 2 * b) % min 2 (p - k * 2) + k * 2 < p := by
  have e : k * 2 * b = b * 2 * k := by rw [Nat.mul_assoc, Nat.mul_comm 2 b, Nat.mul_comm]
  have h1 : k * 2 * b ≤ n := by rw [e, hk]; exact Nat.mul_div_le _ _
  have h2 : n < k * 2 * b + b * 2 := by
    have := Nat.lt_mul_div_succ n (show 0 < b * 2 by omega)
    rw [← hk, Nat.mul_add] at this
    omega
  have h3 : k * 2 < p := Nat.lt_of_mul_lt_mul_right (Nat.lt_of_le_of_lt h1 hn)
  refine ⟨h3, h1, ?_, ?_⟩
  · rcases Nat.lt_or_ge (k * 2 + 1) p with h | h
    · rw [Nat.min_eq_left (by omega)]; omega
    · rw [show p = k * 2 + 1 by omega, Nat.add_mul] at hn
      rw [show min 2 (p - k * 2) = 1 by omega, Nat.div_one]; omega
  · have := Nat.mod_lt (n - k * 2 * b) (show 0 < min 2 (p - k * 2) by omega)
    omega

theorem band_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {g : Band} (h : g.holds P = true)
    (hx : v g.x + 1 ≤ v g.panels) (hy : v g.y + 1 ≤ v g.columns) (hc : v g.columns ≤ 2 ^ 31 - 1) :
    0 < v g.width ∧ v g.rest / v g.width < v g.columns ∧ v g.rest % v g.width + v g.first < v g.panels := by
  simp only [Band.holds, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩ := h
  obtain ⟨n1, _, h1⟩ := hP _ _ (isBin_eq h1)
  obtain ⟨_, _, h2⟩ := hP _ _ (isBin_eq h2)
  obtain ⟨_, _, h3⟩ := hP _ _ (isBin_eq h3)
  obtain ⟨p1, _, h4⟩ := hP _ _ (isBin_eq h4)
  obtain ⟨_, _, h5⟩ := hP _ _ (isBin_eq h5)
  obtain ⟨_, _, h6⟩ := hP _ _ (isBin_eq h6)
  obtain ⟨_, _, h7⟩ := hP _ _ (isBin_eq h7)
  obtain ⟨_, _, h8⟩ := hP _ _ (isBin_eq h8)
  obtain ⟨_, _, h9⟩ := hP _ _ (isBin_eq h9)
  have h10 := litOf_eq hP h10
  have h11 := litOf_eq hP h11
  have h1 : v g.rest = (v g.number + 2 ^ 32 - v g.before) % 2 ^ 32 := h1 _ rfl
  have h2 : v g.width = min (v g.two) (v g.left) := h2 _ rfl
  have h3 : v g.number = (v g.line + v g.x) % 2 ^ 32 := h3 _ rfl
  have h4 : v g.line = v g.panels * v g.y % 2 ^ 32 := h4 _ rfl
  have h5 : v g.before = v g.first * v g.columns % 2 ^ 32 := h5 _ rfl
  have h6 := h6 (v g.half * 2 % 2 ^ 32) (by simp [Op.eval, Bin.eval, h10])
  have h8 := h8 (v g.columns * 2 % 2 ^ 32) (by simp [Op.eval, Bin.eval, h10])
  have h9 : v g.left = (v g.panels + 2 ^ 32 - v g.first) % 2 ^ 32 := h9 _ rfl
  rw [Nat.mod_eq_of_lt (by omega)] at h8
  have h7 := h7 _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
  rw [h8] at h7
  have hn : v g.number < v g.panels * v g.columns := by
    have a1 := Nat.mod_le (v g.line + v g.x) (2 ^ 32)
    have a2 := Nat.mod_le (v g.panels * v g.y) (2 ^ 32)
    have a3 := Nat.mul_le_mul_left (v g.panels) hy
    rw [Nat.mul_add] at a3
    omega
  have hb := band_bounds (by omega) hn h7
  have hl : v g.half * 2 ≤ v g.half * 2 * v g.columns := Nat.le_mul_of_pos_right _ (by omega)
  rw [Nat.mod_eq_of_lt (by omega)] at h6
  rw [h6, Nat.mod_eq_of_lt (by omega)] at h5
  have h1' : v g.rest = v g.number - v g.half * 2 * v g.columns := by
    rw [h1, h5, show v g.number + 2 ^ 32 - v g.half * 2 * v g.columns
      = (v g.number - v g.half * 2 * v g.columns) + 2 ^ 32 by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  have h9' : v g.left = v g.panels - v g.half * 2 := by
    rw [h9, h6, show v g.panels + 2 ^ 32 - v g.half * 2 = (v g.panels - v g.half * 2) + 2 ^ 32 by omega,
      Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  rw [h11, h9'] at h2
  rw [h1', h2, h6]
  exact ⟨by omega, hb.2.2.1, hb.2.2.2⟩

theorem rule_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {D : Divs} (hD : DivsHold v D) {i : Nat}
    {r : Rule} {need concl : List Lin} (h : rule P D i r = some (need, concl)) (hn : AllHold v need) :
    AllHold v concl := by
  unfold rule at h
  split at h
  · -- lit
    next n e =>
    have hh : v i = n := hP i _ e
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atMost_iff, atLeast_iff]
    exact ⟨by omega, by omega, AllHold.nil⟩
  · -- copy
    next a e =>
    have hh : v i = v a := hP i _ e
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    rw [same_iff]; omega
  · -- sel
    next c a b n e =>
    have hh : v i = if v c ≠ 0 then v a else v b := hP i _ e
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atMost_iff] at hn ⊢
    refine ⟨?_, AllHold.nil⟩
    rw [hh]; split <;> omega
  · -- phi
    next alts n e =>
    obtain ⟨alt, ha, hc, hh⟩ := hP i _ e
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atMost_iff]
    refine ⟨?_, AllHold.nil⟩
    rw [hh]
    by_cases hcap : capped P n alt.2 alt.1 = true
    · have := capped_sound hP hcap hc; omega
    · exact atMost_iff.1 (hn _ (List.mem_map.2 ⟨alt, List.mem_filter.2 ⟨ha, by simpa using hcap⟩, rfl⟩))
  · -- count
    next a d k w stop e =>
    obtain ⟨j, hh, h1, _⟩ := hP i _ e
    split at h
    · next hc =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      have := count_lt hc.1 hc.2.2.1 hc.2.2.2 h1
      have hlt := hc.2.2.2
      simp only [allHold_cons, atMost_iff]
      refine ⟨?_, AllHold.nil⟩
      rw [hh, Nat.mod_eq_of_lt (by omega)]; omega
    · simp at h
  · -- count, until
    next a d k w stop u e =>
    obtain ⟨j, hh, h1, h2⟩ := hP i _ e
    split at h
    · next hc =>
      obtain ⟨rfl, rfl, hk, hw, hu⟩ := hc
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      have hj := count_lt hk (by omega) hw h1
      have hu := h2 u (by simpa using hu)
      have hx : v i = j := by rw [hh, Nat.mod_eq_of_lt (by omega)]; omega
      simp only [allHold_cons, below_iff]
      refine ⟨?_, AllHold.nil⟩
      rcases Nat.lt_or_ge (v u) j with h3 | h3
      · exfalso
        apply hu _ h3
        rw [Nat.mod_eq_of_lt (by omega)]; omega
      · omega
    · simp at h
  · -- trunc
    next w w' a e =>
    obtain ⟨_, hh⟩ := hP i _ e
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atMost_iff] at hn
    have := Nat.two_pow_pos w'
    rw [Nat.mod_eq_of_lt (by omega)] at hh
    rw [same_iff]; omega
  · next w w' a e =>
    obtain ⟨_, hh⟩ := hP i _ e
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atMost_iff]
    have := Nat.mod_lt (v a) (Nat.two_pow_pos w')
    exact ⟨by omega, AllHold.nil⟩
  · next w w' a e =>
    obtain ⟨hlt, hh⟩ := hP i _ e
    split at h
    · next hw =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, atLeast_iff] at hn
      have h1 := Nat.pow_le_pow_right (n := 2) (by omega) hw
      have h2 := Nat.two_pow_pos w'
      obtain ⟨q, hq⟩ : 2 ^ w' ∣ 2 ^ w - 2 ^ w' :=
        Nat.dvd_sub (Nat.pow_dvd_pow 2 hw) (Nat.dvd_refl _)
      have h3 : v a = (v a - (2 ^ w - 2 ^ w')) + 2 ^ w' * q := by omega
      rw [h3, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)] at hh
      rw [same_iff]; omega
    · simp at h
  · -- sext
    next w w' a e =>
    obtain ⟨_, hh⟩ := hP i _ e
    split at h
    · next hw =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, atMost_iff] at hn
      have h1 := Nat.pow_le_pow_right (n := 2) (by omega) hw.2
      have h2 := half_lt hw.1
      rw [toSigned_small hw.1 (by omega), toBits_nat (by omega)] at hh
      rw [same_iff]; omega
    · simp at h
  · next w w' a e =>
    obtain ⟨hlt, hh⟩ := hP i _ e
    split at h
    · next hw =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, atLeast_iff] at hn
      have h1 := Nat.pow_le_pow_right (n := 2) (by omega) hw.2
      rw [toSigned_large hw.1 (by omega)] at hh
      have h3 : toBits w' ((v a : Int) - 2 ^ w) = v a + 2 ^ w' - 2 ^ w := by
        unfold toBits
        have : ((v a : Int) - 2 ^ w) % 2 ^ w' = ((v a + 2 ^ w' - 2 ^ w : Nat) : Int) := by
          have h5 : ((2 : Int) ^ w) = ((2 ^ w : Nat) : Int) := by simp
          have h6 : ((2 : Int) ^ w') = ((2 ^ w' : Nat) : Int) := by simp
          rw [← Int.add_emod_right, Int.emod_eq_of_lt] <;> omega
        rw [this, Int.toNat_natCast]
      rw [h3] at hh
      have h4 : ((2 : Int) ^ w) = ((2 ^ w : Nat) : Int) := by simp
      rw [same_iff]; omega
    · simp at h
  · -- add
    next w a b e =>
    obtain ⟨_, _, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, Lin.eval, sumTerms] at hn ⊢
    have := Nat.two_pow_pos w
    rw [Nat.mod_eq_of_lt (by omega)] at hh
    exact ⟨by omega, by omega, AllHold.nil⟩
  · -- sub
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, below_iff] at hn
    simp only [allHold_cons, Lin.eval, sumTerms]
    rw [show v a + 2 ^ w - v b = (v a - v b) + 2 ^ w by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)] at hh
    exact ⟨by omega, by omega, AllHold.nil⟩
  · next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, below_iff] at hn
    simp only [allHold_cons, Lin.eval, sumTerms]
    rw [Nat.mod_eq_of_lt (by omega)] at hh
    exact ⟨by omega, by omega, AllHold.nil⟩
  · -- mul
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, Lin.eval, sumTerms] at hn ⊢
      have := Nat.two_pow_pos w
      have h3 : v a * v b = c * v a := by rw [hc, Nat.mul_comm]
      have h4 : ((c * v a : Nat) : Int) = (c : Int) * v a := by simp
      rw [h3, Nat.mod_eq_of_lt (by omega)] at hh
      rw [Int.neg_mul]
      exact ⟨by omega, by omega, AllHold.nil⟩
    · simp at h
  · next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atMost_iff] at hn ⊢
    rw [show v a = 0 by omega] at hh
    exact ⟨by simp [hh], AllHold.nil⟩
  · next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atMost_iff] at hn ⊢
    rw [show v b = 0 by omega] at hh
    exact ⟨by simp [hh], AllHold.nil⟩
  · next w a b _ e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atMost_iff, below_iff] at hn ⊢
    have h3 : v a * v b ≤ v a * 1 := Nat.mul_le_mul_left _ (by omega)
    have h4 := Nat.mod_le (v a * v b) (2 ^ w)
    exact ⟨by omega, AllHold.nil⟩
  · -- shl
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, Lin.eval, sumTerms] at hn ⊢
        have := Nat.two_pow_pos w
        have h3 : v a * 2 ^ v b = 2 ^ c * v a := by rw [hc, Nat.mul_comm]
        have h4 : ((2 ^ c * v a : Nat) : Int) = ((2 ^ c : Nat) : Int) * v a := Int.natCast_mul _ _
        rw [h3, Nat.mod_eq_of_lt (by omega)] at hh
        rw [Int.neg_mul]
        exact ⟨by omega, by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · -- lshr
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, Lin.eval, sumTerms]
        have h3 := Nat.mul_div_le (v a) (2 ^ c)
        have h4 : ((2 ^ c * v i : Nat) : Int) = ((2 ^ c : Nat) : Int) * v i := Int.natCast_mul _ _
        rw [hc] at hh
        rw [← hh] at h3
        exact ⟨by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, Lin.eval, sumTerms]
        have h3 := Nat.lt_mul_div_succ (v a) (Nat.two_pow_pos c)
        rw [Nat.mul_add] at h3
        rw [hc] at hh
        have h4 : ((2 ^ c * v i : Nat) : Int) = ((2 ^ c : Nat) : Int) * v i := Int.natCast_mul _ _
        rw [← hh] at h3
        rw [Int.neg_mul]
        exact ⟨by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · -- wrap
    next op w a b _ _ e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    split at h
    · -- lshr of shl
      next w' y b' c e1 e2 _ _ =>
      obtain ⟨_, _, hy⟩ := hP a _ e1
      have hc := litOf_eq hP e2
      split at h
      · next hw =>
        obtain ⟨rfl, rfl, hw⟩ := hw
        have hy := hy _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
        have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff] at hn
        have h3 := shl_back hw (y := v y) (by omega)
        have h4 := half_lt (w := w') (by omega)
        rw [hc, Nat.mod_eq_of_lt (by omega)] at hy
        rw [hc, hy, h3.2] at hh
        rw [same_iff]; omega
      · simp at h
    · -- ashr of shl
      next w' y b' c e1 e2 _ _ =>
      obtain ⟨_, _, hy⟩ := hP a _ e1
      have hc := litOf_eq hP e2
      split at h
      · next hw =>
        obtain ⟨rfl, rfl, hw⟩ := hw
        have hy := hy _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
        have hh := hh _ (by simp only [Op.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff] at hn
        have h3 := shl_back hw (y := v y) (by omega)
        have h4 := half_lt (w := w') (by omega)
        rw [hc, Nat.mod_eq_of_lt (by omega)] at hy
        rw [hc, hy, toSigned_small (by omega) h3.1, show ((2 : Int) ^ c) = ((2 ^ c : Nat) : Int) by simp,
          ← Int.natCast_ediv, h3.2, toBits_nat] at hh
        · rw [same_iff]; omega
        · have := Nat.le_mul_of_pos_right (v y) (Nat.two_pow_pos c)
          omega
      · simp at h
    · -- smin
      split at h
      · next hw =>
        have hh := hh _ rfl
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff, atLeast_iff] at hn
        have h3 := Nat.two_pow_pos (w - 1)
        rw [toSigned_small hw (by omega), toSigned_large hw (by omega), ite_eq_right] at hh
        · rw [same_iff]; omega
        · have : ((2 : Int) ^ w) = ((2 ^ w : Nat) : Int) := by simp
          omega
      · simp at h
    · -- usubSat
      have hh : v i = v a - v b := hh _ rfl
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, atLeast_iff] at hn
      simp only [allHold_cons, Lin.eval, sumTerms]
      exact ⟨by omega, AllHold.nil⟩
    · -- add
      have hh := hh _ rfl
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, Lin.eval, sumTerms] at hn ⊢
      rw [show v a + v b = (v a + v b - 2 ^ w) + 2 ^ w by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)] at hh
      exact ⟨by omega, by omega, AllHold.nil⟩
    · simp at h
  · -- and
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    have := Nat.and_le_left (n := v a) (m := v b)
    have := Nat.and_le_right (n := v a) (m := v b)
    simp only [allHold_cons, below_iff]
    exact ⟨by omega, by omega, AllHold.nil⟩
  · next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff] at hn
        have h3 := Nat.two_pow_pos (c + 1).log2
        rw [hc, show c = 2 ^ (c + 1).log2 - 1 by omega, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega)] at hh
        simp only [allHold_cons, below_iff]
        exact ⟨by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · next w a b n t e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff] at hn
        have h3 := Nat.and_le_left (n := v a) (m := v b)
        have h4 := le_mask (x := v i) (n := n) (t := t) (by omega)
          (by rw [hh, hc]; exact dvd_and_right (Nat.dvd_of_mod_eq_zero hw))
        simp only [allHold_cons, atMost_iff]
        exact ⟨by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · -- or
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    have := Nat.or_le_add (a := v a) (b := v b)
    simp only [allHold_cons, Lin.eval, sumTerms]
    exact ⟨by omega, AllHold.nil⟩
  · next w a b t swap e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    split at h
    · next hd =>
      have hd := dvd_sound hP hD hd
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, atMost_iff] at hn
      simp only [allHold_cons, Lin.eval, sumTerms]
      have h3 := Nat.two_pow_pos t
      refine ⟨?_, AllHold.nil⟩
      cases swap
      · simp only [Bool.cond_false] at hd hn
        rw [or_eq_add hd (by omega)] at hh; omega
      · simp only [Bool.cond_true] at hd hn
        rw [Nat.or_comm, or_eq_add hd (by omega)] at hh; omega
    · simp at h
  · -- umin
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, below_iff]
    exact ⟨by omega, by omega, AllHold.nil⟩
  · -- smin
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh := hh _ rfl
    split at h
    · next hw =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, atMost_iff] at hn
      have h3 := Nat.two_pow_pos (w - 1)
      rw [toSigned_small hw (by omega), toSigned_small hw (by omega)] at hh
      simp only [allHold_cons, below_iff]
      refine ⟨?_, ?_, AllHold.nil⟩ <;> rw [hh] <;> split <;> omega
    · simp at h
  · -- usubSat
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    have hh : v i = v a - v b := hh _ rfl
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, below_iff]
    exact ⟨by omega, AllHold.nil⟩
  · -- srem
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        have hh := hh _ (by simp only [Op.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff] at hn
        have h3 := Nat.two_pow_pos (w - 1)
        have h4 := Nat.mod_lt (v a) hw.1
        have h5 := Nat.mod_le (v a) c
        rw [hc, toSigned_small hw.2.1 (by omega), toSigned_small hw.2.1 (by omega), ← Int.ofNat_tmod,
          toBits_nat (by omega)] at hh
        simp only [allHold_cons, below_iff, atMost_iff]
        exact ⟨by omega, by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · next w a b n t e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        have hh := hh _ (by simp only [Op.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff] at hn
        have h3 := Nat.two_pow_pos (w - 1)
        have h4 := Nat.mod_lt (v a) hw.1
        have h5 := Nat.mod_le (v a) c
        have hd := dvd_sound hP hD hw.2.2.2.2
        have hcd := Nat.dvd_of_mod_eq_zero hw.2.2.2.1
        have h6 := dvd_le_sub ((Nat.dvd_mod_iff hcd).2 hd) hcd h4
        rw [hc, toSigned_small hw.2.1 (by omega), toSigned_small hw.2.1 (by omega), ← Int.ofNat_tmod,
          toBits_nat (by omega)] at hh
        simp only [allHold_cons, atMost_iff]
        exact ⟨by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · -- sdiv
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        have hh := hh _ (by simp only [Op.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff] at hn
        have h3 := Nat.two_pow_pos (w - 1)
        have h5 := Nat.div_le_self (v a) c
        rw [hc, toSigned_small hw.2.1 (by omega), toSigned_small hw.2.1 (by omega), ← Int.ofNat_tdiv,
          toBits_nat (by omega)] at hh
        simp only [allHold_cons, below_iff]
        exact ⟨by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · -- urem
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    split at h
    · next c hc =>
      have hc := litOf_eq hP hc
      split at h
      · next hw =>
        have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        have h4 := Nat.mod_lt (v a) hw
        rw [hc] at hh
        simp only [allHold_cons, atMost_iff]
        exact ⟨by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atLeast_iff] at hn
    have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
    have h5 := Nat.mod_lt (v a) (show 0 < v b by omega)
    simp only [allHold_cons, below_iff]
    exact ⟨by omega, AllHold.nil⟩
  · -- band
    next w a b g e =>
    obtain ⟨_, _, hh⟩ := hP i _ e
    split at h
    · next hg =>
      simp only [Bool.and_eq_true] at hg
      obtain ⟨⟨⟨hg, _⟩, ha⟩, hb⟩ := hg
      obtain rfl := Nat.eq_of_beq_eq_true ha
      obtain rfl := Nat.eq_of_beq_eq_true hb
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, atMost_iff, below_iff] at hn
      obtain ⟨h3, h4, h5⟩ := band_sound hP hg (by omega) (by omega) (by omega)
      have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
      simp only [allHold_cons, Lin.eval, sumTerms]
      exact ⟨by omega, AllHold.nil⟩
    · simp at h
  · next w a b g e =>
    obtain ⟨_, _, hh⟩ := hP i _ e
    split at h
    · next hg =>
      simp only [Bool.and_eq_true] at hg
      obtain ⟨⟨⟨hg, _⟩, ha⟩, hb⟩ := hg
      obtain rfl := Nat.eq_of_beq_eq_true ha
      obtain rfl := Nat.eq_of_beq_eq_true hb
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, atMost_iff, below_iff] at hn
      obtain ⟨h3, h4, h5⟩ := band_sound hP hg (by omega) (by omega) (by omega)
      have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
      simp only [allHold_cons, below_iff]
      exact ⟨by omega, AllHold.nil⟩
    · simp at h
  · -- quot
    next w a b q e =>
    obtain ⟨_, _, hh⟩ := hP i _ e
    split at h
    · next w' c b' e' =>
      split at h
      · next hb =>
        subst hb
        obtain ⟨_, _, hq⟩ := hP _ _ e'
        have hq : v q = v c * v b' % 2 ^ w' := hq _ rfl
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, below_iff] at hn ⊢
        have h3 : v a < v c * v b' := by have := Nat.mod_le (v c * v b') (2 ^ w'); omega
        have h4 : v b' ≠ 0 := by intro h; simp [h] at h3
        have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right h4])
        have h5 := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at h3)
        exact ⟨by omega, AllHold.nil⟩
      · simp at h
    · simp at h
  · -- udiv
    next w a b e =>
    obtain ⟨h1, h2, hh⟩ := hP i _ e
    simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [allHold_cons, atLeast_iff] at hn
    have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
    have h5 := Nat.div_le_self (v a) (v b)
    simp only [allHold_cons, below_iff]
    exact ⟨by omega, AllHold.nil⟩
  · simp at h

/-! ## What a condition says -/

theorem truth_true {v : Nat → Nat} {i : Nat} : Truth v (i, true) ↔ v i ≠ 0 := by simp [Truth]
theorem truth_false {v : Nat → Nat} {i : Nat} : Truth v (i, false) ↔ v i = 0 := by simp [Truth]

theorem truth_congr {v : Nat → Nat} {i j : Nat} {t u : Bool} (h : Truth v (i, t))
    (e : ((v j ≠ 0) ↔ u = true) ↔ ((v i ≠ 0) ↔ t = true)) : Truth v (j, u) := e.2 h

theorem norm_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) :
    ∀ {fuel : Nat} {g : Nat × Bool}, Truth v g → Truth v (norm P fuel g)
  | 0, _, h => h
  | fuel + 1, (i, t), h => by
    have ih := fun {g : Nat × Bool} => @norm_sound v P hP fuel g
    unfold norm
    split
    · next a e =>
      apply ih
      have hh : v i = v a := hP i _ e
      simpa [Truth, hh] using h
    · next w a b e =>
      obtain ⟨_, _, hh⟩ := hP i _ e
      split
      · next hl =>
        apply ih
        have hl := litOf_eq hP hl
        simp only [Pred.eval, Cmp.eval, hl] at hh
        cases t <;> simp only [truth_true, truth_false, Bool.not_true, Bool.not_false, hh] at h ⊢ <;>
          by_cases h0 : v a = 0 <;> simp_all
      · exact h
    · next w a b e =>
      obtain ⟨_, _, hh⟩ := hP i _ e
      split
      · next hl =>
        apply ih
        have hl := litOf_eq hP hl
        simp only [Pred.eval, Cmp.eval, hl] at hh
        cases t <;> simp only [truth_true, truth_false, hh] at h ⊢ <;> by_cases h0 : v a = 0 <;> simp_all
      · exact h
    · next a b e =>
      obtain ⟨h1, _, hh⟩ := hP i _ e
      have hh := hh _ rfl
      split
      · next hl =>
        apply ih
        have hl := litOf_eq hP hl
        rw [hl] at hh
        have h3 : v a = 0 ∨ v a = 1 := by omega
        rcases h3 with h3 | h3 <;> rw [h3] at hh <;> cases t <;>
          simp_all [truth_true, truth_false]
      · exact h
    · exact h

theorem half_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) :
    ∀ {path : List Bool} {g : Nat × Bool}, Truth v g → Truth v (half P path g)
  | [], g, h => norm_sound hP h
  | second :: path, g, h => by
    have ih := fun {g : Nat × Bool} => @half_sound v P hP path g
    have h := norm_sound hP (fuel := P.length) h
    unfold half
    generalize norm P P.length g = g at h
    obtain ⟨i, t⟩ := g
    dsimp only
    split
    · next a b e =>
      apply ih
      obtain ⟨_, _, hh⟩ := hP i _ e
      have hh := hh _ rfl
      rw [truth_true] at h ⊢
      intro h0
      apply h
      cases second <;> simp_all
    · next a b e =>
      apply ih
      obtain ⟨_, _, hh⟩ := hP i _ e
      have hh := hh _ rfl
      rw [truth_false] at h ⊢
      rw [h] at hh
      have h0 := Nat.or_eq_zero_iff.1 hh.symm
      cases second
      · exact h0.1
      · exact h0.2
    · exact h

theorem follow_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) :
    ∀ {fuel i : Nat}, v (follow P fuel i) = v i
  | 0, _ => rfl
  | fuel + 1, i => by
    unfold follow
    split
    · next a e =>
      have hh : v i = v a := hP i _ e
      rw [follow_sound hP, hh]
    · rfl

/-- The order that `orderOf` reads off really holds, and both sides have the width it says. -/
theorem orderOf_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {g : Nat × Bool} (h : Truth v g)
    {strict signed : Bool} {w x y : Nat} (e : orderOf P g = some (strict, signed, w, x, y)) :
    v x < 2 ^ w ∧ v y < 2 ^ w ∧
      (signed = false → (v x : Int) + b2i strict ≤ v y) ∧
      (signed = true → toSigned w (v x) + b2i strict ≤ toSigned w (v y)) := by
  obtain ⟨i, t⟩ := g
  unfold orderOf at e
  split at e
  · next p w' a b hn =>
    obtain ⟨h1, h2, hh⟩ := hP i _ hn
    split at e <;> simp only [Option.some.injEq, Prod.mk.injEq, reduceCtorEq] at e <;>
      obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := e <;>
      (first
        | (have ht : t = true := by assumption
           subst ht; rw [truth_true, hh] at h)
        | (have ht : t = false := by assumption
           subst ht; rw [truth_false, hh] at h)) <;>
      simp [Pred.eval, Cmp.eval, SCmp.eval] at h <;>
      refine ⟨by assumption, by assumption, ?_, ?_⟩ <;> intro hs <;> simp at hs <;> simp only [b2i, Bool.cond_true, Bool.cond_false] <;> omega
  · simp at e

theorem guardRule_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {g : Nat × Bool} (hg : Truth v g)
    {r : GuardRule} {need concl : List Lin} (h : guardRule P g r = some (need, concl)) (hn : AllHold v need) :
    AllHold v concl := by
  unfold guardRule at h
  split at h
  · -- plain
    split at h
    · next strict signed w x y e =>
      obtain ⟨h1, h2, hu, hs⟩ := orderOf_sound hP hg e
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      simp only [allHold_cons, below_iff]
      refine ⟨?_, AllHold.nil⟩
      cases signed
      · exact hu rfl
      · by_cases hw : 0 < w
        · have h3 := Nat.two_pow_pos (w - 1)
          rw [show Nat.blt 0 w = true by simp [Nat.blt_eq, hw]] at hn
          simp only [Bool.and_self, Bool.cond_true, allHold_cons, atMost_iff] at hn
          have := hs rfl
          rw [toSigned_small hw (by omega), toSigned_small hw (by omega)] at this
          exact this
        · rw [show Nat.blt 0 w = false by
            rw [show w = 0 by omega]; rfl] at hn
          simp [allHold_cons, Lin.eval, sumTerms] at hn
    · simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      obtain ⟨i, t⟩ := g
      simp only [allHold_cons]
      refine ⟨?_, AllHold.nil⟩
      cases t
      · simp only [Bool.cond_false, atMost_iff]; rw [truth_false] at hg; omega
      · simp only [Bool.cond_true, atLeast_iff]; rw [truth_true] at hg; omega
  · -- negative
    split at h
    · next strict w x y e =>
      obtain ⟨h1, h2, hu, hs⟩ := orderOf_sound hP hg e
      split at h
      · next hw =>
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        simp only [allHold_cons, atMost_iff, atLeast_iff] at hn
        have h3 := Nat.two_pow_pos (w - 1)
        have := hs rfl
        rw [toSigned_small hw (by omega), toSigned_large hw (by omega)] at this
        have h5 : ((2 : Int) ^ w) = ((2 ^ w : Nat) : Int) := by simp
        have h6 : 0 ≤ b2i strict := by cases strict <;> simp [b2i]
        exfalso; omega
      · simp at h
    · simp at h
  · -- diff
    split at h
    · next strict signed w x y e =>
      obtain ⟨h1, h2, hu, hs⟩ := orderOf_sound hP hg e
      have hf := follow_sound hP (fuel := P.length) (i := y)
      split at h
      · next w' a b hsub =>
        obtain ⟨h7, h8, hh⟩ := hP _ _ hsub
        have hh := hh _ rfl
        split at h
        · next hw =>
          obtain ⟨rfl, hw, rfl⟩ := hw
          simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
          simp only [allHold_cons, atMost_iff] at hn
          have h3 := Nat.two_pow_pos (w' - 1)
          have h4 : 2 ^ w' = 2 * 2 ^ (w' - 1) := by rw [← Nat.pow_succ']; congr 1; omega
          have h5 : ((2 : Int) ^ w') = ((2 ^ w' : Nat) : Int) := by simp
          have := hs rfl
          rw [toSigned_small hw (by omega)] at this
          rw [hf] at hh
          simp only [allHold_cons, Lin.eval, sumTerms]
          refine ⟨?_, AllHold.nil⟩
          by_cases hab : v b ≤ v a
          · rw [show v a + 2 ^ w' - v b = (v a - v b) + 2 ^ w' by omega, Nat.add_mod_right,
              Nat.mod_eq_of_lt (by omega)] at hh
            rw [toSigned_small hw (by omega)] at this
            omega
          · rw [Nat.mod_eq_of_lt (by omega)] at hh
            rw [toSigned_large hw (by omega)] at this
            omega
        · simp at h
      · next w' a b hsub =>
        obtain ⟨h7, h8, hh⟩ := hP _ _ hsub
        have hh : v _ = v a - v b := hh _ rfl
        rw [hf] at hh
        split at h
        · next hw =>
          obtain ⟨rfl, hw⟩ := hw
          simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
          simp only [allHold_cons, Lin.eval, sumTerms]
          refine ⟨?_, AllHold.nil⟩
          cases signed
          · have := hu rfl
            simp only [b2i, Bool.cond_true] at this; omega
          · have hw : 0 < w := by simpa using hw
            simp only [ite_true, allHold_cons, atMost_iff] at hn
            have h3 := Nat.two_pow_pos (w - 1)
            have := hs rfl
            rw [toSigned_small hw (by omega), toSigned_small hw (by omega)] at this
            simp only [b2i, Bool.cond_true] at this; omega
        · simp at h
      · simp at h
    · simp at h
  · -- equal
    obtain ⟨i, t⟩ := g
    dsimp only at h
    split at h
    · next w a b e =>
      obtain ⟨_, _, hh⟩ := hP _ _ e
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      rw [truth_true, hh] at hg
      have : v a = v b := by simpa [Pred.eval, Cmp.eval] using hg
      rw [same_iff]; omega
    · next w a b e =>
      obtain ⟨_, _, hh⟩ := hP _ _ e
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      rw [truth_false, hh] at hg
      have : v a = v b := by simpa [Pred.eval, Cmp.eval] using hg
      rw [same_iff]; omega
    · simp at h
  · -- differ
    next swap =>
    obtain ⟨i, t⟩ := g
    dsimp only at h
    have key : ∀ {a b : Nat}, v a ≠ v b → AllHold v [bif swap then below b a 0 else below a b 0] →
        AllHold v [bif swap then below b a 1 else below a b 1] := by
      intro a b hab hn
      cases swap <;> simp only [Bool.cond_true, Bool.cond_false, allHold_cons, below_iff] at hn ⊢ <;>
        exact ⟨by omega, AllHold.nil⟩
    split at h
    · next w a b e =>
      obtain ⟨_, _, hh⟩ := hP _ _ e
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      rw [truth_false, hh] at hg
      exact key (by simpa [Pred.eval, Cmp.eval] using hg) hn
    · next w a b e =>
      obtain ⟨_, _, hh⟩ := hP _ _ e
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      rw [truth_true, hh] at hg
      exact key (by simpa [Pred.eval, Cmp.eval] using hg) hn
    · simp at h

/-! ## Steps -/

theorem origin_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) :
    ∀ {fuel i j : Nat}, (v i).testBit j = true →
      (v (origin P fuel i j).1).testBit (origin P fuel i j).2 = true
  | 0, _, _, h => h
  | fuel + 1, i, j, h => by
    have ih := fun {i j : Nat} => @origin_sound v P hP fuel i j
    unfold origin
    split
    · next a e =>
      have hh : v i = v a := hP i _ e
      exact ih (by rwa [← hh])
    · next w w' a e =>
      obtain ⟨_, hh⟩ := hP i _ e
      rw [hh, Nat.testBit_mod_two_pow] at h
      exact ih (by simp at h; exact h.2)
    · next w a b e =>
      obtain ⟨_, _, hh⟩ := hP i _ e
      have hh := hh _ rfl
      rw [hh, Nat.testBit_and] at h
      exact ih (by simp at h; exact h.1)
    · next w a b e =>
      obtain ⟨_, _, hh⟩ := hP i _ e
      split
      · next c hc =>
        have hc := litOf_eq hP hc
        cases hw : Nat.blt c w
        · exact h
        · have hw : c < w := by simpa [Nat.blt_eq] using hw
          have hh := hh _ (by simp only [Op.eval, Bin.eval]; rw [ite_eq_right (by omega)])
          rw [hh, hc, Nat.testBit_div_two_pow] at h
          exact ih (by first | exact h | rw [Nat.add_comm]; exact h)
      · exact h
    · exact h

theorem twos_le : ∀ {t k : Nat}, twos t k ≤ t
  | 0, _ => Nat.le_refl _
  | t + 1, k => by
    unfold twos; split
    · exact Nat.succ_le_succ twos_le
    · omega

theorem twos_dvd : ∀ {t k : Nat}, 2 ^ twos t k ∣ k
  | 0, _ => Nat.one_dvd _
  | t + 1, k => by
    unfold twos; split
    · next h =>
      have h := Nat.eq_of_beq_eq_true h
      obtain ⟨q, hq⟩ := @twos_dvd t (k / 2)
      refine ⟨q, ?_⟩
      rw [Nat.pow_succ, Nat.mul_right_comm, ← hq]; omega
    · exact Nat.one_dvd _

theorem dvdTerms_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {D : Divs} (hD : DivsHold v D) {t : Nat} :
    ∀ {l : List (Int × Nat)}, dvdTerms P D t l = true → ((2 ^ t : Nat) : Int) ∣ sumTerms v l
  | [], _ => Int.dvd_zero _
  | (k, a) :: l, h => by
    simp only [dvdTerms, Bool.and_eq_true] at h
    refine Int.dvd_add ?_ (dvdTerms_sound hP hD h.2)
    have h1 := dvd_sound hP hD h.1
    have h2 : 2 ^ t ∣ k.natAbs * v a := by
      have := Nat.mul_dvd_mul (@twos_dvd t k.natAbs) h1
      rwa [← Nat.pow_add, Nat.add_sub_cancel' twos_le] at this
    rw [← Int.natAbs_dvd_natAbs, Int.natAbs_natCast, Int.natAbs_mul, Int.natAbs_natCast]
    exact h2

/-- What the engine promises, and what the conditions and splits say. -/
structure Setup.Holds (e : Setup) (v : Nat → Nat) : Prop where
  hyps : ∀ f ∈ e.hyps, f.eval v ≤ 0
  aligns : ∀ a ∈ e.aligns, (v a.flag).testBit a.bit = true → a.tile ∣ v a.size
  mults : ∀ m ∈ e.mults, m.2 ∣ v m.1

def KnownHolds (v : Nat → Nat) : Known → Prop
  | .guard g => Truth v g
  | .fact f => f.eval v ≤ 0

theorem addNth_sound {v : Nat → Nat} {facts concl out : List Lin} {c : Nat} {D D' : Divs} (hf : AllHold v facts)
    (hc : AllHold v concl) (h : (addNth facts concl c).map (D, ·) = some (D', out)) : D' = D ∧ AllHold v out := by
  unfold addNth at h
  split at h
  · next f e =>
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨rfl, hf.snoc (hc f (List.mem_of_getElem? e))⟩
  · simp at h

theorem and_two_pow_zero {x i : Nat} (h : x.testBit i = false) : x &&& 2 ^ i = 0 := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
  by_cases hij : i = j
  · rw [← hij, h]; rfl
  · simp [hij]

theorem runStep_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {K : List Known}
    (hK : ∀ k ∈ K, KnownHolds v k) {e : Setup} (he : e.Holds v) {D D' : Divs} (hD : DivsHold v D)
    {facts out : List Lin} (hf : AllHold v facts) {s : Step} (h : runStep P K e D facts s = some (D', out)) :
    DivsHold v D' ∧ AllHold v out := by
  unfold runStep at h
  split at h
  · -- hyp
    split at h
    · next f hj =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      exact ⟨hD, hf.snoc (he.hyps f (List.mem_of_getElem? hj))⟩
    · simp at h
  · -- rule
    split at h
    · next need concl hr =>
      split at h
      · next hp =>
        obtain ⟨rfl, h'⟩ := addNth_sound hf (rule_sound hP hD hr (provesAll_sound hf hp)) h
        exact ⟨hD, h'⟩
      · simp at h
    · simp at h
  · -- guard
    split at h
    · next g hj =>
      have hg : Truth v g := hK _ (List.mem_of_getElem? hj)
      split at h
      · next need concl hr =>
        split at h
        · next hp =>
          obtain ⟨rfl, h'⟩ := addNth_sound hf (guardRule_sound hP (half_sound hP hg) hr (provesAll_sound hf hp)) h
          exact ⟨hD, h'⟩
        · simp at h
      · simp at h
    · simp at h
  · -- known
    split at h
    · next f hj =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      exact ⟨hD, hf.snoc (hK _ (List.mem_of_getElem? hj))⟩
    · simp at h
  · -- flag
    next j path a =>
    split at h
    · next g al hj ha =>
      have hg : Truth v g := hK _ (List.mem_of_getElem? hj)
      have hg := half_sound hP (path := path) hg
      generalize half P path g = g at h hg
      obtain ⟨i, t⟩ := g
      dsimp only at h
      split at h
      · next w x m hn =>
        obtain ⟨_, _, hh⟩ := hP _ _ hn
        have hh := hh _ rfl
        split at h
        · next n hm =>
          have hm := litOf_eq hP hm
          split at h
          · next hc =>
            simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
            refine ⟨?_, hf⟩
            have hbit : (v x).testBit n.log2 = true := by
              cases hb : (v x).testBit n.log2
              · rw [truth_true, hh, hm, hc.1] at hg
                exact (hg (and_two_pow_zero hb)).elim
              · rfl
            have ho := origin_sound hP (fuel := P.length) hbit
            rw [hc.2] at ho
            have := he.aligns al (List.mem_of_getElem? ha) ho
            intro d hd
            rcases List.mem_cons.1 hd with rfl | hd
            · exact this
            · exact hD d hd
          · simp at h
        · simp at h
      · simp at h
    · simp at h
  · -- round
    next j t c =>
    split at h
    · next f hj =>
      split at h
      · next hc =>
        simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
        refine ⟨hD, hf.snoc ?_⟩
        have h1 := hf f (List.mem_of_getElem? hj)
        have h2 := Int.dvd_add (Int.dvd_of_emod_eq_zero hc.1) (dvdTerms_sound hP hD hc.2.2)
        have h3 := Int.ofNat_lt.2 (Nat.two_pow_pos t)
        unfold Lin.eval at h1 ⊢
        dsimp only
        rcases Int.lt_or_le 0 (c + sumTerms v f.terms) with h4 | h4
        · have := Int.le_of_dvd h4 h2
          have := hc.2.1
          omega
        · exact h4
      · simp at h
    · simp at h
  · -- cut
    split at h
    · next hc =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
      exact ⟨hD, hf.snoc (Comb.proves_sound hf hc)⟩
    · simp at h

theorem runSteps_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {K : List Known}
    (hK : ∀ k ∈ K, KnownHolds v k) {e : Setup} (he : e.Holds v) :
    ∀ {l : List Step} {D D' : Divs} {facts out : List Lin}, DivsHold v D → AllHold v facts →
      runSteps P K e l D facts = some (D', out) → DivsHold v D' ∧ AllHold v out
  | [], _, _, _, _, hD, hf, h => by
    simp only [runSteps, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨hD, hf⟩
  | s :: l, _, _, _, _, hD, hf, h => by
    unfold runSteps at h
    split at h
    · next D1 f1 h1 =>
      obtain ⟨hD1, hf1⟩ := runStep_sound hP hK he hD hf h1
      exact runSteps_sound hP hK he hD1 hf1 h
    · simp at h

/-! ## Trees -/

structure Goal.Holds (goal : Goal) (v : Nat → Nat) : Prop where
  facts : AllHold v goal.facts
  divs : ∀ d ∈ goal.divs, 2 ^ d.2 ∣ v d.1

theorem nodesHold_set {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {i a : Nat} (h : v i = v a) :
    NodesHold v (P.set i (.copy a)) := by
  intro j n hn
  rw [List.getElem?_set] at hn
  split at hn
  · next hij =>
    subst hij
    split at hn
    · rw [← Option.some.inj hn]; exact h
    · simp at hn
  · exact hP j n hn

theorem known_append {v : Nat → Nat} {K L : List Known} (hK : ∀ k ∈ K, KnownHolds v k) (hL : ∀ k ∈ L, KnownHolds v k) :
    ∀ k ∈ K ++ L, KnownHolds v k := by
  intro k hk
  rcases List.mem_append.1 hk with h | h
  · exact hK k h
  · exact hL k h

theorem known_guard {v : Nat → Nat} {g : Nat × Bool} (h : Truth v g) : KnownHolds v (.guard g) := h

theorem known_one {v : Nat → Nat} {k : Known} (h : KnownHolds v k) : ∀ x ∈ [k], KnownHolds v x := by
  intro x hx; rw [List.mem_singleton.1 hx]; exact h

theorem splitNode_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {i : Nat}
    {alts : List (List (Nat × Bool) × Nat)} (h : splitNode P i = some alts) :
    ∃ alt ∈ alts, (∀ g ∈ alt.1, Truth v g) ∧ v i = v alt.2 := by
  unfold splitNode at h
  split at h
  · next e =>
    simp only [Option.some.injEq] at h; subst h
    exact hP i _ e
  · next c a b e =>
    simp only [Option.some.injEq] at h; subst h
    have hh : v i = if v c ≠ 0 then v a else v b := hP i _ e
    by_cases hc : v c = 0
    · exact ⟨([(c, false)], b), by simp, by simpa [truth_false] using hc, by simpa [hc] using hh⟩
    · exact ⟨([(c, true)], a), by simp, by simpa [truth_true] using hc, by simpa [hc] using hh⟩
  · simp at h

mutual
theorem checkTree_sound {v : Nat → Nat} {e : Setup} (he : e.Holds v) {goal : Goal} :
    ∀ (T : Tree) {P : List Node} {K : List Known}, NodesHold v P → (∀ k ∈ K, KnownHolds v k) →
      checkTree e goal P K T = true → goal.Holds v
  | .leaf steps ends, P, K, hP, hK, h => by
    unfold checkTree at h
    split at h
    · next D facts hr =>
      obtain ⟨hD, hf⟩ := runSteps_sound hP hK he he.mults AllHold.nil hr
      simp only [Bool.and_eq_true, List.all_eq_true] at h
      exact ⟨provesAll_sound hf h.1, fun d hd => dvd_sound hP hD (h.2 d hd)⟩
    · simp at h
  | .absurd steps c, P, K, hP, hK, h => by
    unfold checkTree at h
    split at h
    · next D facts hr =>
      obtain ⟨_, hf⟩ := runSteps_sound hP hK he he.mults AllHold.nil hr
      have := Comb.proves_sound hf h
      simp [Lin.eval, sumTerms] at this
    · simp at h
  | .split i subs, P, K, hP, hK, h => by
    unfold checkTree at h
    split at h
    · next alts hs =>
      obtain ⟨alt, ha, hg, hv⟩ := splitNode_sound hP hs
      exact checkAlts_sound he subs hP hK h alt ha hg hv
    · simp at h
  | .sign i t u, P, K, hP, hK, h => by
    unfold checkTree at h
    split at h
    · next w a b hn =>
      simp only [Bool.and_eq_true] at h
      rcases Nat.lt_or_ge (v a) (v b) with hab | hab
      · exact checkTree_sound he u hP (known_append hK (known_one (by
          simp only [KnownHolds, below_iff]; omega))) h.2
      · exact checkTree_sound he t hP (known_append hK (known_one (by
          simp only [KnownHolds, below_iff]; omega))) h.1
    · simp at h
  | .either j t u, P, K, hP, hK, h => by
    unfold checkTree at h
    split at h
    · next g hj =>
      have hg : Truth v g := hK _ (List.mem_of_getElem? hj)
      have hg := norm_sound hP (fuel := P.length) hg
      generalize norm P P.length g = g at h hg
      obtain ⟨i, s⟩ := g
      dsimp only at h
      split at h
      · next a b hn =>
        obtain ⟨_, _, hh⟩ := hP _ _ hn
        have hh := hh _ rfl
        simp only [Bool.and_eq_true] at h
        rw [truth_true] at hg
        by_cases ha : v a = 0
        · refine checkTree_sound he u hP (known_append hK (known_one (known_guard (truth_true.2 ?_)))) h.2
          intro hb; apply hg; rw [hh, ha, hb]; rfl
        · exact checkTree_sound he t hP (known_append hK (known_one (known_guard (truth_true.2 ha)))) h.1
      · next a b hn =>
        obtain ⟨h1, h2, hh⟩ := hP _ _ hn
        have hh := hh _ rfl
        simp only [Bool.and_eq_true] at h
        rw [truth_false] at hg
        by_cases ha : v a = 0
        · exact checkTree_sound he t hP (known_append hK (known_one (known_guard (truth_false.2 ha)))) h.1
        · refine checkTree_sound he u hP (known_append hK (known_one (known_guard (truth_false.2 ?_)))) h.2
          rcases show v b = 0 ∨ v b = 1 by omega with hb | hb
          · exact hb
          · rw [hg, show v a = 1 by omega, hb] at hh; simp at hh
      · simp at h
    · simp at h
theorem checkAlts_sound {v : Nat → Nat} {e : Setup} (he : e.Holds v) {goal : Goal} :
    ∀ (ts : List Tree) {P : List Node} {K : List Known} {i : Nat} {alts : List (List (Nat × Bool) × Nat)},
      NodesHold v P → (∀ k ∈ K, KnownHolds v k) → checkAlts e goal P K i alts ts = true →
      ∀ alt ∈ alts, (∀ g ∈ alt.1, Truth v g) → v i = v alt.2 → goal.Holds v
  | [], _, _, _, [], _, _, _, _, ha, _, _ => by simp at ha
  | [], _, _, _, _ :: _, _, _, h, _, _, _, _ => by simp [checkAlts] at h
  | _ :: _, _, _, _, [], _, _, h, _, _, _, _ => by simp [checkAlts] at h
  | t :: ts, P, K, i, alt' :: alts, hP, hK, h, alt, ha, hg, hv => by
    unfold checkAlts at h
    simp only [Bool.and_eq_true] at h
    rcases List.mem_cons.1 ha with rfl | ha
    · refine checkTree_sound he t (nodesHold_set hP hv) (known_append hK ?_) h.1
      intro k hk
      obtain ⟨g, hg', rfl⟩ := List.mem_map.1 hk
      exact hg g hg'
    · exact checkAlts_sound he ts hP hK h.2 alt ha hg hv
end

/-! ## The address -/

theorem sum_append {v : Nat → Nat} : ∀ {l r : List Nat}, sum v (l ++ r) = sum v l + sum v r
  | [], r => by simp [sum]
  | a :: l, r => by simp [sum, sum_append, Nat.add_assoc]

theorem sumTerms_ones {v : Nat → Nat} : ∀ {l : List Nat}, sumTerms v (ones l) = sum v l
  | [] => rfl
  | a :: l => by
    have := @sumTerms_ones v l
    unfold ones at this
    simp [ones, sumTerms, sum, this]

/-- The address that the parts describe. -/
def Parts.value (p : Parts) (v : Nat → Nat) : Nat := (sum v p.rows + p.fixed) * v 2 + sum v p.cols

def Parts.Joined (p : Parts) (v : Nat → Nat) : Prop := ∀ j ∈ p.joins, 2 ^ j.2.2 ∣ v j.1 ∧ v j.2.1 < 2 ^ j.2.2

theorem Parts.value_add {p q : Parts} {v : Nat → Nat} : (p.add q).value v = p.value v + q.value v := by
  simp only [Parts.value, Parts.add, sum_append, Nat.add_mul]; omega

theorem Parts.value_col {i : Nat} {v : Nat → Nat} : (Parts.col i).value v = v i := by simp [Parts.value, Parts.col, sum]
theorem Parts.value_row {i : Nat} {v : Nat → Nat} : (Parts.row i).value v = v i * v 2 := by
  simp [Parts.value, Parts.row, sum]

theorem parts_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {joins : List (Nat × Nat × Bool)} :
    ∀ {fuel i : Nat}, (parts P joins fuel i).Joined v → (parts P joins fuel i).value v < 2 ^ 31 →
      v i = (parts P joins fuel i).value v
  | 0, i, _, _ => Parts.value_col.symm
  | fuel + 1, i, hj, hb => by
    have ih := fun {i : Nat} => @parts_sound v P hP joins fuel i
    have self : v i = (Parts.col i).value v := Parts.value_col.symm
    have big : ∀ {w : Nat}, 32 ≤ w → 2 ^ 31 * 2 ≤ 2 ^ w := fun {w} h => by
      have := Nat.pow_le_pow_right (n := 2) (by omega) h
      omega
    cases hn : P[i]? with
    | none => simp only [parts, hn]; exact self
    | some n =>
    cases n with
    | copy a =>
      simp only [parts, hn] at hj hb ⊢
      have hh : v i = v a := hP i _ hn
      rw [hh]; exact ih hj hb
    | sext w w' a =>
      simp only [parts, hn] at hj hb ⊢
      by_cases hw : 32 ≤ w ∧ w ≤ w'
      · rw [ite_eq_left hw] at hj hb ⊢
        obtain ⟨_, hh⟩ := hP i _ hn
        have h1 := ih hj hb
        have := big hw.1
        have h3 := Nat.pow_le_pow_right (n := 2) (by omega) hw.2
        have h4 : 2 ^ 31 ≤ 2 ^ (w - 1) := Nat.pow_le_pow_right (by omega) (by omega)
        rw [toSigned_small (by omega) (by omega), toBits_nat (by omega)] at hh
        rw [hh]; exact h1
      · rw [ite_eq_right hw]; exact self
    | bin op w a b =>
      obtain ⟨_, _, hh⟩ := hP i _ hn
      cases op with
      | ir op =>
        cases op with
        | add =>
          simp only [parts, hn] at hj hb ⊢
          by_cases hw : 32 ≤ w
          · rw [ite_eq_left hw] at hj hb ⊢
            have hh := hh _ rfl
            rw [Parts.value_add] at hb ⊢
            have h1 := ih (i := a) (fun j h => hj j (List.mem_append_left _ h)) (by omega)
            have h2 := ih (i := b) (fun j h => hj j (List.mem_append_right _ h)) (by omega)
            have := big hw
            rw [hh, h1, h2, Nat.mod_eq_of_lt (by omega)]
          · rw [ite_eq_right hw]; exact self
        | mul =>
          simp only [parts, hn] at hb ⊢
          by_cases hw : 32 ≤ w
          · rw [ite_eq_left hw] at hb ⊢
            have hh := hh _ rfl
            have := big hw
            by_cases ha : a = 2
            · rw [ite_eq_left ha, Parts.value_row] at hb ⊢
              rw [hh, ha, Nat.mul_comm, Nat.mod_eq_of_lt (by omega)]
            · rw [ite_eq_right ha] at hb ⊢
              by_cases h2 : b = 2
              · rw [ite_eq_left h2, Parts.value_row] at hb ⊢
                rw [hh, h2, Nat.mod_eq_of_lt (by omega)]
              · rw [ite_eq_right h2]; exact self
          · rw [ite_eq_right hw]; exact self
        | shl =>
          simp only [parts, hn] at hb ⊢
          cases hl : litOf P b with
          | none => exact self
          | some c =>
            simp only [hl] at hb ⊢
            by_cases hw : 32 ≤ w ∧ a = 2 ∧ c < w
            · rw [ite_eq_left hw] at hb ⊢
              have hc := litOf_eq hP hl
              have := big hw.1
              have hh := hh (v 2 * 2 ^ c % 2 ^ w) (by
                simp only [Op.eval, Bin.eval, hw.2.1, hc]
                simp [Nat.not_le.2 hw.2.2])
              simp only [Parts.value, sum, Nat.zero_add, Nat.add_zero] at hb ⊢
              rw [Nat.mul_comm] at hb ⊢
              rw [hh, Nat.mod_eq_of_lt (by omega)]
            · rw [ite_eq_right hw]; exact self
        | or =>
          simp only [parts, hn] at hj hb ⊢
          have hh := hh _ rfl
          cases hf : joins.find? (·.1 == i) with
          | none => exact self
          | some f =>
            obtain ⟨_, t, swap⟩ := f
            simp only [hf] at hj hb ⊢
            rw [Parts.value_add, Parts.value_add] at hb ⊢
            have h0 := hj _ (List.mem_append_right _ (List.mem_singleton.2 rfl))
            have h1 := ih (i := a) (fun j h => hj j (List.mem_append_left _ (List.mem_append_left _ h))) (by omega)
            have h2 := ih (i := b) (fun j h => hj j (List.mem_append_left _ (List.mem_append_right _ h))) (by omega)
            have h3 : (⟨[], 0, [], [(bif swap then b else a, bif swap then a else b, t)]⟩ : Parts).value v = 0 := by
              simp [Parts.value, sum]
            rw [h3, ← h1, ← h2, hh]
            cases swap
            · exact or_eq_add h0.1 h0.2
            · rw [Nat.or_comm]
              exact (or_eq_add h0.1 h0.2).trans (Nat.add_comm _ _)
        | _ => simp only [parts, hn]; exact self
      | _ => simp only [parts, hn]; exact self
    | _ => simp only [parts, hn]; exact self

theorem addrParts_sound {v : Nat → Nat} {P : List Node} (hP : NodesHold v P) {joins : List (Nat × Nat × Bool)} :
    ∀ {l : List Nat}, (addrParts P joins l).Joined v → (addrParts P joins l).value v < 2 ^ 31 →
      sum v l = (addrParts P joins l).value v
  | [], _, _ => by simp [addrParts, Parts.value, sum]
  | a :: l, hj, hb => by
    unfold addrParts at hj hb ⊢
    rw [Parts.value_add] at hb ⊢
    rw [sum, parts_sound hP (fun j h => hj j (List.mem_append_left _ h)) (by omega),
      addrParts_sound hP (fun j h => hj j (List.mem_append_right _ h)) (by omega)]

/-- **A checked certificate means that the store stays inside the columns of the output**, for every run of the kernel
with parameters that the engine promises. -/
theorem checkSite_sound {s : Site} {e : Setup} {c : Certificate} (h : checkSite s e c = true) {v : Nat → Nat}
    (hr : s.Runs e v) (hn : v 1 ≤ v 2) (hb : v 0 * v 2 ≤ 2 ^ 31) : s.Inside v := by
  simp only [checkSite, Bool.and_eq_true, Bool.or_eq_true] at h
  obtain ⟨⟨⟨h0, h1⟩, h2⟩, h3⟩ := h
  have h0 := Nat.le_of_ble_eq_true h0
  have he : e.Holds v := ⟨hr.hyps, hr.aligns, hr.mults⟩
  have hK : ∀ k ∈ s.guards.map Known.guard, KnownHolds v k := by
    intro k hk
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hk
    exact hr.guards g hg
  generalize hp : addrParts s.nodes c.joins s.addr = p at h1 h2 h3
  have h1 := (checkTree_sound he _ hr.nodes hK h1).facts _ (List.mem_singleton.2 rfl)
  have h2 := (checkTree_sound he _ hr.nodes hK h2).facts _ (List.mem_singleton.2 rfl)
  simp only [Lin.eval, sumTerms_append, sumTerms_ones, sumTerms] at h1 h2
  have hj : p.Joined v := by
    rcases h3 with h3 | h3
    · intro j hj; rw [List.isEmpty_iff.1 h3] at hj; simp at hj
    · have h3 := checkTree_sound he _ hr.nodes hK h3
      intro j hj
      refine ⟨h3.divs _ (List.mem_map_of_mem hj), ?_⟩
      have := h3.facts _ (List.mem_map_of_mem hj)
      have h4 := Nat.two_pow_pos j.2.2
      rw [atMost_iff] at this
      omega
  have hrow : (sum v p.rows + p.fixed + 1) * v 2 ≤ v 0 * v 2 := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul] at hrow
  refine ⟨sum v p.rows + p.fixed, sum v p.cols, by omega, by omega, ?_⟩
  have := addrParts_sound (joins := c.joins) (l := s.addr) hr.nodes (by rw [hp]; exact hj)
    (by rw [hp]; unfold Parts.value; omega)
  rw [this, hp]; rfl

end UzuAir.Footprint

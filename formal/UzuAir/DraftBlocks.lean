import UzuAir.Wp
import UzuAir.Kernels.PrepareDraftBlocks
/-!
# `prepare_draft_blocks`, as compiled

For each node the kernel lists the last `ratio` token rows on its path: the node, its ancestors in the draft tree, then
the tokens before the tree, and -1 where there are none.
-/
namespace UzuAir.DraftBlocks
open Kernels

/-- A signed number as its 32 bits. -/
def bits (z : Int) : Nat := (z % 2 ^ 32).toNat

theorem toSigned_bits {z : Int} (h : -2 ^ 31 ≤ z) (h' : z < 2 ^ 31) : toSigned 32 (bits z) = z := by
  unfold toSigned bits; split <;> omega

theorem bits_nat {n : Nat} (h : n < 2 ^ 32) : bits n = n := by unfold bits; omega

theorem bits_lt (z : Int) : bits z < 2 ^ 32 := by unfold bits; omega

theorem toSigned_nat {n : Nat} (h : n < 2 ^ 31) : toSigned 32 n = n := by unfold toSigned; split <;> omega

def parent (m : Mem) (i : Nat) : Nat := load m 0 (20 * i + 12 : Nat) 4
def height (m : Mem) (i : Nat) : Nat := load m 0 (20 * i + 8 : Nat) 4

/-- `k` steps up from node `i`. -/
def up (m : Mem) (i : Nat) : Nat → Nat
  | 0 => i
  | k + 1 => parent m (up m i k)

/-- The row `k` tokens before node `i`, which has `h` ancestors. -/
def row (m : Mem) (trie : Bool) (p i h k : Nat) : Int :=
  if trie ∧ k ≤ h then p + up m i k else max (p + h - k) (-1)

def args (trie : Bool) (t : Nat) : Nat → Val
  | 0 => .ptr 0 0
  | 1 => .ptr 1 0
  | 2 => .ptr 2 0
  | 3 => .ptr 3 0
  | 4 => .ptr 4 0
  | 5 => .vec [t / 128, 0, 0]
  | 6 => .vec [t % 128, 0, 0]
  | 9000 => .int trie.toNat
  | _ => .undef

/-- The tree: every node is above its children, and the path of a node has `height` ancestors. -/
structure Tree (m : Mem) (n : Nat) : Prop where
  root : ∀ i, i < n → height m i < n
  step : ∀ i, i < n → height m i ≠ 0 → parent m i < n ∧ height m (parent m i) + 1 = height m i

theorem Tree.up_lt {m : Mem} {n : Nat} (T : Tree m n) {i : Nat} (hi : i < n) : ∀ k, k ≤ height m i →
    up m i k < n ∧ height m (up m i k) + k = height m i := by
  intro k
  induction k with
  | zero => intro _; exact ⟨hi, rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨a, b⟩ := ih (by omega)
    obtain ⟨c, d⟩ := T.step _ a (by omega)
    exact ⟨c, by simp only [up]; omega⟩

variable {size : Nat → Nat} {m0 : Mem}

theorem loop {trie : Bool} {n p w t h : Nat} (hp : p + n < 2 ^ 31) (ht : t < n)
    (hn : n * w ≤ 2 ^ 32) (hw : w < 2 ^ 31) (tree : trie = true → Tree m0 n ∧ h = height m0 t) (hh : h < n)
    (s0 : trie = true → 20 * n ≤ size 0) (s1 : 4 * (n * w) ≤ size 1) :
    ∀ fuel k ρ m, w - k ≤ fuel → k < w → (∀ o, m 0 o = m0 0 o) →
      ρ 0 = .ptr 0 0 → ρ 1 = .ptr 1 0 → ρ 23 = .int p → ρ 28 = .int (!trie).toNat → ρ 29 = .int (w * t) →
      ρ 31 = .int (w - k) → ρ 32 = .int (bits (p + h - k)) → (trie = true → k ≤ h → ρ 33 = .int (up m0 t k)) →
      (∃ x, ρ 33 = .int x) →
      (∀ j, j < k → word m 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t h j)) →
      Goes prepareDraftBlocks size (others 1 (fun t => 4 * (w * t)) (4 * w) t) (own 1 (fun t => 4 * (w * t)) (4 * w) t)
        (fun m' => ∀ j, j < w → word m' 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t h j))
        (.run ⟨ρ, (prepareDraftBlocks 30).body, (prepareDraftBlocks 30).term, 30⟩) m := by
  have hb : w * t + w ≤ n * w := by rw [Nat.mul_comm n, ← Nat.mul_succ]; exact Nat.mul_le_mul_left _ ht
  have h1 : toSigned 32 4294967295 = -1 := by decide
  have keep : ∀ (m : Mem) (k v : Nat), k < w → (∀ o, m 0 o = m0 0 o) →
      (∀ j, j < k → word m 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t h j)) → v = bits (row m0 trie p t h k) →
      (∀ o, store m 1 (4 * (w * t + (w - 1 - k)) : Nat) 4 v 0 o = m0 0 o) ∧
      ∀ j, j < k + 1 → word (store m 1 (4 * (w * t + (w - 1 - k)) : Nat) 4 v) 1 (w * t + (w - 1 - j)) =
        bits (row m0 trie p t h j) := by
    intro m k v hk hm done hv
    refine ⟨fun o => by rw [← hm o]; unfold store; rw [ite_eq_right (by omega)], fun j hj => ?_⟩
    by_cases e : j = k
    · subst e; rw [hv]; exact word_store _ _ _ _ (bits_lt _)
    · rw [word_store_ne (by omega)]; exact done j (by omega)
  have last : ∀ k ρ m x, k < w → (w - k > 1 → ∀ ρ' m', (∀ o, m' 0 o = m0 0 o) →
        ρ' 0 = .ptr 0 0 → ρ' 1 = .ptr 1 0 → ρ' 23 = .int p → ρ' 28 = .int (!trie).toNat → ρ' 29 = .int (w * t) →
        ρ' 31 = .int (w - (k + 1)) → ρ' 32 = .int (bits (p + h - (k + 1 : Nat))) → ρ' 33 = .int x →
        (∀ j, j < k + 1 → word m' 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t h j)) →
        Goes prepareDraftBlocks size (others 1 (fun t => 4 * (w * t)) (4 * w) t) (own 1 (fun t => 4 * (w * t)) (4 * w) t)
          (fun m' => ∀ j, j < w → word m' 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t h j))
          (.run ⟨ρ', (prepareDraftBlocks 30).body, (prepareDraftBlocks 30).term, 30⟩) m') →
      (∀ o, m 0 o = m0 0 o) →
      ρ 0 = .ptr 0 0 → ρ 1 = .ptr 1 0 → ρ 23 = .int p → ρ 28 = .int (!trie).toNat → ρ 29 = .int (w * t) →
      ρ 31 = .int (w - k) → ρ 32 = .int (bits (p + h - k)) → ρ 34 = .int (w - k - 1) → ρ 44 = .int x →
      ρ 45 = .int (bits (row m0 trie p t h k)) →
      (∀ j, j < k → word m 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t h j)) →
      Goes prepareDraftBlocks size (others 1 (fun t => 4 * (w * t)) (4 * w) t) (own 1 (fun t => 4 * (w * t)) (4 * w) t)
        (fun m' => ∀ j, j < w → word m' 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t h j))
        (.run ⟨ρ, (prepareDraftBlocks 43).body, (prepareDraftBlocks 43).term, 43⟩) m := by
    intro k ρ m x hk next hm r0 r1 r23 r28 r29 r31 r32 r34 r44 r45 done
    have a2 : toSigned 32 (bits (p + h - k)) = p + h - k := toSigned_bits (by omega) (by omega)
    have e : w - k - 1 + w * t = w * t + (w - 1 - k) := by omega
    obtain ⟨k1, k2⟩ := keep m k _ hk hm done rfl
    air [prepareDraftBlocks, r0, r1, r23, r28, r29, r31, r32, r34, r44, r45, h1, a2]
    tidy [e]
    accesses []
    · intro c
      have c : w - k > 1 := by
        rcases Nat.lt_or_ge 1 (w - k) with c' | c'
        · exact c'
        · simp [Nat.not_lt.2 c'] at c
      refine next c _ _ k1 ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ k2 <;> simp [set, r0, r1, r23, r28, r29]
      · omega
      · unfold bits; omega
    · intro c
      have c : ¬ 1 < w - k := by intro c'; simp [c'] at c
      air [prepareDraftBlocks]
      intro j hj; exact k2 j (by omega)
  have top : ∀ z : Int, -2 ^ 31 ≤ z → z < 2 ^ 31 → (if z ≤ -1 then 4294967295 else bits z) = bits (max z (-1)) := by
    intro z _ _; unfold bits; split <;> omega
  have less : ∀ k, k < w → ((w : Int) - k + -1) % 4294967296 = ((w - k - 1 : Nat) : Int) := by omega
  intro fuel
  induction fuel with
  | zero => omega
  | succ fuel ih =>
    intro k ρ m hk hkw hm r0 r1 r23 r28 r29 r31 r32 r33 r33' done
    have a1 : toSigned 32 (w - k) = (w : Int) - k := by rw [toSigned_nat (by omega)]; omega
    have a2 : toSigned 32 (bits (p + h - k)) = p + h - k := toSigned_bits (by omega) (by omega)
    have a3 : toSigned 32 p = p := toSigned_nat (by omega)
    obtain ⟨x, r33'⟩ := r33'
    cases trie with
    | false =>
      air [prepareDraftBlocks, r0, r1, r23, r28, r29, r31, r32, r33', h1, a1, a2, a3, Bool.not_false, Bool.toNat_true]
      refine ⟨by omega, fun _ => ?_, False.elim⟩
      refine last k _ m x hkw (fun c ρ' m' hm' q0 q1 q23 q28 q29 q31 q32 q33 d => ih (k + 1) ρ' m' (by omega) (by omega)
        hm' q0 q1 q23 q28 q29 q31 q32 (by simp) ⟨_, q33⟩ d) hm ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ done <;>
        simp [set, r0, r1, r23, r28, r29, r31, r32]
      · rw [less k hkw]; omega
      · rw [top _ (by omega) (by omega)]; simp [row]
    | true =>
      obtain ⟨T, rfl⟩ := tree rfl
      by_cases c : k ≤ height m0 t
      · obtain ⟨u1, u2⟩ := T.up_lt ht k c
        have r33 := r33 rfl c
        have := s0 rfl
        have c1 : ¬ ((p : Int) + height m0 t - k < p) := by omega
        have a4 : toSigned 32 (up m0 t k) = up m0 t k := toSigned_nat (by omega)
        air [prepareDraftBlocks, r0, r1, r23, r28, r29, r31, r32, r33, h1, a1, a2, a3, c1, Bool.not_true, Bool.toNat_false]
        refine ⟨by omega, by simp, fun _ => ?_⟩
        have a5 : ((up m0 t k : Int) % 2 ^ 64).toNat = up m0 t k := by omega
        air [prepareDraftBlocks, r0, r1, r23, r28, r29, r31, r32, r33, a3, a4, a5]
        tidy []
        accesses []
        refine last k _ m (parent m0 (up m0 t k)) hkw (fun c ρ' m' hm' q0 q1 q23 q28 q29 q31 q32 q33 d => ih (k + 1) ρ' m'
          (by omega) (by omega) hm' q0 q1 q23 q28 q29 q31 q32 (fun _ _ => q33) ⟨_, q33⟩ d) hm
          ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ done <;> simp [set, r0, r1, r23, r28, r29, r31, r32]
        · rw [less k hkw]; omega
        · unfold parent
          rw [show 20 * (up m0 t k : Int) + 12 = (20 * up m0 t k + 12 : Nat) by omega]
          exact load_congr fun o _ _ => hm o
        · simp only [row, c]; unfold bits; simp; omega
      · have c1 : (p : Int) + height m0 t - k < p := by omega
        air [prepareDraftBlocks, r0, r1, r23, r28, r29, r31, r32, r33', h1, a1, a2, a3, c1, Bool.not_true,
          Bool.toNat_false, Bool.toNat_true]
        refine ⟨by omega, fun _ => ?_, by simp⟩
        refine last k _ m x hkw (fun c ρ' m' hm' q0 q1 q23 q28 q29 q31 q32 q33 d => ih (k + 1) ρ' m' (by omega) (by omega)
          hm' q0 q1 q23 q28 q29 q31 q32 (fun _ _ => by omega) ⟨_, q33⟩ d) hm ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ done <;>
          simp [set, r0, r1, r23, r28, r29, r31, r32]
        · rw [less k hkw]; omega
        · rw [top _ (by omega) (by omega)]; simp [row, c]

/-- From the block where the height is known. -/
theorem start {trie : Bool} {n p w t h : Nat} (hp : p + n < 2 ^ 31) (ht : t < n)
    (hn : n * w ≤ 2 ^ 32) (hw : w < 2 ^ 31) (tree : trie = true → Tree m0 n ∧ h = height m0 t) (hh : h < n)
    (w3 : word m0 3 0 = p) (w4 : word m0 4 0 = w) (s0 : trie = true → 20 * n ≤ size 0) (s1 : 4 * (n * w) ≤ size 1)
    (s3 : 4 ≤ size 3) (s4 : 4 ≤ size 4) {ρ : Nat → Val} (r0 : ρ 0 = .ptr 0 0) (r1 : ρ 1 = .ptr 1 0)
    (r3 : ρ 3 = .ptr 3 0) (r4 : ρ 4 = .ptr 4 0) (r9 : ρ 9 = .int trie.toNat) (r13 : ρ 13 = .int t)
    (r22 : ρ 22 = .int h) :
    Goes prepareDraftBlocks size (others 1 (fun t => 4 * (w * t)) (4 * w) t) (own 1 (fun t => 4 * (w * t)) (4 * w) t)
      (fun m' => ∀ j, j < w → word m' 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t h j))
      (.run ⟨ρ, (prepareDraftBlocks 21).body, (prepareDraftBlocks 21).term, 21⟩) m0 := by
  have a1 : toSigned 32 w = w := toSigned_nat hw
  have a0 : toSigned 32 0 = 0 := by decide
  have wt : w * t + w ≤ n * w := by rw [Nat.mul_comm n, ← Nat.mul_succ]; exact Nat.mul_le_mul_left _ ht
  air [prepareDraftBlocks, r3, r4, a0]
  tidy [w3, w4, a1]
  accesses []
  · intro c
    have c : 0 < w := by
      rcases Nat.eq_zero_or_pos w with rfl | c'
      · simp at c
      · exact c'
    air [prepareDraftBlocks, r0, r1, r9, r13, r22]
    refine loop hp ht hn hw tree hh s0 s1 w 0 _ m0 (by omega) c (fun _ => rfl) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ⟨t, ?_⟩
      (fun j hj => by omega) <;> simp [set, r0, r1, wrap_eq]
    · cases trie <;> rfl
    · omega
    · unfold bits; omega
    · intro _; rfl
  · intro c
    have c : w = 0 := by
      rcases Nat.eq_zero_or_pos w with c' | c'
      · exact c'
      · simp [c'] at c
    air [prepareDraftBlocks]
    intro j hj; omega

/-- **`n` nodes, `w` rows for each.** The dispatch has whole groups of 128 threads; those past the last node write
nothing. -/
theorem correct {trie : Bool} {n p w groups : Nat} (hp : p + n < 2 ^ 31)
    (hg' : 128 * groups ≤ 2 ^ 32) (hn : n * w ≤ 2 ^ 32) (hw : w < 2 ^ 31) (w2 : word m0 2 0 = n) (w3 : word m0 3 0 = p)
    (w4 : word m0 4 0 = w) (tree : trie = true → Tree m0 n) (s0 : trie = true → 20 * n ≤ size 0)
    (s1 : 4 * (n * w) ≤ size 1) (s2 : 4 ≤ size 2) (s3 : 4 ≤ size 3) (s4 : 4 ≤ size 4) :
    Good prepareDraftBlocks size (n := 128 * groups) (fun m' =>
        (∀ t, t < 128 * groups → t < n → ∀ j, j < w →
          word m' 1 (w * t + (w - 1 - j)) = bits (row m0 trie p t (if trie then height m0 t else t) j)) ∧
        ∀ b o, (∀ t, t < 128 * groups → ¬ own 1 (fun t => 4 * (w * t)) (4 * w) t b o) → m' b o = m0 b o)
      (fun t => enter prepareDraftBlocks (args trie t) 0 7) m0 := by
  refine Good.slots 1 (fun t => 4 * (w * t)) (4 * w) ?_ ?_ fun ⟨t, ht⟩ => ?_
  · intro t u _ _ h; have := places w t u h; omega
  · intro t m m' _ h e htn j hj; exact word_keep (fun o h1 h2 => h o (by omega) (by omega)) (e htn j hj)
  have e : t / 128 * 128 + t % 128 = t := by omega
  by_cases c : t < n
  · have b := word_lt' w2
    have wt : w * t + w ≤ n * w := by rw [Nat.mul_comm n, ← Nat.mul_succ]; exact Nat.mul_le_mul_left _ c
    air [prepareDraftBlocks, args]
    tidy [e, w2]
    accesses []
    · intro _
      cases trie with
      | false =>
        air [prepareDraftBlocks, args]
        refine ⟨fun h => absurd rfl h, fun _ => ?_⟩
        refine Goes.mono (start hp c hn hw (by simp) c w3 w4 s0 s1 s3 s4 ?_ ?_ ?_ ?_ ?_ ?_ ?_)
          (fun _ h _ => by simpa using h) <;> rfl
      | true =>
        have T := tree rfl
        have := s0 rfl
        air [prepareDraftBlocks, args]
        refine ⟨fun _ => ?_, fun h => absurd h (by decide)⟩
        air [prepareDraftBlocks, args]
        tidy []
        accesses []
        refine Goes.mono (start hp c hn hw (fun _ => ⟨T, rfl⟩) (T.root t c) w3 w4 s0 s1 s3 s4 ?_ ?_ ?_ ?_ ?_ ?_ ?_)
          (fun _ h _ => by simpa using h) <;> rfl
    · intro h; simp [c] at h
  · have c' : (decide (t < n)).toNat = 0 := by simp [c]
    air [prepareDraftBlocks, args]
    tidy [e, w2]
    accesses []
    intro _
    air [prepareDraftBlocks]
    intro h; exact absurd h c

end UzuAir.DraftBlocks

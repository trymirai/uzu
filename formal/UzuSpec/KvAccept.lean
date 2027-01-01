/-!
# KV-cache accept

After a speculative batch, the accepted rows sit at scattered positions after the prefix and are
compacted in place. Models `KVCacheState::accept` (`encodable_block/mixer/attention/state.rs`) and the
load-two-store-two loop of `KVCacheUpdate` (`attention/kv_cache_update.metal`).

`ring_refines` and `linear_refines` are the end-to-end statements: if the cache held the accepted
history before the call, it holds the extended history after it.
-/
namespace UzuSpec.KvAccept

variable {α : Type}

structure Copy where
  src : Nat
  dst : Nat

def store (m : Nat → α) (x : Nat) (v : α) : Nat → α := fun y => if y = x then v else m y

/-- Copies run one after another. -/
def exec (m : Nat → α) : List Copy → Nat → α
  | [] => m
  | c :: l => exec (store m c.dst (m c.src)) l

/-- The Metal loop: load two rows, then store two rows. -/
def execTwo (m : Nat → α) : List Copy → Nat → α
  | [] => m
  | [c] => store m c.dst (m c.src)
  | c :: d :: l => execTwo (store (store m c.dst (m c.src)) d.dst (m d.src)) l

/-- No copy reads a row an earlier copy wrote, and no two copies write the same row. -/
def Ordered (l : List Copy) : Prop := l.Pairwise (fun c d => d.src ≠ c.dst ∧ c.dst ≠ d.dst)

theorem exec_other (l : List Copy) (m : Nat → α) (x : Nat) (h : ∀ c ∈ l, c.dst ≠ x) :
    exec m l x = m x := by
  induction l generalizing m with
  | nil => rfl
  | cons c l ih =>
    have hc : x ≠ c.dst := fun e => h c (by simp) e.symm
    rw [exec, ih _ (fun d hd => h d (by simp [hd]))]
    simp [store, hc]

theorem exec_get (l : List Copy) (m : Nat → α) (ho : Ordered l) (c : Copy) (hc : c ∈ l) :
    exec m l c.dst = m c.src := by
  induction l generalizing m with
  | nil => simp at hc
  | cons d l ih =>
    obtain ⟨hd, hl⟩ := List.pairwise_cons.mp ho
    rw [exec]
    rcases List.mem_cons.mp hc with rfl | hc
    · rw [exec_other _ _ _ (fun e he => Ne.symm (hd e he).2)]
      simp [store]
    · rw [ih _ hl hc]
      simp [store, (hd c hc).1]

/-- Loading two rows before storing two gives the same cache as one copy at a time. -/
theorem execTwo_eq (l : List Copy) (m : Nat → α) (ho : Ordered l) : execTwo m l = exec m l := by
  match l with
  | [] => rfl
  | [c] => rfl
  | c :: d :: l =>
    obtain ⟨hc, hl⟩ := List.pairwise_cons.mp ho
    obtain ⟨_, hl⟩ := List.pairwise_cons.mp hl
    have h := (hc d (by simp)).1
    have e : store m c.dst (m c.src) d.src = m d.src := by simp [store, h]
    rw [execTwo, exec, exec, e]
    exact execTwo_eq l _ hl

/-- Dropping copies of a row onto itself changes nothing. -/
theorem exec_skip_noop (l : List Copy) (m : Nat → α) :
    exec m (l.filter (fun c => c.src != c.dst)) = exec m l := by
  induction l generalizing m with
  | nil => rfl
  | cons c l ih =>
    by_cases h : c.src = c.dst
    · have e : store m c.dst (m c.src) = m := by
        funext x; simp only [store]; split
        · rename_i hx; rw [hx, h]
        · rfl
      rw [List.filter_cons_of_neg (by simp [h]), ih, exec, e]
    · rw [List.filter_cons_of_pos (by simp [h]), exec, exec, ih]

/-- If no copy reads any written row, the copies can run in any order, hence in parallel groups. -/
theorem exec_perm {l l' : List Copy} (hp : l.Perm l') (m : Nat → α) (ho : Ordered l) (ho' : Ordered l') :
    exec m l = exec m l' := by
  funext x
  by_cases h : ∃ c ∈ l, c.dst = x
  · obtain ⟨c, hc, rfl⟩ := h
    rw [exec_get l m ho c hc, exec_get l' m ho' c (hp.mem_iff.mp hc)]
  · have h1 : ∀ c ∈ l, c.dst ≠ x := fun c hc e => h ⟨c, hc, e⟩
    rw [exec_other l m x h1, exec_other l' m x (fun c hc => h1 c (hp.mem_iff.mpr hc))]

/-! ## The copies `accept` emits -/

def prefixLen (ctx : Nat) : Option Nat → Nat
  | none => ctx
  | some cap => min ctx cap

def dst (ctx : Nat) (ring : Option Nat) (i : Nat) : Nat :=
  match ring with
  | none => ctx + i
  | some cap => (ctx + i) % cap

def live (ring : Option Nat) (count i : Nat) : Bool :=
  match ring with
  | none => true
  | some cap => decide (count ≤ i + cap)

def copies (ctx : Nat) (ring : Option Nat) (a : Nat → Nat) (count : Nat) : List Copy :=
  ((List.range count).filter (live ring count)).map fun i => ⟨prefixLen ctx ring + a i, dst ctx ring i⟩

def Sorted (a : Nat → Nat) (count : Nat) : Prop := ∀ i j, i < j → j < count → a i < a j

theorem sorted_ge {a : Nat → Nat} {count : Nat} (h : Sorted a count) : ∀ i, i < count → i ≤ a i := by
  intro i
  induction i with
  | zero => omega
  | succ i ih =>
    intro hi
    have := h i (i + 1) (by omega) hi
    have := ih (by omega)
    omega

theorem mod_ne {a b cap : Nat} (h1 : a < b) (h2 : b < a + cap) : a % cap ≠ b % cap := by
  intro h
  have hd := Nat.dvd_of_mod_eq_zero (Nat.sub_mod_eq_zero_of_mod_eq h.symm)
  have := Nat.le_of_dvd (by omega) hd
  omega

/-- **The order is safe.** This is the property `encode_accept` asserts at run time
("copy reads a row an earlier copy wrote"); it follows from the accepted indices being sorted. -/
theorem copies_ordered {ctx : Nat} {ring : Option Nat} {a : Nat → Nat} {count : Nat}
    (hr : ring ≠ some 0) (hs : Sorted a count) : Ordered (copies ctx ring a count) := by
  unfold Ordered copies
  rw [List.pairwise_map]
  refine List.Pairwise.imp_of_mem ?_ (List.Pairwise.filter _ List.pairwise_lt_range)
  intro i j hi hj hij
  simp only [List.mem_filter, List.mem_range] at hi hj
  have haj := sorted_ge hs j hj.1
  match ring with
  | none => simp only [prefixLen, dst]; omega
  | some cap =>
    have hcap : 0 < cap := Nat.pos_of_ne_zero (fun e => hr (by rw [e]))
    have hlive : count ≤ i + cap := by simpa [live] using hi.2
    have hm := Nat.mod_lt (ctx + i) hcap
    have hle := Nat.mod_le (ctx + i) cap
    refine ⟨?_, mod_ne (by omega) (by omega)⟩
    simp only [prefixLen, dst]
    omega

theorem mem_copies {ctx : Nat} {ring : Option Nat} {a : Nat → Nat} {count i : Nat} (hi : i < count)
    (hl : live ring count i = true) :
    (⟨prefixLen ctx ring + a i, dst ctx ring i⟩ : Copy) ∈ copies ctx ring a count :=
  List.mem_map.mpr ⟨i, List.mem_filter.mpr ⟨List.mem_range.mpr hi, hl⟩, rfl⟩

/-- What the GPU runs: no-op copies dropped, two rows per step. -/
def accept (m : Nat → α) (ctx : Nat) (ring : Option Nat) (a : Nat → Nat) (count : Nat) : Nat → α :=
  execTwo m ((copies ctx ring a count).filter (fun c => c.src != c.dst))

theorem accept_eq {ctx : Nat} {ring : Option Nat} {a : Nat → Nat} {count : Nat} (m : Nat → α)
    (hr : ring ≠ some 0) (hs : Sorted a count) :
    accept m ctx ring a count = exec m (copies ctx ring a count) := by
  unfold accept
  rw [execTwo_eq _ _ (List.Pairwise.filter _ (copies_ordered hr hs)), exec_skip_noop]

/-- The accepted history after the call. -/
def extend (m : Nat → α) (h : Nat → α) (ctx : Nat) (ring : Option Nat) (a : Nat → Nat) (t : Nat) : α :=
  if t < ctx then h t else m (prefixLen ctx ring + a (t - ctx))

/-- **Linear cache**: row `t` of the cache is token `t` of the history, before and after. -/
theorem linear_refines {ctx count : Nat} {a : Nat → Nat} (m h : Nat → α) (hs : Sorted a count)
    (inv : ∀ t, t < ctx → m t = h t) :
    ∀ t, t < ctx + count → accept m ctx none a count t = extend m h ctx none a t := by
  intro t ht
  rw [accept_eq m (by simp) hs]
  by_cases hlt : t < ctx
  · rw [exec_other]
    · simp [extend, hlt, inv t hlt]
    · intro c hc
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp hc
      simp only [dst]; omega
  · have := exec_get _ m (copies_ordered (ctx := ctx) (ring := none) (by simp) hs) _
      (mem_copies (ctx := ctx) (a := a) (i := t - ctx) (by omega) rfl)
    simp only [dst] at this
    rw [show ctx + (t - ctx) = t by omega] at this
    rw [this]
    simp [extend, hlt]

/-- **Ring cache**: for the last `min len cap` tokens, slot `t % cap` holds token `t`. Covers a ring
that is not full yet, one that fills during this call, and a batch longer than the ring. -/
theorem ring_refines {ctx count cap : Nat} {a : Nat → Nat} (m h : Nat → α) (hcap : 0 < cap)
    (hs : Sorted a count) (inv : ∀ t, ctx - cap ≤ t → t < ctx → m (t % cap) = h t) :
    ∀ t, ctx + count - cap ≤ t → t < ctx + count →
      accept m ctx (some cap) a count (t % cap) = extend m h ctx (some cap) a t := by
  intro t h1 h2
  have hr : some cap ≠ some 0 := by simp; omega
  rw [accept_eq m hr hs]
  by_cases hlt : t < ctx
  · rw [exec_other]
    · simp only [extend, hlt, ite_true]
      exact inv t (by omega) hlt
    · intro c hc
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hc
      simp only [List.mem_filter, List.mem_range] at hi
      exact Ne.symm (mod_ne (by omega) (by omega))
  · have := exec_get _ m (copies_ordered (ctx := ctx) hr hs) _
      (mem_copies (ctx := ctx) (a := a) (i := t - ctx) (by omega) (by simp [live]; omega))
    simp only [dst] at this
    rw [show ctx + (t - ctx) = t by omega] at this
    rw [this]
    simp [extend, hlt]

/-- Groups of four run concurrently only when the first source is past the ring. Then every source is,
while every destination is inside it, so no group can read what another one writes. -/
theorem groups_disjoint {ctx cap : Nat} {a : Nat → Nat} {count i j : Nat} (hcap : 0 < cap)
    (hs : Sorted a count) (hij : i ≤ j) (hj : j < count) (h : cap ≤ prefixLen ctx (some cap) + a i) :
    ∀ k, dst ctx (some cap) k < prefixLen ctx (some cap) + a j := by
  intro k
  have := Nat.mod_lt (ctx + k) hcap
  have : a i ≤ a j := by
    rcases Nat.lt_or_eq_of_le hij with h' | h'
    · exact Nat.le_of_lt (hs i j h' hj)
    · rw [h']; exact Nat.le_refl _
  simp only [dst]
  omega

end UzuSpec.KvAccept

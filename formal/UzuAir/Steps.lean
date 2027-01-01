import UzuAir.Group
/-! Running one thread instruction by instruction inside a proof. -/
namespace UzuAir

variable {f : Fn} {size : Nat → Nat} {R W : Bytes} {ρ : Nat → Val} {rest : List Ins} {term : Term} {label : Nat}
  {m m' : Mem} {s' : State}

theorem Run.pure {i : Ins} {d : Nat} {v : Val} (h : i.value ρ = some (d, v))
    (h' : Run f size R W (.run ⟨set ρ d v, rest, term, label⟩) m s' m') :
    Run f size R W (.run ⟨ρ, i :: rest, term, label⟩) m s' m' := by
  refine .step (s1 := .run ⟨set ρ d v, rest, term, label⟩) (m1 := m) ?_ ?_ ?_ h'
  · cases i <;> first | (simp only [Ins.value] at h; cases h; done) | simp [UzuAir.step, h]
  · cases i <;> first | (simp only [Ins.value] at h; cases h; done) | simp [reads]
  · cases i <;> first | (simp only [Ins.value] at h; cases h; done) | simp [writes]

theorem Run.load {d n : Nat} {p : Opd} {b : Nat} {o : Int} (hp : p.eval ρ = .ptr b o) (hf : Fits (size b) o n)
    (hr : ∀ o', o ≤ o' → o' < o + n → R b o')
    (h' : Run f size R W (.run ⟨set ρ d (.int (UzuAir.load m b o n)), rest, term, label⟩) m s' m') :
    Run f size R W (.run ⟨ρ, .load d n p :: rest, term, label⟩) m s' m' := by
  refine .step (s1 := .run ⟨set ρ d (.int (UzuAir.load m b o n)), rest, term, label⟩) (m1 := m) ?_ ?_ ?_ h'
  · simp [UzuAir.step, hp, hf]
  · intro b' o' h
    simp only [reads, hp, span] at h
    obtain ⟨rfl, h1, h2⟩ := h; exact hr o' h1 h2
  · simp [writes]

theorem Run.store {n : Nat} {v p : Opd} {x b : Nat} {o : Int} (hv : v.eval ρ = .int x) (hp : p.eval ρ = .ptr b o)
    (hf : Fits (size b) o n) (hw : ∀ o', o ≤ o' → o' < o + n → W b o')
    (h' : Run f size R W (.run ⟨ρ, rest, term, label⟩) (UzuAir.store m b o n x) s' m') :
    Run f size R W (.run ⟨ρ, .store n v p :: rest, term, label⟩) m s' m' := by
  refine .step (s1 := .run ⟨ρ, rest, term, label⟩) (m1 := UzuAir.store m b o n x) ?_ ?_ ?_ h'
  · simp [UzuAir.step, hv, hp, hf]
  · simp [reads]
  · intro b' o' h
    simp only [writes, hp, span] at h
    obtain ⟨rfl, h1, h2⟩ := h; exact hw o' h1 h2

theorem Run.br {b : Nat} (h' : Run f size R W (enter f ρ label b) m s' m') :
    Run f size R W (.run ⟨ρ, [], .br b, label⟩) m s' m' :=
  .step rfl (by simp [reads]) (by simp [writes]) h'

theorem Run.cond {c : Opd} {v b b' : Nat} (hc : c.eval ρ = .int v)
    (h' : Run f size R W (enter f ρ label (if v = 0 then b' else b)) m s' m') :
    Run f size R W (.run ⟨ρ, [], .cond c b b', label⟩) m s' m' :=
  .step (by simp [UzuAir.step, hc]) (by simp [reads]) (by simp [writes]) h'

theorem Run.ret : Run f size R W (.run ⟨ρ, [], .ret, label⟩) m .done m :=
  .step rfl (by simp [reads]) (by simp [writes]) (.refl _ _)

/-- Number `i` of the 32-bit words in a buffer. -/
def word (m : Mem) (b i : Nat) : Nat := load m b (4 * i : Nat) 4

theorem word_lt (m : Mem) (b i : Nat) : word m b i < 2 ^ 32 := load_lt m b _ 4

theorem word_congr {m m' : Mem} {b i : Nat} (h : ∀ o : Int, 4 * i ≤ o → o < 4 * i + 4 → m' b o = m b o) :
    word m' b i = word m b i :=
  load_congr fun o h1 h2 => h o (by omega) (by omega)

theorem word_store (m : Mem) (b i v : Nat) (h : v < 2 ^ 32) : word (store m b (4 * i : Nat) 4 v) b i = v := by
  unfold word; rw [load_store]; exact Nat.mod_eq_of_lt h

theorem word_store_ne {m : Mem} {b b' i i' v : Nat} (h : b' ≠ b ∨ i' ≠ i) :
    word (store m b (4 * i : Nat) 4 v) b' i' = word m b' i' :=
  load_store_ne (by omega)

/-- Computes what a pure instruction writes, with register facts from the context. -/
macro "value" "[" hs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (simp only [Ins.value, Opd.eval, Bin.eval, Cmp.eval, set, Option.map_some, $hs,*, reduceIte, Nat.reduceEqDiff,
    Nat.reducePow]; try rfl))

end UzuAir

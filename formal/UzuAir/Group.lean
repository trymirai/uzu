import UzuAir.Ir
/-!
# A threadgroup

The threads of a group take steps in any order. Between two barriers this is one *phase*. If no thread writes a byte
that another one reads or writes in the same phase, every order gives the same memory, and each thread does what it
would do alone. So a proof about a kernel is about one thread at a time, plus disjointness.

What is assumed about the GPU:
* single steps are atomic, and a thread sees its own earlier writes;
* no thread passes `air.wg.barrier` before all others reach it, and what was read or written before it in any thread
  comes before what is read or written after it. For a barrier with memory flags 0 the specification promises the
  second half only for the threads' own order; see `Quiet`.
-/
namespace UzuAir

/-- Where a phase ends: the thread is finished or stands at a barrier. -/
def Stopped : State → Prop
  | .done => True
  | .run { code := .barrier _ :: _, .. } => True
  | _ => False

/-- One thread alone goes from `s`, `m` to `s'`, `m'`, reading only bytes in `R` and writing only bytes in `W`. -/
inductive Run (f : Fn) (size : Nat → Nat) (R W : Bytes) : State → Mem → State → Mem → Prop
  | refl (s m) : Run f size R W s m s m
  | step {s m s1 m1 s' m'} : step f size s m = some (s1, m1) → (∀ b o, reads s b o → R b o) →
      (∀ b o, writes s b o → W b o) → Run f size R W s1 m1 s' m' → Run f size R W s m s' m'

variable {f : Fn} {size : Nat → Nat} {R W : Bytes}

theorem Run.trans {s1 s2 s3 : State} {m1 m2 m3 : Mem} (h : Run f size R W s1 m1 s2 m2)
    (h' : Run f size R W s2 m2 s3 m3) : Run f size R W s1 m1 s3 m3 := by
  induction h with
  | refl => exact h'
  | step h hr hw _ ih => exact .step h hr hw (ih h')

theorem Run.frame {s s' : State} {m m' : Mem} (h : Run f size R W s m s' m') {b : Nat} {o : Int} (hw : ¬ W b o) :
    m' b o = m b o := by
  induction h with
  | refl => rfl
  | step h _ hw' _ ih => rw [ih, step_frame h (fun c => hw (hw' b o c))]

theorem stopped_step {s : State} (h : Stopped s) (m : Mem) : step f size s m = none := by
  unfold Stopped at h
  split at h
  · rfl
  · rfl
  · cases h

/-- A whole group: the state of every thread, and the memory. -/
structure Config (n : Nat) where
  threads : Fin n → State
  mem : Mem

def Config.put {n : Nat} (c : Config n) (t : Fin n) (s : State) (m : Mem) : Config n :=
  { threads := fun u => if u = t then s else c.threads u, mem := m }

/-- A thread at a barrier, after it. -/
def pass : State → State
  | .run { regs, code := .barrier _ :: rest, term, label } => .run { regs, code := rest, term, label }
  | s => s

def AtBarrier : State → Prop
  | .run { code := .barrier _ :: _, .. } => True
  | _ => False

/-- What a group can do next: a step of any thread, or all pass a barrier together. -/
inductive Next (f : Fn) (size : Nat → Nat) {n : Nat} : Config n → Config n → Prop
  | thread {c : Config n} (t : Fin n) {s m} : step f size (c.threads t) c.mem = some (s, m) →
      Next f size c (c.put t s m)
  | barrier {c : Config n} : (∀ t, AtBarrier (c.threads t)) →
      Next f size c { c with threads := fun t => pass (c.threads t) }

inductive Reach (f : Fn) (size : Nat → Nat) {n : Nat} (c : Config n) : Config n → Prop
  | refl : Reach f size c c
  | next {c' c''} : Reach f size c c' → Next f size c' c'' → Reach f size c c''

/-- No thread writes what another reads or writes. -/
def Disjoint {n : Nat} (R W : Fin n → Bytes) : Prop :=
  ∀ t u, t ≠ u → ∀ b o, W t b o → ¬ W u b o ∧ ¬ R u b o

/-- The result of a phase in which thread `t` alone ends with memory `m t`. -/
structure Merged {n : Nat} (W : Fin n → Bytes) (m0 : Mem) (m : Fin n → Mem) (m' : Mem) : Prop where
  written : ∀ t b o, W t b o → m' b o = m t b o
  rest : ∀ b o, (∀ t, ¬ W t b o) → m' b o = m0 b o

/-- During a phase every thread is somewhere on its own run. -/
structure Inside (f : Fn) (size : Nat → Nat) {n : Nat} (R W : Fin n → Bytes) (m0 : Mem) (s1 : Fin n → State)
    (m1 : Fin n → Mem) (c : Config n) : Prop where
  ahead : ∀ t, ∃ m, Run f size (R t) (W t) (c.threads t) m (s1 t) (m1 t) ∧
    ∀ b o, (∀ u, u ≠ t → ¬ W u b o) → c.mem b o = m b o
  rest : ∀ b o, (∀ t, ¬ W t b o) → c.mem b o = m0 b o

theorem Inside.step {n : Nat} {R W : Fin n → Bytes} {m0 : Mem} {s1 : Fin n → State} {m1 : Fin n → Mem}
    (hd : Disjoint R W) (hs : ∀ t, Stopped (s1 t)) {c : Config n} (I : Inside f size R W m0 s1 m1 c) {t : Fin n}
    {s : State} {m : Mem} (h : UzuAir.step f size (c.threads t) c.mem = some (s, m)) :
    Inside f size R W m0 s1 m1 (c.put t s m) := by
  obtain ⟨mt, r, e⟩ := I.ahead t
  generalize hst : c.threads t = st at r h
  cases r with
  | refl => rw [stopped_step (hs t)] at h; cases h
  | @step _ _ s2 m2 _ _ h2 hr hw r2 =>
    obtain ⟨m', h3, e3⟩ := step_local (m' := c.mem) h2
      (fun b o hb => e b o (fun u hu hW => (hd u t hu b o hW).2 (hr b o hb)))
    rw [h] at h3; cases h3
    refine ⟨fun u => ?_, fun b o hb => ?_⟩
    · by_cases hu : u = t
      · subst hu
        refine ⟨m2, by simpa [Config.put] using r2, fun b o hb => ?_⟩
        simp only [Config.put]
        by_cases hwb : writes st b o
        · exact e3 b o hwb
        · rw [step_frame h hwb, step_frame h2 hwb]; exact e b o hb
      · obtain ⟨mu, ru, eu⟩ := I.ahead u
        refine ⟨mu, by simpa [Config.put, hu] using ru, fun b o hb => ?_⟩
        simp only [Config.put]
        rw [step_frame h (fun hwb => hb t (fun e => hu e.symm) (hw b o hwb))]
        exact eu b o hb
    · simp only [Config.put]
      rw [step_frame h (fun hwb => hb t (hw b o hwb))]
      exact I.rest b o hb

/-- **When all threads have stopped, they are where they would be alone, and the memory is the merged one.** -/
theorem Inside.stopped {n : Nat} {R W : Fin n → Bytes} {m0 : Mem} {s1 : Fin n → State} {m1 : Fin n → Mem}
    (hd : Disjoint R W) {c : Config n} (I : Inside f size R W m0 s1 m1 c) (h : ∀ t, Stopped (c.threads t)) :
    c.threads = s1 ∧ Merged W m0 m1 c.mem := by
  have key : ∀ t, c.threads t = s1 t ∧ ∀ b o, (∀ u, u ≠ t → ¬ W u b o) → c.mem b o = m1 t b o := by
    intro t
    obtain ⟨m, r, e⟩ := I.ahead t
    have ht := h t
    generalize c.threads t = st at r ht
    generalize hz : s1 t = z at r
    generalize hy : m1 t = y at r
    cases r with
    | refl => exact ⟨rfl, e⟩
    | step h2 => rw [stopped_step ht] at h2; cases h2
  refine ⟨funext fun t => (key t).1, ⟨fun t b o hw => (key t).2 b o (fun u hu hW => (hd t u (Ne.symm hu) b o hw).1 hW),
    I.rest⟩⟩

/-- A thread that has not stopped can take a step: it has not failed. -/
theorem Inside.alive {n : Nat} {R W : Fin n → Bytes} {m0 : Mem} {s1 : Fin n → State} {m1 : Fin n → Mem}
    (hd : Disjoint R W) (hs : ∀ t, Stopped (s1 t)) {c : Config n} (I : Inside f size R W m0 s1 m1 c) (t : Fin n)
    (ht : ¬ Stopped (c.threads t)) : ∃ s m, UzuAir.step f size (c.threads t) c.mem = some (s, m) := by
  obtain ⟨mt, r, e⟩ := I.ahead t
  generalize c.threads t = st at r ht
  cases r with
  | refl => exact absurd (hs t) ht
  | step h2 hr _ _ =>
    obtain ⟨m', h3, _⟩ := step_local (m' := c.mem) h2
      (fun b o hb => e b o (fun u hu hW => (hd u t hu b o hW).2 (hr b o hb)))
    exact ⟨_, _, h3⟩

/-- What has to be shown about a kernel, phase by phase: the lone run of each thread, and that they do not meet.
`post` is about the final memory. -/
inductive Good (f : Fn) (size : Nat → Nat) {n : Nat} (post : Mem → Prop) : (Fin n → State) → Mem → Prop
  | last {s0 m0} (R W : Fin n → Bytes) (m1 : Fin n → Mem) : Disjoint R W →
      (∀ t, Run f size (R t) (W t) (s0 t) m0 .done (m1 t)) → (∀ m, Merged W m0 m1 m → post m) →
      Good f size post s0 m0
  | phase {s0 m0} (R W : Fin n → Bytes) (s1 : Fin n → State) (m1 : Fin n → Mem) : 0 < n → Disjoint R W →
      (∀ t, Run f size (R t) (W t) (s0 t) m0 (s1 t) (m1 t)) → (∀ t, AtBarrier (s1 t)) →
      (∀ m, Merged W m0 m1 m → Good f size post (fun t => pass (s1 t)) m) → Good f size post s0 m0

/-- A configuration from which everything goes well. -/
inductive Fine (f : Fn) (size : Nat → Nat) {n : Nat} (post : Mem → Prop) (c : Config n) : Prop
  | last (R W : Fin n → Bytes) (m0 : Mem) (m1 : Fin n → Mem) : Disjoint R W →
      Inside f size R W m0 (fun _ => .done) m1 c → (∀ m, Merged W m0 m1 m → post m) → Fine f size post c
  | phase (R W : Fin n → Bytes) (m0 : Mem) (s1 : Fin n → State) (m1 : Fin n → Mem) : 0 < n → Disjoint R W →
      Inside f size R W m0 s1 m1 c → (∀ t, AtBarrier (s1 t)) →
      (∀ m, Merged W m0 m1 m → Good f size post (fun t => pass (s1 t)) m) → Fine f size post c

theorem AtBarrier.stopped {s : State} (h : AtBarrier s) : Stopped s := by
  unfold AtBarrier at h
  split at h
  · trivial
  · cases h

theorem Good.fine {n : Nat} {post : Mem → Prop} {c : Config n} (h : Good f size post c.threads c.mem) :
    Fine f size post c := by
  cases h with
  | last R W m1 hd hr hp => exact .last R W c.mem m1 hd ⟨fun t => ⟨_, hr t, fun _ _ _ => rfl⟩, fun _ _ _ => rfl⟩ hp
  | phase R W s1 m1 hn hd hr hb hp =>
    exact .phase R W c.mem s1 m1 hn hd ⟨fun t => ⟨_, hr t, fun _ _ _ => rfl⟩, fun _ _ _ => rfl⟩ hb hp

theorem Fine.next {n : Nat} {post : Mem → Prop} {c c' : Config n} (h : Fine f size post c) (hn : Next f size c c') :
    Fine f size post c' := by
  cases h with
  | last R W m0 m1 hd I hp =>
    cases hn with
    | thread t hs => exact .last R W m0 m1 hd (I.step (s1 := fun _ => .done) hd (fun _ => True.intro) hs) hp
    | barrier hb =>
      have := (I.stopped hd (fun t => (hb t).stopped)).1
      refine .last R W m0 m1 hd ?_ hp
      have e : (fun t => pass (c.threads t)) = c.threads := by rw [this]; rfl
      rw [e]; exact I
  | phase R W m0 s1 m1 hn0 hd I hb hp =>
    cases hn with
    | thread t hs => exact .phase R W m0 s1 m1 hn0 hd (I.step hd (fun t => (hb t).stopped) hs) hb hp
    | barrier hb' =>
      obtain ⟨e, hm⟩ := I.stopped hd (fun t => (hb' t).stopped)
      refine Good.fine (c := ⟨_, _⟩) ?_
      simp only [e]; exact hp _ hm

/-- **Every order of steps is right.** Whatever the threads' order was: a thread that is neither finished nor waiting
can go on, all wait for the same barrier or none does when nobody can step, and once all are done `post` holds. -/
theorem Good.correct {n : Nat} {post : Mem → Prop} {c c' : Config n} (h : Good f size post c.threads c.mem)
    (hr : Reach f size c c') :
    (∀ t, ¬ Stopped (c'.threads t) → ∃ s m, step f size (c'.threads t) c'.mem = some (s, m)) ∧
    ((∀ t, Stopped (c'.threads t)) → (∀ t, AtBarrier (c'.threads t)) ∨
      (∀ t, c'.threads t = .done) ∧ post c'.mem) := by
  have g : Fine f size post c' := by
    induction hr with
    | refl => exact h.fine
    | next _ hn ih => exact ih.next hn
  cases g with
  | last R W m0 m1 hd I hp =>
    refine ⟨I.alive (s1 := fun _ => .done) hd (fun _ => True.intro), fun hs => .inr ?_⟩
    obtain ⟨e, hm⟩ := I.stopped hd hs
    exact ⟨fun t => by rw [e], hp _ hm⟩
  | phase R W m0 s1 m1 hn hd I hb hp =>
    refine ⟨I.alive hd (fun t => (hb t).stopped), fun hs => .inl ?_⟩
    obtain ⟨e, _⟩ := I.stopped hd hs
    rw [e]; exact hb

/-- Nothing read or written in the second phase was written by another thread in the first. Then a barrier between
them that orders only the threads is enough: no value has to travel from one thread to another. What remains assumed is
that a read before such a barrier is not affected by a write after it. -/
def Quiet {n : Nat} (W1 R2 W2 : Fin n → Bytes) : Prop :=
  ∀ t u, t ≠ u → ∀ b o, W1 t b o → ¬ R2 u b o ∧ ¬ W2 u b o

end UzuAir

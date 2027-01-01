import Lean.Elab.Command
import UzuAir
import UzuSpec

/-! Fails the build if any theorem rests on `sorry`, `native_decide` or an added axiom. -/
open Lean Elab Command

run_cmd do
  let env ← getEnv
  let names := env.constants.fold (init := #[]) fun acc name c =>
    match c with
    | ConstantInfo.thmInfo _ => if [`UzuSpec, `UzuAir].any (·.isPrefixOf name) && !name.isInternal then acc.push name else acc
    | _ => acc
  let mut bad : Array (Name × Name) := #[]
  for name in names do
    for a in ← liftCoreM (collectAxioms name) do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains a do bad := bad.push (name, a)
  if bad.isEmpty then logInfo m!"{names.size} theorems, standard axioms only"
  else throwError "non-standard axioms: {bad}"

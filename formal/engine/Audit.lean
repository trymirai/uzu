import Lean.Elab.Command
import UzuEngine

/-! Fails if a theorem about the translated code rests on `sorry`, `native_decide` or an added axiom. -/
open Lean Elab Command

run_cmd do
  let env ← getEnv
  let names := env.constants.fold (init := #[]) fun acc thm c =>
    match c with
    | ConstantInfo.thmInfo _ => if (`UzuEngine).isPrefixOf thm && !thm.isInternal then acc.push thm else acc
    | _ => acc
  let mut bad : Array (Name × Name) := #[]
  for thm in names do
    for a in ← liftCoreM (collectAxioms thm) do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains a do bad := bad.push (thm, a)
  if bad.isEmpty then logInfo m!"{names.size} theorems, standard axioms only"
  else throwError "non-standard axioms: {bad}"

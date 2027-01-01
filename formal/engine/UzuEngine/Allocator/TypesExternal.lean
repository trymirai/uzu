-- Hand-written: standard-library types Aeneas has no model for.
module
public import Aeneas
@[expose] public section
open Aeneas Aeneas.Std Result ControlFlow Error
set_option linter.dupNamespace false
set_option linter.hashCommand false
set_option linter.unusedVariables false
set_option linter.style.whitespace false
set_option linter.style.setOption false
set_option linter.style.longLine false
set_option linter.internalConstructors false

/-- [alloc::rcs::arc::Arc]
    Source: '/rustc/library/alloc/src/rcs/arc.rs', lines 265:0-271:1
    Name pattern: [alloc::rcs::arc::Arc]
    Visibility: public

    `id` tells which allocation the pointer refers to, so two buffers with equal contents stay different. -/
@[rust_type "alloc::rcs::arc::Arc"]
structure alloc.rcs.arc.Arc (T : Type u) : Type u where
  id : Nat
  value : T

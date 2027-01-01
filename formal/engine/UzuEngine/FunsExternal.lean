-- Hand-written: what the standard-library functions Aeneas has no model for do. These definitions are
-- trusted; compare them with the Rust documentation when one changes.
module
public import Aeneas
public import UzuEngine.Types
@[expose] public section
open Aeneas Aeneas.Std Result ControlFlow Error
set_option linter.dupNamespace false
set_option linter.hashCommand false
set_option linter.unusedVariables false
set_option linter.style.whitespace false
set_option linter.style.setOption false
set_option linter.style.longLine false
set_option linter.internalConstructors false

/- You can set the `maxHeartbeats` value with the `-max-heartbeats` CLI option -/
set_option maxHeartbeats 1000000

/- You can set the `maxRecDepth` value with the `-max-recdepth` CLI option -/
set_option maxRecDepth 2048
open UzuEngine

/-- [core::option::{core::option::Option<T>}::map_or]:
    Source: '/rustc/library/core/src/option.rs', lines 1224:4-1227:28
    Name pattern: [core::option::{core::option::Option<@T>}::map_or]
    Visibility: public -/
@[rust_fun "core::option::{core::option::Option<@T>}::map_or"]
def core.option.Option.map_or
  {T : Type _} {U : Type _} {F : Type _} (opsfunctionFnOnceFTupleTUInst :
  core.ops.function.FnOnce F T U) (self : Option T) (default : U) (f : F) : Result U :=
  match self with
  | none => ok default
  | some x => opsfunctionFnOnceFTupleTUInst.call_once f x

/-- [core::option::{impl core::cmp::PartialEq<core::option::Option<T>> for core::option::Option<T>}::eq]:
    Source: '/rustc/library/core/src/option.rs', lines 2441:4-2441:38
    Name pattern: [core::option::{core::cmp::PartialEq<core::option::Option<@T>, core::option::Option<@T>>}::eq]
    Visibility: public -/
@[rust_fun
  "core::option::{core::cmp::PartialEq<core::option::Option<@T>, core::option::Option<@T>>}::eq"]
def core.option.Option.Insts.CoreCmpPartialEqOption.eq
  {T : Type _} (cmpPartialEqInst : core.cmp.PartialEq T T) (self other : Option T) : Result Bool :=
  match self, other with
  | some x, some y => cmpPartialEqInst.eq x y
  | none, none => ok true
  | _, _ => ok false

/-- [core::slice::{[T]}::is_sorted_by]:
    Source: '/rustc/library/core/src/slice/mod.rs', lines 4807:4-4809:39
    Name pattern: [core::slice::{[@T]}::is_sorted_by]
    Visibility: public -/
@[rust_fun "core::slice::{[@T]}::is_sorted_by"]
def core.slice.Slice.is_sorted_by
  {T : Type _} {F : Type _} (opsfunctionFnMutFPairSharedATSharedATBoolInst :
  core.ops.function.FnMut F (T × T) Bool) (self : Slice T) (f : F) : Result Bool :=
  go self.val f
where
  go : List T → F → Result Bool
    | x :: y :: rest, f => do
      let (b, f) ← opsfunctionFnMutFPairSharedATSharedATBoolInst.call_mut f (x, y)
      if b then go (y :: rest) f else ok false
    | _, _ => ok true

/-- [core::bool::{bool}::then_some]:
    Source: '/rustc/library/core/src/bool.rs', lines 38:4-38:72
    Name pattern: [core::bool::{bool}::then_some]
    Visibility: public -/
@[rust_fun "core::bool::{bool}::then_some"]
def core.bool.Bool.then_some {T : Type _} (b : Bool) (x : T) : Result (Option T) := ok (if b then some x else none)

/-- [core::num::{u32}::saturating_mul]:
    Source: '/rustc/library/core/src/num/uint_macros.rs', lines 2679:8-2679:60
    Name pattern: [core::num::{u32}::saturating_mul]
    Visibility: public -/
@[rust_fun "core::num::{u32}::saturating_mul"]
def core.num.U32.saturating_mul (x y : Std.U32) : Result Std.U32 := UScalar.tryMk .U32 (min (x.val * y.val) U32.max)

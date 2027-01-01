-- Hand-written: what the standard-library functions Aeneas has no model for do. These definitions are
-- trusted; compare them with the Rust documentation when one changes.
module
public import Aeneas
public import UzuEngine.Allocator.Types
@[expose] public section
open Aeneas Aeneas.Std Result ControlFlow Error
set_option linter.dupNamespace false
set_option linter.hashCommand false
set_option linter.unusedVariables false
set_option linter.style.whitespace false
set_option linter.style.setOption false
set_option linter.style.longLine false
set_option linter.internalConstructors false
open UzuEngine.Allocator

/-- The position of the lowest set bit, or `bits` when there is none. -/
def trailingZeros (bits x : Nat) : Nat := ((List.range bits).find? (x.testBit ·)).getD bits

/-- [core::num::{u8}::trailing_zeros]:
    Source: '/rustc/library/core/src/num/uint_macros.rs', lines 254:8-254:48; this code is generated from a macro invocation at: '/rustc/library/core/src/num/mod.rs', lines 594:4-618:5
    Name pattern: [core::num::{u8}::trailing_zeros]
    Visibility: public -/
@[rust_fun "core::num::{u8}::trailing_zeros"]
def core.num.U8.trailing_zeros (x : Std.U8) : Result Std.U32 := UScalar.tryMk .U32 (trailingZeros 8 x.val)

/-- [core::num::{u64}::trailing_zeros]:
    Source: '/rustc/library/core/src/num/uint_macros.rs', lines 254:8-254:48; this code is generated from a macro invocation at: '/rustc/library/core/src/num/mod.rs', lines 1331:4-1355:5
    Name pattern: [core::num::{u64}::trailing_zeros]
    Visibility: public -/
@[rust_fun "core::num::{u64}::trailing_zeros"]
def core.num.U64.trailing_zeros (x : Std.U64) : Result Std.U32 := UScalar.tryMk .U32 (trailingZeros 64 x.val)

/-- [core::num::{usize}::ilog2]:
    Source: '/rustc/library/core/src/num/uint_macros.rs', lines 1903:8-1903:39; this code is generated from a macro invocation at: '/rustc/library/core/src/num/mod.rs', lines 1461:4-1485:5
    Name pattern: [core::num::{usize}::ilog2]
    Visibility: public -/
@[rust_fun "core::num::{usize}::ilog2"]
def core.num.Usize.ilog2 (x : Std.Usize) : Result Std.U32 :=
  if x.val = 0 then fail panic else UScalar.tryMk .U32 x.val.log2

/-- [alloc::rcs::arc::{impl core::clone::Clone for alloc::rcs::arc::Arc<T>}::clone]:
    Source: '/rustc/library/alloc/src/rcs/arc.rs', lines 2514:4-2514:32
    Name pattern: [alloc::rcs::arc::{core::clone::Clone<alloc::rcs::arc::Arc<@T>>}::clone]
    Visibility: public -/
@[rust_fun
  "alloc::rcs::arc::{core::clone::Clone<alloc::rcs::arc::Arc<@T>>}::clone"]
def alloc.rcs.arc.Arc.Insts.CoreCloneClone.clone
  {T : Type _} {A : Type _} (coreallocAllocatorCloneInst :
  core.alloc.AllocatorClone A) (self : alloc.rcs.arc.Arc T) : Result (alloc.rcs.arc.Arc T) :=
  ok self

/-- [alloc::vec::{alloc::vec::Vec<T>}::pop]:
    Source: '/rustc/library/alloc/src/vec/mod.rs', lines 2927:4-2927:38
    Name pattern: [alloc::vec::{alloc::vec::Vec<@T>}::pop]
    Visibility: public -/
@[rust_fun "alloc::vec::{alloc::vec::Vec<@T>}::pop"]
def alloc.vec.Vec.pop
  {T : Type _} (A : Type _) (self : alloc.vec.Vec T) : Result ((Option T) × (alloc.vec.Vec T)) :=
  ok (self.val.getLast?, .from self.val.dropLast (by have := self.property; simp; omega))

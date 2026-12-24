#pragma once

#include <metal_stdlib>
#include "defines.h"

using namespace metal;

#ifdef DSL_ANALYZE
#define DSL_META(...) [[clang::annotate("", __VA_ARGS__)]]
#else
#define DSL_META(...)
#endif

#define VARIANTS(TYPENAME, ...) DSL_META("dsl.variants", #TYPENAME, #__VA_ARGS__)
#define AUTOVARIANTS(NAME, EXPR, ...) DSL_META("dsl.autovariants", #NAME, UZU_XSTR(EXPR), #__VA_ARGS__)
#define CONSTRAINT(C) DSL_META("dsl.constraint", UZU_XSTR(C))
#define REQUIRE(R) DSL_META("dsl.require", UZU_XSTR(R))
#define PUBLIC DSL_META("dsl.public")
#define PERSISTENT DSL_META("dsl.persistent")
#define KERNEL(NAME) DSL_META("dsl.kernel") void NAME

#define SPECIALIZE DSL_META("dsl.specialize")
#define AUTOSPECIALIZE(EXPR) DSL_META("dsl.autospecialize", UZU_XSTR(EXPR))
#define SPECIALIZE_IF(EXPR) DSL_META("dsl.specialize_if", UZU_XSTR(EXPR))
#define OPTIONAL(EXPR) DSL_META("dsl.optional", UZU_XSTR(EXPR))

#define THREADGROUP(EXPR) DSL_META("dsl.threadgroup", UZU_XSTR(EXPR))

#define AXIS(TDS, TPG) DSL_META("dsl.axis", UZU_XSTR(TDS), UZU_XSTR(TPG))
#define GROUPS(EXPR) DSL_META("dsl.groups", UZU_XSTR(EXPR))
#define THREADS(EXPR) DSL_META("dsl.threads", UZU_XSTR(EXPR))

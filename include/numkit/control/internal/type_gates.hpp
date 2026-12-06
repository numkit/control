/// @file type_gates.hpp
/// @ingroup group_control
// toolboxes/control/include/numkit/control/internal/type_gates.hpp
//
// Shared <fn>_argcheck cores for toolboxes/control (argcheck
// separation, dev-docs/todo/argcheck_separation.md — boundary rule:
// raw arguments in, all message digestion here; call sites are one
// pass-through line). PRIVATE to control TUs — not part of the public
// library API.
//
// Rejection classes reference-probed against R2025b on 2026-09-18
// (build/probe9..11_control_ref.m). The reference coerces broad — and
// per-entry different — numeric classes: lyap/dlyap even take int8 and
// char; ctrb/obsv/acker reject integer matrices at the matmul layer;
// tf's coefficients reject logical while filt's numerator accepts even
// strings; lsim coerces int8 u but rejects int8 t. The gates below
// mirror those per-entry sets instead of one blanket rule.

#pragma once

#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/control/internal/lti_object.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>   // mtypeName (got-clauses)

namespace numkit::control::internal {

/// @addtogroup group_control
/// @{

/// Render "2x3x4" for got-clauses.
inline keel::String shapeOf(const Value &v)
{
    return v.shapeString();
}

/// @brief Coercion-set gate: double / complex / single / logical /
/// integer / char pass (the element reads coerce exactly like the
/// reference's double() paths); cell / string / struct are the
/// inputType rejection class.
///
/// Used by the lyap/dlyap family where the reference accepts every
/// numeric class plus char (probed: lyap(int8 A), lyap('12' A) both
/// compute).
inline void requireCoercibleMatrix(const Value &v, keel::StringRef fn,
                                   keel::StringRef argName, keel::i32 argNum)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX
        || t == ValueType::SINGLE || t == ValueType::LOGICAL
        || t == ValueType::CHAR || isIntegerType(t))
        return;
    throw Error(keel::format("{}: input {} ({}) must be a numeric "
                             "or char matrix (got a {} {} array).",
                             fn, argNum, argName, shapeOf(v), mtypeName(t)),
                0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
}

/// @brief Numeric-only gate (no char): for entries whose reference
/// rejects char/code-value coercion on a given argument (acker's pole
/// vector — MATLAB:zeros:invalidStringInput) while still coercing
/// single/logical/integer.
inline void requireNumericInput(const Value &v, keel::StringRef fn,
                                keel::StringRef argName, keel::i32 argNum)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX
        || t == ValueType::SINGLE || t == ValueType::LOGICAL
        || isIntegerType(t))
        return;
    throw Error(keel::format("{}: input {} ({}) must be a numeric "
                             "vector (got a {} {} array).",
                             fn, argNum, argName, shapeOf(v), mtypeName(t)),
                0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
}

/// @brief Integer-matrix rejection for the ctrb/obsv/acker/ss2ss
/// family: the reference fails on integer operands inside its matmul
/// (MATLAB:mtimes:integerNotSupported / mrdivide:integerLinearAlgebra),
/// while double/single/logical/char coerce fine.
inline void requireNonIntegerMatrix(const Value &v, keel::StringRef fn,
                                    keel::StringRef argName, keel::i32 argNum)
{
    if (!isIntegerType(v.type()))
        return;
    throw Error(keel::format("{}: input {} ({}) must not be an "
                             "integer matrix — integer matrix products are "
                             "unsupported; convert with double() (got a {} {} array).",
                             fn, argNum, argName, shapeOf(v), mtypeName(v.type())),
                0, 0, fn, "",
                keel::format("numkit:{}:integerUnsupported", fn));
}

/// @brief Real-kernel stub for entries whose reference computes
/// complex results but whose kernel here is double-only
/// (lyap/dlyap A,Q; ctrb/obsv A,B,C; acker A; ss2ss T; lsim u,x0).
/// Rejecting honestly beats the silent imaginary-part drop the raw
/// elemAsDouble reads used to perform (bugs/opened/control/complex-kernels.md).
inline void requireRealKernelInput(const Value &v, keel::StringRef fn,
                                   keel::StringRef argName, keel::i32 argNum)
{
    if (!v.isComplex())
        return;
    throw Error(keel::format("{}: input {} ({}) is complex — complex "
                             "kernels are not supported yet; the reference "
                             "computes a complex result here, so refusing beats "
                             "returning a wrong real one (got a {} complex array).",
                             fn, argNum, argName, shapeOf(v)),
                0, 0, fn, "",
                keel::format("numkit:{}:complexUnsupported", fn));
}

/// @brief Single-result stub: acker with any single input returns a
/// single-class result in the reference; the kernel is double-only, so
/// single is rejected with its own identifier instead of a wrong-class
/// answer (bugs/opened/control/single-float-inputs.md).
inline void requireDoubleOnlyInput(const Value &v, keel::StringRef fn,
                                   keel::StringRef argName, keel::i32 argNum)
{
    if (v.type() != ValueType::SINGLE)
        return;
    throw Error(keel::format("{}: input {} ({}) is single — single "
                             "inputs produce a single result in the reference "
                             "engine; convert with double() (got a {} single array).",
                             fn, argNum, argName, shapeOf(v)),
                0, 0, fn, "",
                keel::format("numkit:{}:singleUnsupported", fn));
}

/// @brief LTI-model gate for sys-args (predicates, gramians,
/// transforms): the argument must be a struct tagged kind ∈
/// {tf, zpk, ss}; frd is accepted only where the reference takes it
/// (issiso/isproper do; order/gram reject it — probed R2025b).
/// Everything else is the inputType rejection class (the reference
/// answers MATLAB:UndefinedFunction on untyped args).
inline void requireLtiModel(const Value &sys, keel::StringRef fn,
                            bool acceptFrD = false)
{
    const keel::String k = ltiKindOf(sys);
    if (k == "tf" || k == "zpk" || k == "ss" || (acceptFrD && k == "frd"))
        return;
    keel::String msg = keel::format("{}: input 1 (sys) must be an LTI model struct (tf/zpk/ss", fn);
    if (acceptFrD) msg.append("/frd");
    msg.append(") — built by tf/zpk/ss");
    if (acceptFrD) msg.append("/frd");
    msg.append(" (got ");
    if (sys.isStruct()) {
        msg.append("an untagged struct");
    } else {
        keel::format_into(msg, "a {}", mtypeName(sys.type()));
    }
    msg.append(" array).");
    throw Error(msg.as_ref(), 0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
}

/// @brief Coerce a coercible operand (single / logical / char /
/// integer; string too when the caller's probed contract allows it)
/// to a double matrix of the same shape; complex and non-coercible
/// classes (cell / struct) pass through UNCHANGED so the caller's
/// type gate voices the rejection. Callers gate the accepted classes
/// per-function first — the reference's coercion set differs per
/// entry (probed R2025b 2026-09-18).
inline Value coerceToDoubleMatrix(const Value &v,
                                  keel::Allocator *mr = nullptr)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return v;
    if (t == ValueType::STRING) {
        // String scalars coerce like char rows (filt's numerator).
        const auto sv = v.toString();
        Value out = Value::matrix(1, sv.size(), ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        for (keel::usize i = 0; i < sv.size(); ++i)
            od[i] = keel::as<keel::f64>(keel::as<keel::u8>(sv.data()[i]));
        return out;
    }
    if (t == ValueType::SINGLE || t == ValueType::LOGICAL
        || t == ValueType::CHAR || isIntegerType(t)) {
        Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
        v.copyAsDouble(out.doubleDataMut());
        return out;
    }
    return v;
}

/// @brief Copy all elements of `v` into a flat `f64` array using SIMD conversion.
inline keel::Array<keel::f64> readDoubleVec(const Value &v, keel::Allocator *mr = nullptr)
{
    keel::Array<keel::f64> out(v.numel(), mr);
    v.copyAsDouble(out.as_mut_ref());
    return out;
}

/// @brief Copy all elements of `v` into a flat `c64` array using SIMD conversion.
inline keel::Array<keel::c64> readComplexVec(const Value &v, keel::Allocator *mr = nullptr)
{
    keel::Array<keel::c64> out(v.numel(), mr);
    v.copyAsComplex(out.as_mut_ref());
    return out;
}

/// @} group_control

} // namespace numkit::control::internal

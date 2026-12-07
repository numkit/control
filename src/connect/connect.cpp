// toolboxes/control/src/connect/connect.cpp
//
// LTI interconnections in transfer-function arithmetic. Each entry
// point first converts the inputs to (num, den) coefficient rows
// via the existing toolboxes/builtin (zp2tf) and toolboxes/control (ss2tf
// helper) primitives, then performs the polynomial arithmetic, and
// finally hands a `tf` struct back to the caller.
//
// Polynomial multiplication uses signal::conv. Polynomial addition
// is done locally (right-aligned, longer length wins).

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <stem/control.h>
#include <numkit/control/connect/connect.hpp>
#include <numkit/control/lti/lti.hpp>
#include <numkit/control/conversion/conversion.hpp>

#include <numkit/control/internal/lti_object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/argcheck.hpp>


namespace numkit::control {

namespace {

bool hasKind(const Value &sys, const char *want) {
    return internal::isLtiKind(sys, want);
}

keel::f64 sampleTime(const Value &sys) {
    return internal::ltiSampleTime(sys, -1.0);
}

keel::Array<keel::f64> coeffsReal(const Value &v, keel::Allocator *alloc) {
    keel::Array<keel::f64> out(v.numel(), alloc);
    v.copyAsDouble(out.as_mut_ref());
    return out;
}

Value rowOf(keel::ArrayRef<keel::f64> v, keel::Allocator *mr) {
    return Value::fromRow(v, mr);
}

struct NumDen { keel::Array<keel::f64> num, den; };

NumDen toNumDen(const Value &sys, keel::Allocator *mr) {
    if (!internal::isLtiModel(sys)) {
        if (sys.numel() == 1)
            return {keel::Array<keel::f64>{sys.toScalar()}, keel::Array<keel::f64>{1.0}};
        throw Error("control connect: a numeric system must be a scalar gain",
                    0, 0, "control", "", "numkit:control:kind");
    }
    const Value &d = internal::ltiStruct(sys);
    if (hasKind(sys, "tf")) {
        return {coeffsReal(d.field("num"), mr), coeffsReal(d.field("den"), mr)};
    }
    if (hasKind(sys, "zpk")) {
        auto [num, den] = zp2tf(d.field("z"), d.field("p"), d.field("k"), mr);
        return {coeffsReal(num, mr), coeffsReal(den, mr)};
    }
    if (hasKind(sys, "ss")) {
        auto [num, den] = ss2tf(d.field("A"), d.field("B"),
                                d.field("C"), d.field("D"), /*iu=*/1, mr);
        return {coeffsReal(num, mr), coeffsReal(den, mr)};
    }
    throw Error("control connect: expected tf/zpk/ss model",
                0, 0, "control", "", "numkit:control:kind");
}

keel::f64 Ts_combine(keel::f64 Ts1, keel::f64 Ts2, const char *op) {
    if (Ts1 == 0.0 && Ts2 == 0.0) return 0.0;
    if (Ts1 == Ts2) return Ts1;
    if (Ts1 == -1.0) return Ts2;
    if (Ts2 == -1.0) return Ts1;
    throw Error(keel::format("control {}: sample times must match (Ts mismatch)", op),
                0, 0, op, "", "numkit:control:Ts");
}

void connect_sys_argcheck(const Value &sys) {
    if (!internal::isLtiModel(sys)) {
        if (sys.numel() == 1) return;
        throw Error("control connect: a numeric system must be a scalar gain",
                    0, 0, "control", "", "numkit:control:kind");
    }
    if (!hasKind(sys, "tf") && !hasKind(sys, "zpk") && !hasKind(sys, "ss"))
        throw Error("control connect: expected tf/zpk/ss model",
                    0, 0, "control", "", "numkit:control:kind");
}

void series_argcheck(const Value &sys1, const Value &sys2) {
    connect_sys_argcheck(sys1);
    connect_sys_argcheck(sys2);
}

void parallel_argcheck(const Value &sys1, const Value &sys2) {
    connect_sys_argcheck(sys1);
    connect_sys_argcheck(sys2);
}

void feedback_argcheck(const Value &G, const Value &H, keel::i32 sign) {
    if (sign != 1 && sign != -1) {
        throw Error("feedback: sign must be 1 or -1", 0, 0, "feedback", "",
                    "numkit:feedback:signNotChoice");
    }
    connect_sys_argcheck(G);
    connect_sys_argcheck(H);
}

} // anonymous

Value series(const Value &sys1, const Value &sys2, keel::Allocator *mr)
{
    series_argcheck(sys1, sys2);
    auto scratch = keel::get_scratch(mr);
    auto a = toNumDen(sys1, scratch.allocator());
    auto b = toNumDen(sys2, scratch.allocator());
    auto r = stem::control::tf_series(a.num.as_ref(), a.den.as_ref(),
                                      b.num.as_ref(), b.den.as_ref(),
                                      scratch.allocator());
    const keel::f64 Ts = Ts_combine(sampleTime(sys1), sampleTime(sys2), "series");
    return tf(rowOf(r->num.as_ref(), mr), rowOf(r->den.as_ref(), mr), Ts, mr);
}

Value parallel(const Value &sys1, const Value &sys2, keel::Allocator *mr)
{
    parallel_argcheck(sys1, sys2);
    auto scratch = keel::get_scratch(mr);
    auto a = toNumDen(sys1, scratch.allocator());
    auto b = toNumDen(sys2, scratch.allocator());
    auto r = stem::control::tf_parallel(a.num.as_ref(), a.den.as_ref(),
                                        b.num.as_ref(), b.den.as_ref(),
                                        scratch.allocator());
    const keel::f64 Ts = Ts_combine(sampleTime(sys1), sampleTime(sys2), "parallel");
    return tf(rowOf(r->num.as_ref(), mr), rowOf(r->den.as_ref(), mr), Ts, mr);
}

Value feedback(const Value &G, const Value &H, keel::i32 sign, keel::Allocator *mr)
{
    feedback_argcheck(G, H, sign);
    auto scratch = keel::get_scratch(mr);
    auto g = toNumDen(G, scratch.allocator());
    auto h = toNumDen(H, scratch.allocator());
    auto r = stem::control::tf_feedback(g.num.as_ref(), g.den.as_ref(),
                                        h.num.as_ref(), h.den.as_ref(),
                                        keel::as<keel::f64>(sign),
                                        scratch.allocator());
    const keel::f64 Ts = Ts_combine(sampleTime(G), sampleTime(H), "feedback");
    return tf(rowOf(r->num.as_ref(), mr), rowOf(r->den.as_ref(), mr), Ts, mr);
}

} // namespace numkit::control

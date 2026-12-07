// LTI block-diagram interconnections: series, parallel, feedback.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <stem/control.h>

namespace numkit::control {

namespace {

keel::f64 combineTs(keel::f64 ts1, keel::f64 ts2, const char *op)
{
    if (ts1 == 0.0 && ts2 == 0.0) return 0.0;
    if (ts1 == ts2) return ts1;
    if (ts1 == -1.0) return ts2;
    if (ts2 == -1.0) return ts1;
    throw Error(keel::format("control {}: sample times must match (Ts mismatch)", op),
                0, 0, op, "", "numkit:control:Ts");
}

void validateConnectBlock(const Value &sys)
{
    if (!detail::isLtiModel(sys)) {
        if (sys.numel() == 1u) return;
        throw Error("control connect: a numeric system must be a scalar gain",
                    0, 0, "control", "", "numkit:control:kind");
    }
    if (!detail::isLtiKind(sys, "tf") && !detail::isLtiKind(sys, "zpk") && !detail::isLtiKind(sys, "ss"))
        throw Error("control connect: expected tf/zpk/ss model",
                    0, 0, "control", "", "numkit:control:kind");
}

keel::Pair<keel::Array<keel::f64>, keel::Array<keel::f64>>
blockNumDen(const Value &sys, keel::Allocator *mr)
{
    if (!detail::isLtiModel(sys)) {
        return {keel::Array<keel::f64>{sys.toScalar()}, keel::Array<keel::f64>{1.0}};
    }
    return detail::extractOpenLoopNumDen(sys, "control", mr);
}

keel::i32 parseFeedbackSign(const Value &signVal)
{
    if (signVal.isUnset() || signVal.isEmpty()) return -1;
    const keel::f64 sv = argcheck::expectedReal(signVal, 3, "sign", "feedback");
    argcheck::expectedInteger(sv, 3, "sign", "feedback");
    if (sv != 1.0 && sv != -1.0)
        throw Error("feedback: sign must be 1 or -1", 0, 0, "feedback", "", "numkit:feedback:signNotChoice");
    return keel::as<keel::i32>(sv);
}

} // namespace

Value series(const Value &sys1, const Value &sys2,
             keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys1, sys2, opts), 2u, 10u, "series");
    validateConnectBlock(sys1);
    validateConnectBlock(sys2);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto [n1, d1] = blockNumDen(sys1, scratch.allocator());
    auto [n2, d2] = blockNumDen(sys2, scratch.allocator());
    const auto r = stem::control::tf_series(n1.as_ref(), d1.as_ref(),
                                            n2.as_ref(), d2.as_ref(),
                                            scratch.allocator());
    const keel::f64 ts = combineTs(detail::ltiSampleTime(sys1, -1.0),
                                   detail::ltiSampleTime(sys2, -1.0), "series");
    return tf(Value::fromRow(r->num.as_ref(), mr), Value::fromRow(r->den.as_ref(), mr),
              Value::scalar(ts, mr), {}, mr);
}

Value parallel(const Value &sys1, const Value &sys2,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    validateConnectBlock(sys1);
    validateConnectBlock(sys2);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto [n1, d1] = blockNumDen(sys1, scratch.allocator());
    auto [n2, d2] = blockNumDen(sys2, scratch.allocator());
    const auto r = stem::control::tf_parallel(n1.as_ref(), d1.as_ref(),
                                              n2.as_ref(), d2.as_ref(),
                                              scratch.allocator());
    const keel::f64 ts = combineTs(detail::ltiSampleTime(sys1, -1.0),
                                   detail::ltiSampleTime(sys2, -1.0), "parallel");
    return tf(Value::fromRow(r->num.as_ref(), mr), Value::fromRow(r->den.as_ref(), mr),
              Value::scalar(ts, mr), {}, mr);
}

Value feedback(const Value &g, const Value &h, const Value &signVal,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(g, h, signVal, opts), 2u, 10u, "feedback");
    const keel::i32 sign = parseFeedbackSign(signVal);
    validateConnectBlock(g);
    validateConnectBlock(h);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto [gn, gd] = blockNumDen(g, scratch.allocator());
    auto [hn, hd] = blockNumDen(h, scratch.allocator());
    const auto r = stem::control::tf_feedback(gn.as_ref(), gd.as_ref(),
                                              hn.as_ref(), hd.as_ref(),
                                              keel::as<keel::f64>(sign),
                                              scratch.allocator());
    const keel::f64 ts = combineTs(detail::ltiSampleTime(g, -1.0),
                                   detail::ltiSampleTime(h, -1.0), "feedback");
    return tf(Value::fromRow(r->num.as_ref(), mr), Value::fromRow(r->den.as_ref(), mr),
              Value::scalar(ts, mr), {}, mr);
}

} // namespace numkit::control

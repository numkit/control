// LTI block-diagram interconnections: series, parallel, feedback.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <stem/control.h>
#include <keel/core.h>
#include <keel/array.h>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::control {

namespace {

keel::f64 combineTs(keel::f64 ts1, keel::f64 ts2, keel::StringRef op)
{
    if (ts1 == 0.0 && ts2 == 0.0) return 0.0;
    if (ts1 == ts2) return ts1;
    if (ts1 == -1.0) return ts2;
    if (ts2 == -1.0) return ts1;
    throw Error(keel::format("control {}: sample times must match (Ts mismatch)", op),
                0, 0, op, "", "numkit:control:Ts");
}

void validateConnectBlock(const Value &sys, keel::StringRef op)
{
    if (!detail::isLtiModel(sys)) {
        if ((sys.isNumeric() || sys.isLogical()) && !sys.isComplex() && sys.dims().ndims() <= 2u)
            return;
        throw Error(keel::format("{}: system block must be an LTI model (tf/zpk/ss) or real gain matrix", op),
                    0, 0, op, "", keel::format("numkit:{}:kind", op));
    }
    if (!detail::isLtiKind(sys, "tf") && !detail::isLtiKind(sys, "zpk") && !detail::isLtiKind(sys, "ss"))
        throw Error(keel::format("{}: expected tf/zpk/ss model", op),
                    0, 0, op, "", keel::format("numkit:{}:kind", op));
}

bool isSisoTfOrGain(const Value &sys)
{
    if (!detail::isLtiModel(sys))
        return sys.numel() == 1u;
    if (!detail::isLtiKind(sys, "tf"))
        return false;
    const auto io = detail::ltiIoDims(sys);
    return io.ny == 1u && io.nu == 1u;
}

keel::Pair<keel::Array<keel::f64>, keel::Array<keel::f64>>
blockNumDen(const Value &sys, keel::Allocator *mr)
{
    if (!detail::isLtiModel(sys)) {
        return {keel::Array<keel::f64>{sys.toScalar()}, keel::Array<keel::f64>{1.0}};
    }
    return detail::extractOpenLoopNumDen(sys, "control", mr);
}

keel::i32 parseFeedbackSign(const Value &signVal, keel::StringRef fn)
{
    if (signVal.isUnset() || signVal.isEmpty()) return -1;
    const keel::f64 sv = argcheck::expectedReal(signVal, 3, "sign", fn);
    keel::discard(argcheck::expectedInteger(sv, 3, "sign", fn));
    if (sv != 1.0 && sv != -1.0)
        throw Error("feedback: sign must be 1 or -1", 0, 0, fn, "", "numkit:feedback:signNotChoice");
    return keel::as<keel::i32>(sv);
}

Value wrapMimoSs(const stem::control::MimoStateSpace &r, keel::f64 ts, keel::Allocator *mr)
{
    Value av = Value::fromMdRef(keel::MatRef<keel::f64>(r.a.as_ref(), r.n, r.n), mr);
    Value bv = Value::fromMdRef(keel::MatRef<keel::f64>(r.b.as_ref(), r.n, r.nu), mr);
    Value cv = Value::fromMdRef(keel::MatRef<keel::f64>(r.c.as_ref(), r.ny, r.n), mr);
    Value dv = Value::fromMdRef(keel::MatRef<keel::f64>(r.d.as_ref(), r.ny, r.nu), mr);
    return ss(av, bv, cv, dv, Value::scalar(ts, mr), {}, mr);
}

keel::Array<keel::usize> parseChannelIds(const Value &idxVal, keel::usize maxDim, keel::Allocator *mr)
{
    if (idxVal.isUnset() || idxVal.isEmpty())
        return keel::Array<keel::usize>(mr);
    auto vec = resolveIndices(idxVal, maxDim);
    keel::Array<keel::usize> out(vec.size(), 0u, mr);
    if (!vec.empty())
        keel::copy_n(vec.data(), vec.size(), out.data());
    return out;
}

keel::MatRef<keel::f64> matOrEmpty(keel::ArrayRef<keel::f64> buf, keel::usize r, keel::usize c) noexcept
{
    return (r > 0u && c > 0u) ? keel::MatRef<keel::f64>(buf, r, c) : keel::MatRef<keel::f64>{};
}

} // namespace

Value series(const Value &sys1, const Value &sys2,
             keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys1, sys2, opts), 2u, 10u, "series");
    validateConnectBlock(sys1, "series");
    validateConnectBlock(sys2, "series");
    const keel::f64 ts = combineTs(detail::ltiSampleTime(sys1, -1.0),
                                   detail::ltiSampleTime(sys2, -1.0), "series");
    const keel::f64 outTs = (detail::isLtiModel(sys1) || detail::isLtiModel(sys2)) ? ts : 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (opts.empty() && isSisoTfOrGain(sys1) && isSisoTfOrGain(sys2)) {
        auto [n1, d1] = blockNumDen(sys1, scratch.allocator());
        auto [n2, d2] = blockNumDen(sys2, scratch.allocator());
        const auto r = stem::control::tf_series(n1.as_ref(), d1.as_ref(),
                                                n2.as_ref(), d2.as_ref(),
                                                scratch.allocator());
        return tf(fromRow(r->num.as_ref(), mr), fromRow(r->den.as_ref(), mr),
                  Value::scalar(outTs, mr), {}, mr);
    }

    const auto m1 = detail::extractMimoSs(sys1, "series", true, scratch.allocator());
    const auto m2 = detail::extractMimoSs(sys2, "series", true, scratch.allocator());
    keel::Array<keel::usize> out1(scratch.allocator()), in2(scratch.allocator());
    if (opts.size() >= 2u) {
        out1 = parseChannelIds(opts[0], m1.ny, scratch.allocator());
        in2 = parseChannelIds(opts[1], m2.nu, scratch.allocator());
    } else if (!opts.empty()) {
        throw Error("series: outputs1 and inputs2 must both be supplied",
                    0, 0, "series", "", "numkit:series:args");
    }
    const auto r = stem::control::ss_series(
        matOrEmpty(m1.a.as_ref(), m1.n, m1.n), matOrEmpty(m1.b.as_ref(), m1.n, m1.nu),
        matOrEmpty(m1.c.as_ref(), m1.ny, m1.n), matOrEmpty(m1.d.as_ref(), m1.ny, m1.nu),
        matOrEmpty(m2.a.as_ref(), m2.n, m2.n), matOrEmpty(m2.b.as_ref(), m2.n, m2.nu),
        matOrEmpty(m2.c.as_ref(), m2.ny, m2.n), matOrEmpty(m2.d.as_ref(), m2.ny, m2.nu),
        out1.as_ref(), in2.as_ref(), scratch.allocator());
    if (!r.is_ok()) {
        throw Error("series: incompatible I/O dimensions between systems",
                    0, 0, "series", "", "numkit:series:ioMismatch");
    }
    return wrapMimoSs(*r, outTs, mr);
}

Value parallel(const Value &sys1, const Value &sys2,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys1, sys2, opts), 2u, 10u, "parallel");
    validateConnectBlock(sys1, "parallel");
    validateConnectBlock(sys2, "parallel");
    const keel::f64 ts = combineTs(detail::ltiSampleTime(sys1, -1.0),
                                   detail::ltiSampleTime(sys2, -1.0), "parallel");
    const keel::f64 outTs = (detail::isLtiModel(sys1) || detail::isLtiModel(sys2)) ? ts : 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (opts.empty() && isSisoTfOrGain(sys1) && isSisoTfOrGain(sys2)) {
        auto [n1, d1] = blockNumDen(sys1, scratch.allocator());
        auto [n2, d2] = blockNumDen(sys2, scratch.allocator());
        const auto r = stem::control::tf_parallel(n1.as_ref(), d1.as_ref(),
                                                  n2.as_ref(), d2.as_ref(),
                                                  scratch.allocator());
        return tf(fromRow(r->num.as_ref(), mr), fromRow(r->den.as_ref(), mr),
                  Value::scalar(outTs, mr), {}, mr);
    }

    const auto m1 = detail::extractMimoSs(sys1, "parallel", true, scratch.allocator());
    const auto m2 = detail::extractMimoSs(sys2, "parallel", true, scratch.allocator());
    keel::Array<keel::usize> in1(scratch.allocator()), in2(scratch.allocator());
    keel::Array<keel::usize> out1(scratch.allocator()), out2(scratch.allocator());
    if (opts.size() >= 4u) {
        in1 = parseChannelIds(opts[0], m1.nu, scratch.allocator());
        in2 = parseChannelIds(opts[1], m2.nu, scratch.allocator());
        out1 = parseChannelIds(opts[2], m1.ny, scratch.allocator());
        out2 = parseChannelIds(opts[3], m2.ny, scratch.allocator());
    } else if (!opts.empty()) {
        throw Error("parallel: requires all four channel index arguments (in1, in2, out1, out2)",
                    0, 0, "parallel", "", "numkit:parallel:args");
    }
    const auto r = stem::control::ss_parallel(
        matOrEmpty(m1.a.as_ref(), m1.n, m1.n), matOrEmpty(m1.b.as_ref(), m1.n, m1.nu),
        matOrEmpty(m1.c.as_ref(), m1.ny, m1.n), matOrEmpty(m1.d.as_ref(), m1.ny, m1.nu),
        matOrEmpty(m2.a.as_ref(), m2.n, m2.n), matOrEmpty(m2.b.as_ref(), m2.n, m2.nu),
        matOrEmpty(m2.c.as_ref(), m2.ny, m2.n), matOrEmpty(m2.d.as_ref(), m2.ny, m2.nu),
        in1.as_ref(), in2.as_ref(), out1.as_ref(), out2.as_ref(), scratch.allocator());
    if (!r.is_ok()) {
        throw Error("parallel: incompatible I/O dimensions between systems",
                    0, 0, "parallel", "", "numkit:parallel:ioMismatch");
    }
    return wrapMimoSs(*r, outTs, mr);
}

Value feedback(const Value &g, const Value &h, const Value &signVal,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(g, h, signVal, opts), 2u, 10u, "feedback");
    validateConnectBlock(g, "feedback");
    validateConnectBlock(h, "feedback");
    const keel::f64 ts = combineTs(detail::ltiSampleTime(g, -1.0),
                                   detail::ltiSampleTime(h, -1.0), "feedback");
    const keel::f64 outTs = (detail::isLtiModel(g) || detail::isLtiModel(h)) ? ts : 0.0;
    const bool hasSubchannels = !opts.empty();
    const keel::i32 sign = hasSubchannels
        ? ((opts.size() >= 2u) ? parseFeedbackSign(opts[1], "feedback") : -1)
        : parseFeedbackSign(signVal, "feedback");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!hasSubchannels && isSisoTfOrGain(g) && isSisoTfOrGain(h)) {
        auto [gn, gd] = blockNumDen(g, scratch.allocator());
        auto [hn, hd] = blockNumDen(h, scratch.allocator());
        const auto r = stem::control::tf_feedback(gn.as_ref(), gd.as_ref(),
                                                  hn.as_ref(), hd.as_ref(),
                                                  keel::as<keel::f64>(sign),
                                                  scratch.allocator());
        if (!r.is_ok()) {
            throw Error("feedback: algebraic loop makes I - sign*G*H singular",
                        0, 0, "feedback", "", "numkit:feedback:algebraicLoop");
        }
        return tf(fromRow(r->num.as_ref(), mr), fromRow(r->den.as_ref(), mr),
                  Value::scalar(outTs, mr), {}, mr);
    }

    const auto mg = detail::extractMimoSs(g, "feedback", true, scratch.allocator());
    const auto mh = detail::extractMimoSs(h, "feedback", true, scratch.allocator());
    keel::Array<keel::usize> feedin(scratch.allocator()), feedout(scratch.allocator());
    if (hasSubchannels) {
        feedin = parseChannelIds(signVal, mg.nu, scratch.allocator());
        feedout = parseChannelIds(opts[0], mg.ny, scratch.allocator());
    }
    const auto r = stem::control::ss_feedback(
        matOrEmpty(mg.a.as_ref(), mg.n, mg.n), matOrEmpty(mg.b.as_ref(), mg.n, mg.nu),
        matOrEmpty(mg.c.as_ref(), mg.ny, mg.n), matOrEmpty(mg.d.as_ref(), mg.ny, mg.nu),
        matOrEmpty(mh.a.as_ref(), mh.n, mh.n), matOrEmpty(mh.b.as_ref(), mh.n, mh.nu),
        matOrEmpty(mh.c.as_ref(), mh.ny, mh.n), matOrEmpty(mh.d.as_ref(), mh.ny, mh.nu),
        feedin.as_ref(), feedout.as_ref(), keel::as<keel::f64>(sign), scratch.allocator());
    if (!r.is_ok()) {
        if (r.error().code == keel::ErrorCode::Singular) {
            throw Error("feedback: algebraic loop makes I - sign*G*H singular",
                        0, 0, "feedback", "", "numkit:feedback:algebraicLoop");
        }
        throw Error("feedback: incompatible I/O dimensions between forward and feedback loops",
                    0, 0, "feedback", "", "numkit:feedback:ioMismatch");
    }
    return wrapMimoSs(*r, outTs, mr);
}

} // namespace numkit::control

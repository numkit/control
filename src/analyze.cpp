// Steady-state metrics, stability margins, and H-infinity norm.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/math.h>
#include <stem/control.h>

namespace numkit::control {

namespace {

void validateMarginSys(const Value &sys)
{
    const keel::StringRef k = detail::ltiKindOf(sys);
    if (k == "tf" || k == "zpk" || k == "ss") return;
    throw Error("control freq: expected an LTI model (tf/zpk/ss)", 0, 0, "freq", "", "numkit:control:kind");
}

void validateStepinfoSys(const Value &sys)
{
    if (detail::isLtiModel(sys)) {
        const keel::StringRef k = detail::ltiKindOf(sys);
        if (k == "tf" || k == "zpk" || k == "ss") return;
        throw Error(keel::format("step: input 1 (sys) has unknown LTI kind '{}'", k),
                    0, 0, "step", "", "numkit:step:kind");
    }
    throw Error("step: input 1 (sys) must be an LTI model (tf/zpk/ss)", 0, 0, "step", "", "numkit:step:kind");
}

bool isHinfScalarInput(const Value &sys)
{
    const ValueType t = sys.type();
    const bool numericScalar = sys.numel() == 1u
        && (t == ValueType::DOUBLE || t == ValueType::COMPLEX
            || t == ValueType::COMPLEX_SINGLE
            || t == ValueType::SINGLE || t == ValueType::LOGICAL
            || isIntegerType(t));
    if (numericScalar) return true;
    if (!detail::isLtiModel(sys))
        throw Error(keel::format("hinfnorm: input 1 (sys) must be an LTI model (tf/zpk/ss) or a static-gain scalar (got a {} {} array).",
                                 sys.shapeString(), mtypeName(t)),
                    0, 0, "hinfnorm", "", "numkit:hinfnorm:inputType");
    return false;
}

} // namespace

Value dcgain(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, opts), 1u, 4u, "dcgain");
    validateMarginSys(sys);
    return evalfr(sys, Value::scalar(0.0, mr), mr);
}

void margin(const Value &sysArg, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sysArg, opts), 0u, 4u, "margin");
    const Value sys = sysArg.isUnset() ? detail::defaultDemoSys(mr) : sysArg;
    validateMarginSys(sys);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto [magVal, phaseVal, wVal] = bode<3>(sys, Value::matrix(0u, 0u, ValueType::DOUBLE, mr), {}, mr);
    const auto w = wVal.viewDouble(scratch);
    const auto mag = magVal.viewDouble(scratch);
    const auto phase = phaseVal.viewDouble(scratch);

    const auto resOpt = stem::control::margin_from_bode(w, mag, phase, scratch.allocator());
    const stem::control::MarginResult res = resOpt.is_ok() ? *resOpt : stem::control::MarginResult{};

    if (outs.size() >= 1u) outs[0] = Value::scalar(res.gm, mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(res.pm, mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(res.wcg, mr);
    if (outs.size() >= 4u) outs[3] = Value::scalar(res.wcp, mr);
}

Value allmargin(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, opts), 1u, 6u, "allmargin");
    if (!detail::isLtiKind(sys, "tf") && !detail::isLtiKind(sys, "zpk") && !detail::isLtiKind(sys, "ss"))
        throw Error("allmargin: expected an LTI model (tf/zpk/ss)",
                    0, 0, "allmargin", "", "numkit:allmargin:kind");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto [num, den] = detail::extractOpenLoopNumDen(sys, "allmargin", scratch.allocator());
    auto resOpt = stem::control::allmargin_tf(num.as_ref(), den.as_ref(), scratch.allocator());
    const stem::control::AllMarginResult res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::control::AllMarginResult(scratch.allocator());

    Value s = Value::structure(mr);
    s.field("GainMargin")  = Value::fromRow(res.gain_margin.as_ref(), mr);
    s.field("GMFrequency") = Value::fromRow(res.gm_frequency.as_ref(), mr);
    s.field("PhaseMargin") = Value::fromRow(res.phase_margin.as_ref(), mr);
    s.field("PMFrequency") = Value::fromRow(res.pm_frequency.as_ref(), mr);
    s.field("DelayMargin") = Value::fromRow(res.delay_margin.as_ref(), mr);
    s.field("DMFrequency") = Value::fromRow(res.dm_frequency.as_ref(), mr);
    s.field("Stable")      = Value::logicalScalar(res.stable, mr);
    return s;
}

Value stepinfo(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    validateStepinfoSys(sys);
    auto [y0, t0] = step<2>(sys, Value::matrix(0u, 0u, ValueType::DOUBLE, mr), {}, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto t0Ref = t0.viewDouble(scratch);
    if (t0Ref.size() < 2u)
        return Value::structure(mr);

    const keel::f64 tFinal = t0Ref[t0Ref.size() - 1u];
    auto [y1, t1] = step<2>(sys, Value::scalar(2.0 * tFinal, mr), {}, mr);
    const auto tRef = t1.viewDouble(scratch);
    const auto yRef = y1.viewDouble(scratch);

    const auto infoRes = stem::control::step_info(tRef, yRef);
    if (!infoRes.is_ok())
        return Value::structure(mr);
    const stem::control::StepInfo &info = *infoRes;

    Value s = Value::structure(mr);
    s.field("RiseTime")      = Value::scalar(info.rise_time, mr);
    s.field("TransientTime") = Value::scalar(info.transient_time, mr);
    s.field("SettlingTime")  = Value::scalar(info.settling_time, mr);
    s.field("SettlingMin")   = Value::scalar(info.settling_min, mr);
    s.field("SettlingMax")   = Value::scalar(info.settling_max, mr);
    s.field("Overshoot")     = Value::scalar(info.overshoot, mr);
    s.field("Undershoot")    = Value::scalar(info.undershoot, mr);
    s.field("Peak")          = Value::scalar(info.peak, mr);
    s.field("PeakTime")      = Value::scalar(info.peak_time, mr);
    return s;
}

Value hinfnorm(const Value &sys, const Value &tol, const Value &opt, keel::Allocator *mr)
{
    (void)tol;
    (void)opt;
    if (isHinfScalarInput(sys)) {
        const keel::f64 g = sys.isComplex()
            ? keel::abs(sys.toComplexScalar()) : keel::abs(sys.toScalar());
        Value out = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        od[0] = g;
        od[1] = g;
        od[2] = 0.0;
        return out;
    }

    const bool discrete = (detail::ltiSampleTime(sys) != 0.0);
    const Value &d = detail::ltiStruct(sys);
    Value av, bv, cv, dv;
    if (detail::isLtiKind(sys, "ss")) {
        av = d.field("A");
        bv = d.field("B");
        cv = d.field("C");
        dv = d.field("D");
    } else if (detail::isLtiKind(sys, "tf")) {
        keel::tie(av, bv, cv, dv) = tf2ss<4>(d.field("num"), d.field("den"), mr);
    } else if (detail::isLtiKind(sys, "zpk")) {
        auto [num, den] = zp2tf<2>(d.field("z"), d.field("p"), d.field("k"), mr);
        keel::tie(av, bv, cv, dv) = tf2ss<4>(num, den, mr);
    } else {
        throw Error("hinfnorm: expected an LTI model (tf/zpk/ss)", 0, 0, "hinfnorm", "", "numkit:hinfnorm:kind");
    }

    const keel::usize n = av.dims().rows();
    const keel::usize m = bv.dims().cols();
    const keel::usize p = cv.dims().rows();
    if (av.dims().cols() != n)
        throw Error("hinfnorm: A must be square", 0, 0, "hinfnorm", "", "numkit:hinfnorm:A");
    if (p == 0u || m == 0u)
        return Value::scalar(0.0, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto aArr = (n > 0u) ? av.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const auto bArr = (n > 0u) ? bv.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const auto cArr = (n > 0u) ? cv.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const auto dArr = dv.viewDouble(scratch);

    const keel::MatRef<keel::f64> aRef = (n > 0u) ? keel::MatRef<keel::f64>(aArr, n, n) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> bRef = (n > 0u) ? keel::MatRef<keel::f64>(bArr, n, m) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> cRef = (n > 0u) ? keel::MatRef<keel::f64>(cArr, p, n) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> dRef(dArr, p, m);

    const auto res = stem::control::hinfnorm(aRef, bRef, cRef, dRef, discrete, scratch.allocator());
    return Value::scalar(res.value_or(0.0), mr);
}

} // namespace numkit::control

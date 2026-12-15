// Steady-state metrics, stability margins, and H-infinity norm.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/math.h>
#include <stem/control.h>
#include <keel/core.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

void validateMarginSys(const Value &sys)
{
    const keel::StringRef k = detail::ltiKindOf(sys);
    if (k == "tf" || k == "zpk" || k == "ss") return;
    throw Error("control freq: expected an LTI model (tf/zpk/ss)", 0, 0, "freq", "", "numkit:control:kind");
}

bool eqIgnoreCase(keel::StringRef a, keel::StringRef b)
{
    keel::String la = keel::String::from(a);
    keel::String lb = keel::String::from(b);
    la.to_ascii_lower_in_place();
    lb.to_ascii_lower_in_place();
    return la == lb;
}

void parseStepinfoNvPair(const Value &kVal, const Value &vVal, stem::control::StepInfoOptions &siOpts)
{
    if (!kVal.isText())
        throw Error("stepinfo: expected parameter name string", 0, 0, "stepinfo", "", "numkit:stepinfo:nv");
    const keel::StringRef key = kVal.asStringRef();
    if (eqIgnoreCase(key, "RiseTimeLimits")) {
        if (!vVal.isNumeric() || vVal.isComplex() || vVal.numel() != 2u)
            throw Error("stepinfo: RiseTimeLimits must be a 2-element real vector",
                        0, 0, "stepinfo", "", "numkit:stepinfo:rtLimits");
        keel::ArenaTemp s = keel::get_scratch(nullptr);
        const auto rv = coerce::viewDouble(vVal, s);
        siOpts.rt_low = rv[0];
        siOpts.rt_high = rv[1];
    } else if (eqIgnoreCase(key, "SettlingTimeThreshold")) {
        if (!vVal.isScalar() || !vVal.isNumeric() || vVal.isComplex())
            throw Error("stepinfo: SettlingTimeThreshold must be a real scalar",
                        0, 0, "stepinfo", "", "numkit:stepinfo:stThresh");
        siOpts.settling_threshold = vVal.toScalar();
    } else {
        throw Error(keel::format("stepinfo: unknown option '{}'", key),
                    0, 0, "stepinfo", "", "numkit:stepinfo:option");
    }
}

void populateAllMarginStruct(Value &s, keel::usize idx, const stem::control::AllMarginResult &res,
                             keel::Allocator *mr)
{
    structs::setField(s, idx, "GainMargin",  fromRow(res.gain_margin.as_ref(), mr));
    structs::setField(s, idx, "GMFrequency", fromRow(res.gm_frequency.as_ref(), mr));
    structs::setField(s, idx, "PhaseMargin", fromRow(res.phase_margin.as_ref(), mr));
    structs::setField(s, idx, "PMFrequency", fromRow(res.pm_frequency.as_ref(), mr));
    structs::setField(s, idx, "DelayMargin", fromRow(res.delay_margin.as_ref(), mr));
    structs::setField(s, idx, "DMFrequency", fromRow(res.dm_frequency.as_ref(), mr));
    structs::setField(s, idx, "Stable",      Value::logicalScalar(res.stable, mr));
}

Value buildStepInfoStruct(const stem::control::StepInfo &info, keel::Allocator *mr)
{
    Value s = structs::create(mr);
    structs::fieldMut(s, "RiseTime")      = Value::scalar(info.rise_time, mr);
    structs::fieldMut(s, "TransientTime") = Value::scalar(info.transient_time, mr);
    structs::fieldMut(s, "SettlingTime")  = Value::scalar(info.settling_time, mr);
    structs::fieldMut(s, "SettlingMin")   = Value::scalar(info.settling_min, mr);
    structs::fieldMut(s, "SettlingMax")   = Value::scalar(info.settling_max, mr);
    structs::fieldMut(s, "Overshoot")     = Value::scalar(info.overshoot, mr);
    structs::fieldMut(s, "Undershoot")    = Value::scalar(info.undershoot, mr);
    structs::fieldMut(s, "Peak")          = Value::scalar(info.peak, mr);
    structs::fieldMut(s, "PeakTime")      = Value::scalar(info.peak_time, mr);
    return s;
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
                                 sys.dims().toString(), mtypeName(t)),
                    0, 0, "hinfnorm", "", "numkit:hinfnorm:inputType");
    return false;
}

} // namespace

Value dcgain(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, opts), 1u, 4u, "dcgain");
    validateMarginSys(sys);
    const keel::f64 ts = detail::ltiSampleTime(sys);
    const bool discrete = (ts > 0.0 || ts == -1.0);
    return evalfr(sys, Value::scalar(discrete ? 1.0 : 0.0, mr), mr);
}

void margin(const Value &sysArg, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sysArg, opts), 0u, 4u, "margin");
    const Value sys = sysArg.isUnset() ? detail::defaultDemoSys(mr) : sysArg;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::control::MarginResult res{};

    if (!detail::isLtiModel(sys)) {
        if (opts.size() < 2u || !sys.isNumeric() || !opts[0].isNumeric() || !opts[1].isNumeric()) {
            throw Error("margin: expected an LTI model or (mag, phase, w) vectors",
                        0, 0, "margin", "", "numkit:control:kind");
        }
        const auto mag = coerce::viewDouble(sys, scratch);
        const auto ph = coerce::viewDouble(opts[0], scratch);
        const auto w = coerce::viewDouble(opts[1], scratch);
        const auto resOpt = stem::control::margin_from_bode(w, mag, ph, scratch.allocator());
        if (!resOpt.is_ok()) {
            throw Error("margin: mag, phase, and w must have equal lengths",
                        0, 0, "margin", "", "numkit:margin:size");
        }
        res = *resOpt;
    } else {
        validateMarginSys(sys);
        const auto io = detail::ltiIoDims(sys);
        if (io.ny != 1u || io.nu != 1u) {
            throw Error("margin: only SISO systems are supported",
                        0, 0, "margin", "", "numkit:margin:mimo");
        }
        const auto [num, den] = detail::extractOpenLoopNumDen(sys, "margin", scratch.allocator());
        const keel::f64 ts = detail::ltiSampleTime(sys);
        const auto resOpt = stem::control::margin_tf(num.as_ref(), den.as_ref(), ts, scratch.allocator());
        if (!resOpt.is_ok()) {
            throw Error("margin: failed to compute stability margins",
                        0, 0, "margin", "", "numkit:margin:eval");
        }
        res = *resOpt;
    }

    if (outs.size() >= 1u) outs[0] = Value::scalar(res.gm, mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(res.pm, mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(res.wcg, mr);
    if (outs.size() >= 4u) outs[3] = Value::scalar(res.wcp, mr);
}

Value allmargin(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, opts), 1u, 6u, "allmargin");
    validateMarginSys(sys);
    const auto io = detail::ltiIoDims(sys);
    if (io.ny != io.nu) {
        throw Error("allmargin: open-loop model must be square (number of outputs == inputs)",
                    0, 0, "allmargin", "", "numkit:allmargin:nonSquare");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 ts = detail::ltiSampleTime(sys);
    if (io.ny == 1u) {
        const auto [num, den] = detail::extractOpenLoopNumDen(sys, "allmargin", scratch.allocator());
        auto resOpt = stem::control::allmargin_tf(num.as_ref(), den.as_ref(), ts, scratch.allocator());
        const stem::control::AllMarginResult res =
            resOpt.is_ok() ? keel::move(*resOpt) : stem::control::AllMarginResult(scratch.allocator());
        Value s = structs::create(mr);
        structs::fieldMut(s, "GainMargin")  = fromRow(res.gain_margin.as_ref(), mr);
        structs::fieldMut(s, "GMFrequency") = fromRow(res.gm_frequency.as_ref(), mr);
        structs::fieldMut(s, "PhaseMargin") = fromRow(res.phase_margin.as_ref(), mr);
        structs::fieldMut(s, "PMFrequency") = fromRow(res.pm_frequency.as_ref(), mr);
        structs::fieldMut(s, "DelayMargin") = fromRow(res.delay_margin.as_ref(), mr);
        structs::fieldMut(s, "DMFrequency") = fromRow(res.dm_frequency.as_ref(), mr);
        structs::fieldMut(s, "Stable")      = Value::logicalScalar(res.stable, mr);
        return s;
    }

    const auto m = detail::extractMimoSs(sys, "allmargin", false, scratch.allocator());
    const Value av = Value::fromMdRef(keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n), scratch.allocator());
    const Value bv = Value::fromMdRef(keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu), scratch.allocator());
    const Value cv = Value::fromMdRef(keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n), scratch.allocator());
    const Value dv = Value::fromMdRef(keel::MatRef<keel::f64>(m.d.as_ref(), m.ny, m.nu), scratch.allocator());

    Value arr = structs::createArray(io.ny, 1u, mr);
    keel::discard(cells::fromGrid(io.ny, 1u, scratch.allocator(), [&](keel::usize ch, keel::usize) {
        const Value crow = (m.n > 0u) ? indexRows(cv, &ch, 1u, scratch.allocator())
                                      : Value::matrix(1u, 0u, ValueType::DOUBLE, scratch.allocator());
        const Value drow = indexRows(dv, &ch, 1u, scratch.allocator());
        auto [numV, denV] = ss2tf<2>(av, bv, crow, drow,
                                     Value::scalar(keel::as<keel::f64>(ch + 1u), scratch.allocator()),
                                     scratch.allocator());
        auto resOpt = stem::control::allmargin_tf(
            coerce::viewDouble(numV, scratch), coerce::viewDouble(denV, scratch), ts, scratch.allocator());
        const stem::control::AllMarginResult res =
            resOpt.is_ok() ? keel::move(*resOpt) : stem::control::AllMarginResult(scratch.allocator());
        populateAllMarginStruct(arr, ch, res, mr);
        return Value();
    }));
    return arr;
}

Value stepinfo(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, opts), 1u, 8u, "stepinfo");
    stem::control::StepInfoOptions siOpts;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (detail::isLtiModel(sys)) {
        validateMarginSys(sys);
        const auto io = detail::ltiIoDims(sys);
        if (io.ny != 1u || io.nu != 1u) {
            throw Error("stepinfo: MIMO LTI stepinfo requires channel-wise indexing",
                        0, 0, "stepinfo", "", "numkit:stepinfo:mimo");
        }
        if (opts.size() >= 2u) parseStepinfoNvPair(opts[0], opts[1], siOpts);
        if (opts.size() >= 4u) parseStepinfoNvPair(opts[2], opts[3], siOpts);
        const keel::f64 dc = evalfr(sys, Value::scalar(detail::ltiSampleTime(sys) != 0.0 ? 1.0 : 0.0, scratch.allocator()), scratch.allocator()).toScalar();
        if (keel::is_finite(dc)) {
            siOpts.has_y_final = true;
            siOpts.y_final = dc;
        }
        auto [y0, t0] = step<2>(sys, Value::matrix(0u, 0u, ValueType::DOUBLE, scratch.allocator()), {}, scratch.allocator());
        const auto t0Ref = coerce::viewDouble(t0, scratch);
        if (t0Ref.size() < 2u) return structs::create(mr);
        const keel::f64 tFinal = 2.0 * t0Ref[t0Ref.size() - 1u];
        auto [y1, t1] = step<2>(sys, Value::scalar(tFinal, scratch.allocator()), {}, scratch.allocator());
        const auto infoRes = stem::control::step_info_ex(coerce::viewDouble(t1, scratch), coerce::viewDouble(y1, scratch), siOpts);
        if (!infoRes.is_ok()) return structs::create(mr);
        return buildStepInfoStruct(*infoRes, mr);
    }

    if (!sys.isNumeric() || sys.isComplex() || opts.empty() || !opts[0].isNumeric() || opts[0].isComplex()) {
        throw Error("stepinfo: expected LTI model or numeric (y, t) response vectors",
                    0, 0, "stepinfo", "", "numkit:stepinfo:inputType");
    }
    const Value &tVal = opts[0];
    if (sys.numel() != tVal.numel() || sys.numel() < 2u) {
        throw Error("stepinfo: y and t must have equal length >= 2",
                    0, 0, "stepinfo", "", "numkit:stepinfo:size");
    }
    keel::usize nvStart = 1u;
    if (opts.size() >= 2u && opts[1].isNumeric() && !opts[1].isComplex() && opts[1].isScalar()) {
        siOpts.has_y_final = true;
        siOpts.y_final = opts[1].toScalar();
        nvStart = 2u;
    }
    if (opts.size() >= nvStart + 2u) parseStepinfoNvPair(opts[nvStart], opts[nvStart + 1u], siOpts);
    if (opts.size() >= nvStart + 4u) parseStepinfoNvPair(opts[nvStart + 2u], opts[nvStart + 3u], siOpts);
    const auto infoRes = stem::control::step_info_ex(coerce::viewDouble(tVal, scratch), coerce::viewDouble(sys, scratch), siOpts);
    if (!infoRes.is_ok()) {
        throw Error("stepinfo: invalid step-response data or thresholds",
                    0, 0, "stepinfo", "", "numkit:stepinfo:args");
    }
    return buildStepInfoStruct(*infoRes, mr);
}

void hinfnorm(const Value &sys, const Value &tol, const Value &opt,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opt);
    keel::f64 tolVal = 1e-6;
    if (!tol.isUnset() && !tol.isEmpty()) {
        if (!tol.isScalar() || !tol.isNumeric() || tol.isComplex())
            throw Error("hinfnorm: tol must be a positive real scalar", 0, 0, "hinfnorm", "", "numkit:hinfnorm:tol");
        tolVal = tol.toScalar();
        if (!keel::is_finite(tolVal) || tolVal <= 0.0)
            throw Error("hinfnorm: tol must be positive and finite", 0, 0, "hinfnorm", "", "numkit:hinfnorm:tol");
    }

    if (isHinfScalarInput(sys)) {
        const keel::f64 g = sys.isComplex()
            ? keel::abs(sys.toComplexScalar()) : keel::abs(sys.toScalar());
        if (outs.size() <= 1u) {
            Value out = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
            keel::f64 *od = out.dataMut<keel::f64>();
            od[0] = g;
            od[1] = g;
            od[2] = 0.0;
            if (!outs.empty()) outs[0] = keel::move(out);
            return;
        }
        outs[0] = Value::scalar(g, mr);
        outs[1] = Value::scalar(0.0, mr);
        return;
    }

    const keel::f64 ts = detail::ltiSampleTime(sys);
    const bool discrete = (ts != 0.0);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto m = detail::extractMimoSs(sys, "hinfnorm", false, scratch.allocator());
    if (m.ny == 0u || m.nu == 0u) {
        if (outs.size() >= 1u) outs[0] = Value::scalar(0.0, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        return;
    }

    const keel::MatRef<keel::f64> aRef = (m.n > 0u) ? keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> bRef = (m.n > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> cRef = (m.n > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> dRef(m.d.as_ref(), m.ny, m.nu);

    const auto res = stem::control::hinfnorm_peak(aRef, bRef, cRef, dRef, discrete, tolVal, scratch.allocator());
    const stem::control::HinfNormResult rVal = res.value_or(stem::control::HinfNormResult{0.0, 0.0});
    if (outs.size() >= 1u) outs[0] = Value::scalar(rVal.norm, mr);
    if (outs.size() >= 2u) {
        const keel::f64 fp = (ts > 0.0 && keel::is_finite(rVal.fpeak)) ? (rVal.fpeak / ts) : rVal.fpeak;
        outs[1] = Value::scalar(fp, mr);
    }
}

} // namespace numkit::control

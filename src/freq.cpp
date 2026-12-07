// Frequency-domain responses: evalfr, freqresp, bode, nyquist, rlocus.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <stem/control.h>

namespace numkit::control {

namespace {

void validateFreqSys(const Value &sys)
{
    if (!detail::isLtiKind(sys, "tf") && !detail::isLtiKind(sys, "zpk") && !detail::isLtiKind(sys, "ss"))
        throw Error("control freq: expected an LTI struct (tf/zpk/ss)",
                    0, 0, "freq", "", "numkit:control:kind");
}

keel::Array<keel::f64> readFreqGrid(const Value &sys, const Value &wArg, keel::Allocator *mr)
{
    if (wArg.isUnset() || wArg.numel() == 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const Value poles = pole(sys, {}, mr);
        const Value zeros = zero(sys, {}, mr);
        keel::Array<keel::f64> w = keel::Array<keel::f64>::uninit(200u, mr);
        (void)stem::control::pick_freq_grid(poles.viewComplex(scratch), zeros.viewComplex(scratch),
                                            200u, detail::ltiSampleTime(sys), w.as_mut_ref());
        return w;
    }
    return wArg.toDoubleArray(mr);
}

void resolvePolyOrSys(const Value &a0, const Value &a1, keel::ArrayRef<Value> opts,
                      Value &sysOut, Value &wOut, bool &polyForm, keel::Allocator *mr)
{
    if (a0.isUnset()) {
        sysOut = detail::defaultDemoSys(mr);
        wOut = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        polyForm = false;
        return;
    }
    if (!a1.isUnset() && !a0.isStruct() && !a0.isObject()
        && (a0.isNumeric() || a0.isComplex())
        && (a1.isNumeric() || a1.isComplex())) {
        sysOut = tf(a0, a1, Value::scalar(0.0, mr), {}, mr);
        wOut = !opts.empty() ? opts[0] : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        polyForm = true;
        return;
    }
    sysOut = a0;
    wOut = a1;
    polyForm = false;
}

Value to3DIfNeeded(keel::ArrayRef<keel::f64> v, bool polyForm, keel::Allocator *mr)
{
    if (!polyForm && v.size() > 1u) {
        Value out = Value::matrix3dUninit(1u, 1u, v.size(), ValueType::DOUBLE, mr);
        keel::copy_n(v.data(), v.size(), out.doubleDataMut());
        return out;
    }
    return Value::fromCol(v, mr);
}

} // namespace

Value evalfr(const Value &sys, const Value &fVal, keel::Allocator *mr)
{
    validateFreqSys(sys);
    const auto [num, den] = detail::extractOpenLoopNumDen(sys, "evalfr", mr);
    const auto hRes = stem::control::evalfr_tf(num.as_ref(), den.as_ref(),
                                               fVal.toScalar(), detail::ltiSampleTime(sys));
    const keel::c64 h = hRes.value_or(keel::c64(keel::Limits<keel::f64>::quiet_nan(), 0.0));
    Value out = Value::matrix(1u, 1u, ValueType::COMPLEX, mr);
    out.complexDataMut()[0] = h;
    return out;
}

Value freqresp(const Value &sys, const Value &wArg, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, wArg, opts), 1u, 6u, "freqresp");
    validateFreqSys(sys);
    const auto [num, den] = detail::extractOpenLoopNumDen(sys, "freqresp", mr);
    const auto wv = readFreqGrid(sys, wArg, mr);
    keel::Array<keel::c64> h(wv.size(), keel::c64(0.0, 0.0), mr);
    (void)stem::control::freqresp_tf(num.as_ref(), den.as_ref(), wv.as_ref(),
                                     detail::ltiSampleTime(sys), h.as_mut_ref());
    return Value::fromCol(h.as_ref(), mr);
}

void bode(const Value &sysArg, const Value &wArg, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sysArg, wArg, opts), 0u, 6u, "bode");
    Value sys, wIn;
    bool polyForm = false;
    resolvePolyOrSys(sysArg, wArg, opts, sys, wIn, polyForm, mr);
    validateFreqSys(sys);

    const auto [num, den] = detail::extractOpenLoopNumDen(sys, "bode", mr);
    const auto w = readFreqGrid(sys, wIn, mr);
    keel::Array<keel::f64> mag(w.size(), 0.0, mr);
    keel::Array<keel::f64> phase(w.size(), 0.0, mr);
    (void)stem::control::bode_tf(num.as_ref(), den.as_ref(), w.as_ref(), detail::ltiSampleTime(sys),
                                 mag.as_mut_ref(), phase.as_mut_ref(), mr);

    if (outs.size() >= 1u) outs[0] = to3DIfNeeded(mag.as_ref(), polyForm, mr);
    if (outs.size() >= 2u) outs[1] = to3DIfNeeded(phase.as_ref(), polyForm, mr);
    if (outs.size() >= 3u) outs[2] = Value::fromCol(w.as_ref(), mr);
}

void nyquist(const Value &sysArg, const Value &wArg, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sysArg, wArg, opts), 0u, 6u, "nyquist");
    Value sys, wIn;
    bool polyForm = false;
    resolvePolyOrSys(sysArg, wArg, opts, sys, wIn, polyForm, mr);
    validateFreqSys(sys);

    const auto [num, den] = detail::extractOpenLoopNumDen(sys, "nyquist", mr);
    const auto w = readFreqGrid(sys, wIn, mr);
    keel::Array<keel::f64> re(w.size(), 0.0, mr);
    keel::Array<keel::f64> im(w.size(), 0.0, mr);
    (void)stem::control::nyquist_tf(num.as_ref(), den.as_ref(), w.as_ref(), detail::ltiSampleTime(sys),
                                    re.as_mut_ref(), im.as_mut_ref());

    if (outs.size() >= 1u) outs[0] = Value::fromCol(re.as_ref(), mr);
    if (outs.size() >= 2u) outs[1] = Value::fromCol(im.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = Value::fromCol(w.as_ref(), mr);
}

void rlocus(const Value &sysArg, const Value &kArg, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sysArg, kArg, opts), 0u, 5u, "rlocus");
    const Value sys = sysArg.isUnset() ? detail::defaultDemoSys(mr) : sysArg;
    validateFreqSys(sys);

    const auto [num, den] = detail::extractOpenLoopNumDen(sys, "rlocus", mr);
    const auto denTrim = stem::control::poly_strip_leading(den.as_ref());
    if (denTrim.empty())
        throw Error("rlocus: denominator must be non-empty", 0, 0, "rlocus", "", "numkit:rlocus:den");
    const keel::usize n = denTrim.size() - 1u;

    keel::Array<keel::f64> ks(mr);
    if (kArg.isUnset() || kArg.numel() == 0u) {
        ks.resize_uninit(101u);
        stem::control::default_rlocus_gains(ks.as_mut_ref());
    } else {
        ks = kArg.toDoubleArray(mr);
    }

    const keel::usize kCount = ks.size();
    Value rMat = Value::matrix(kCount, n, ValueType::COMPLEX, mr);
    if (n > 0u && kCount > 0u) {
        (void)stem::control::rlocus_tf(
            num.as_ref(), den.as_ref(), ks.as_ref(),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(rMat.complexDataMut(), kCount * n), kCount, n),
            mr);
    }
    if (outs.size() >= 1u) outs[0] = keel::move(rMat);
    if (outs.size() >= 2u) outs[1] = Value::fromCol(ks.as_ref(), mr);
}

} // namespace numkit::control

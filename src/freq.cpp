// Frequency-domain responses: evalfr, freqresp, bode, nyquist, rlocus.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <stem/control.h>
#include <keel/core.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

void validateFreqSys(const Value &sys, bool acceptFrd = false)
{
    const keel::StringRef k = detail::ltiKindOf(sys);
    if (k == "tf" || k == "zpk" || k == "ss" || (acceptFrd && k == "frd"))
        return;
    throw Error("control freq: expected an LTI struct (tf/zpk/ss)",
                0, 0, "freq", "", "numkit:control:kind");
}

keel::Array<keel::f64> readFreqGrid(const Value &sys, const Value &wArg, keel::Allocator *mr)
{
    if (wArg.isUnset() || wArg.numel() == 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const Value poles = pole(sys, {}, mr);
        const auto io = detail::ltiIoDims(sys);
        const Value zeros = (io.ny == 1u && io.nu == 1u)
            ? zero(sys, {}, mr) : Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        keel::Array<keel::f64> w = keel::Array<keel::f64>::uninit(200u, mr);
        keel::discard(stem::control::pick_freq_grid(coerce::viewComplex(poles, scratch), coerce::viewComplex(zeros, scratch),
                                            200u, detail::ltiSampleTime(sys), w.as_mut_ref()));
        return w;
    }
    return coerce::toDoubleArray(wArg, mr);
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

} // namespace

Value evalfr(const Value &sys, const Value &fVal, keel::Allocator *mr)
{
    validateFreqSys(sys);
    if (!fVal.isScalar() || (!fVal.isNumeric() && !fVal.isComplex())) {
        throw Error("evalfr: frequency argument s must be a scalar",
                    0, 0, "evalfr", "", "numkit:evalfr:notScalar");
    }
    const keel::c64 s = fVal.toComplexScalar();
    const auto io = detail::ltiIoDims(sys);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (io.ny == 1u && io.nu == 1u && (detail::isLtiKind(sys, "tf") || detail::isLtiKind(sys, "zpk"))) {
        const auto [num, den] = detail::extractOpenLoopNumDen(sys, "evalfr", scratch.allocator());
        const auto hRes = stem::control::evalfr_tf_s(num.as_ref(), den.as_ref(), s);
        const keel::c64 h = hRes.value_or(keel::c64(keel::Limits<keel::f64>::quiet_nan(), 0.0));
        return detail::collapseRealIfZeroImag(Value::complexScalar(h, mr), mr);
    }

    const auto m = detail::extractMimoSs(sys, "evalfr", false, scratch.allocator());
    Value out = Value::matrix(m.ny, m.nu, ValueType::COMPLEX, mr);
    const auto aRef = (m.n > 0u) ? keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n) : keel::MatRef<keel::f64>{};
    const auto bRef = (m.n > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu) : keel::MatRef<keel::f64>{};
    const auto cRef = (m.ny > 0u && m.n > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n) : keel::MatRef<keel::f64>{};
    const auto dRef = (m.ny > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.d.as_ref(), m.ny, m.nu) : keel::MatRef<keel::f64>{};
    keel::MutMatRef<keel::c64> hRef(keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), m.ny * m.nu), m.ny, m.nu);
    if (!stem::control::evalfr_ss_s(aRef, bRef, cRef, dRef, s, hRef, scratch.allocator()).is_ok()) {
        throw Error("evalfr: state-space frequency evaluation failed",
                    0, 0, "evalfr", "", "numkit:evalfr:eval");
    }
    return detail::collapseRealIfZeroImag(out, mr);
}

void freqresp(const Value &sys, const Value &wArg, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, wArg, opts), 1u, 6u, "freqresp");
    validateFreqSys(sys, /*acceptFrd=*/true);

    if (detail::isLtiKind(sys, "frd")) {
        auto [r, f] = frdata<2>(sys, {}, mr);
        if (outs.size() >= 1u) outs[0] = keel::move(r);
        if (outs.size() >= 2u) outs[1] = keel::move(f);
        return;
    }

    const auto io = detail::ltiIoDims(sys);
    const auto wv = readFreqGrid(sys, wArg, mr);
    const keel::usize nw = wv.size();
    Value hOut = Value::matrix3dUninit(io.ny, io.nu, nw, ValueType::COMPLEX, mr);
    const keel::f64 ts = detail::ltiSampleTime(sys);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (io.ny == 1u && io.nu == 1u && (detail::isLtiKind(sys, "tf") || detail::isLtiKind(sys, "zpk"))) {
        const auto [num, den] = detail::extractOpenLoopNumDen(sys, "freqresp", scratch.allocator());
        keel::discard(stem::control::freqresp_tf(
            num.as_ref(), den.as_ref(), wv.as_ref(), ts,
            keel::MutArrayRef<keel::c64>(hOut.dataMut<keel::c64>(), nw)));
    } else if (io.ny * io.nu * nw > 0u) {
        const auto m = detail::extractMimoSs(sys, "freqresp", false, scratch.allocator());
        const auto aRef = (m.n > 0u) ? keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n) : keel::MatRef<keel::f64>{};
        const auto bRef = (m.n > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu) : keel::MatRef<keel::f64>{};
        const auto cRef = (m.ny > 0u && m.n > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n) : keel::MatRef<keel::f64>{};
        const auto dRef = (m.ny > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.d.as_ref(), m.ny, m.nu) : keel::MatRef<keel::f64>{};
        keel::MutVolRef<keel::c64> hVol(
            keel::MutArrayRef<keel::c64>(hOut.dataMut<keel::c64>(), io.ny * io.nu * nw),
            io.ny, io.nu, nw);
        keel::discard(stem::control::freqresp_ss(aRef, bRef, cRef, dRef, wv.as_ref(), ts, hVol, scratch.allocator()));
    }

    if (outs.size() >= 1u) outs[0] = detail::collapseRealIfZeroImag(hOut, mr);
    if (outs.size() >= 2u) outs[1] = fromCol(wv.as_ref(), mr);
}

void bode(const Value &sysArg, const Value &wArg, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sysArg, wArg, opts), 0u, 6u, "bode");
    Value sys, wIn;
    bool polyForm = false;
    resolvePolyOrSys(sysArg, wArg, opts, sys, wIn, polyForm, mr);
    validateFreqSys(sys, /*acceptFrd=*/true);

    if (polyForm) {
        const auto [num, den] = detail::extractOpenLoopNumDen(sys, "bode", mr);
        const auto w = readFreqGrid(sys, wIn, mr);
        keel::Array<keel::f64> mag(w.size(), 0.0, mr);
        keel::Array<keel::f64> phase(w.size(), 0.0, mr);
        keel::discard(stem::control::bode_tf(num.as_ref(), den.as_ref(), w.as_ref(), detail::ltiSampleTime(sys),
                                             mag.as_mut_ref(), phase.as_mut_ref(), mr));
        if (outs.size() >= 1u) outs[0] = fromCol(mag.as_ref(), mr);
        if (outs.size() >= 2u) outs[1] = fromCol(phase.as_ref(), mr);
        if (outs.size() >= 3u) outs[2] = fromCol(w.as_ref(), mr);
        return;
    }

    auto [hVal, wVal] = freqresp<2>(sys, wIn, {}, mr);
    const auto io = detail::ltiIoDims(sys);
    const keel::usize nw = wVal.numel();
    Value magVal = Value::matrix3dUninit(io.ny, io.nu, nw, ValueType::DOUBLE, mr);
    Value phaseVal = Value::matrix3dUninit(io.ny, io.nu, nw, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto hVol = keel::VolRef<keel::c64>(coerce::viewComplex(hVal, scratch), io.ny, io.nu, nw);
    keel::MutVolRef<keel::f64> mVol(keel::MutArrayRef<keel::f64>(magVal.dataMut<keel::f64>(), io.ny * io.nu * nw), io.ny, io.nu, nw);
    keel::MutVolRef<keel::f64> pVol(keel::MutArrayRef<keel::f64>(phaseVal.dataMut<keel::f64>(), io.ny * io.nu * nw), io.ny, io.nu, nw);
    keel::discard(stem::control::bode_from_freqresp(hVol, mVol, pVol, scratch.allocator()));
    if (outs.size() >= 1u) outs[0] = keel::move(magVal);
    if (outs.size() >= 2u) outs[1] = keel::move(phaseVal);
    if (outs.size() >= 3u) outs[2] = keel::move(wVal);
}

void nyquist(const Value &sysArg, const Value &wArg, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sysArg, wArg, opts), 0u, 6u, "nyquist");
    Value sys, wIn;
    bool polyForm = false;
    resolvePolyOrSys(sysArg, wArg, opts, sys, wIn, polyForm, mr);
    validateFreqSys(sys, /*acceptFrd=*/true);

    if (polyForm) {
        const auto [num, den] = detail::extractOpenLoopNumDen(sys, "nyquist", mr);
        const auto w = readFreqGrid(sys, wIn, mr);
        keel::Array<keel::f64> re(w.size(), 0.0, mr);
        keel::Array<keel::f64> im(w.size(), 0.0, mr);
        keel::discard(stem::control::nyquist_tf(num.as_ref(), den.as_ref(), w.as_ref(), detail::ltiSampleTime(sys),
                                                re.as_mut_ref(), im.as_mut_ref()));
        if (outs.size() >= 1u) outs[0] = fromCol(re.as_ref(), mr);
        if (outs.size() >= 2u) outs[1] = fromCol(im.as_ref(), mr);
        if (outs.size() >= 3u) outs[2] = fromCol(w.as_ref(), mr);
        return;
    }

    auto [hVal, wVal] = freqresp<2>(sys, wIn, {}, mr);
    const auto io = detail::ltiIoDims(sys);
    const keel::usize nw = wVal.numel();
    Value reVal = Value::matrix3dUninit(io.ny, io.nu, nw, ValueType::DOUBLE, mr);
    Value imVal = Value::matrix3dUninit(io.ny, io.nu, nw, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto hVol = keel::VolRef<keel::c64>(coerce::viewComplex(hVal, scratch), io.ny, io.nu, nw);
    keel::MutVolRef<keel::f64> rVol(keel::MutArrayRef<keel::f64>(reVal.dataMut<keel::f64>(), io.ny * io.nu * nw), io.ny, io.nu, nw);
    keel::MutVolRef<keel::f64> iVol(keel::MutArrayRef<keel::f64>(imVal.dataMut<keel::f64>(), io.ny * io.nu * nw), io.ny, io.nu, nw);
    keel::discard(stem::control::nyquist_from_freqresp(hVol, rVol, iVol));
    if (outs.size() >= 1u) outs[0] = keel::move(reVal);
    if (outs.size() >= 2u) outs[1] = keel::move(imVal);
    if (outs.size() >= 3u) outs[2] = keel::move(wVal);
}

void rlocus(const Value &sysArg, const Value &kArg, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sysArg, kArg, opts), 0u, 5u, "rlocus");
    const Value sys = sysArg.isUnset() ? detail::defaultDemoSys(mr) : sysArg;
    validateFreqSys(sys);
    const auto io = detail::ltiIoDims(sys);
    if (io.ny != 1u || io.nu != 1u)
        throw Error("rlocus: only SISO models are supported", 0, 0, "rlocus", "", "numkit:rlocus:mimo");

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
        ks = coerce::toDoubleArray(kArg, mr);
    }

    const keel::usize kCount = ks.size();
    Value rMat = Value::matrix(n, kCount, ValueType::COMPLEX, mr);
    if (n > 0u && kCount > 0u) {
        keel::discard(stem::control::rlocus_tf(
            num.as_ref(), den.as_ref(), ks.as_ref(),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(rMat.dataMut<keel::c64>(), n * kCount), n, kCount),
            mr));
    }
    if (outs.size() >= 1u) outs[0] = detail::collapseRealIfZeroImag(rMat, mr);
    if (outs.size() >= 2u) {
        const bool wantRow = kArg.isUnset() || kArg.numel() == 0u ||
                             kArg.dims().cols() >= kArg.dims().rows();
        outs[1] = wantRow ? fromRow(ks.as_ref(), mr) : fromCol(ks.as_ref(), mr);
    }
}

} // namespace numkit::control

// Time-domain response functions: step, impulse, initial, lsim.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <stem/control.h>
#include <keel/core.h>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

keel::Array<keel::f64> resolveTimeGrid(const Value &sys, const Value &tArg, keel::Allocator *mr)
{
    if (tArg.isUnset() || tArg.numel() <= 1u) {
        const Value poles = pole(sys, {}, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::f64 tOverride = (tArg.numel() == 1u) ? tArg.toScalar() : 0.0;
        auto res = stem::control::pick_time_grid(coerce::viewComplex(poles, scratch), tOverride, mr);
        return res.is_ok() ? keel::move(*res) : keel::Array<keel::f64>(mr);
    }
    return coerce::toDoubleArray(tArg, mr);
}

void resolveStepImpulseArgs(const Value &sysArg, const Value &tArg,
                            keel::ArrayRef<Value> opts, Value &sysOut,
                            Value &tOut, keel::Allocator *mr)
{
    if (sysArg.isUnset()) {
        sysOut = detail::defaultDemoSys(mr);
        tOut = Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
        return;
    }
    if (!tArg.isUnset() && !sysArg.isStruct() && !sysArg.isObject()
        && (sysArg.isNumeric() || sysArg.isComplex())
        && (tArg.isNumeric() || tArg.isComplex())) {
        sysOut = tf(sysArg, tArg, Value::scalar(0.0, mr), {}, mr);
        tOut = opts.empty() ? Value::matrix(1u, 0u, ValueType::DOUBLE, mr) : opts[0];
        return;
    }
    sysOut = sysArg;
    tOut = tArg.isUnset() ? Value::matrix(1u, 0u, ValueType::DOUBLE, mr) : tArg;
}

keel::Array<keel::f64> runSisoSim(const detail::SisoSsData &s,
                                  keel::ArrayRef<keel::f64> t,
                                  keel::ArrayRef<keel::f64> u,
                                  keel::ArrayRef<keel::f64> x0,
                                  Value *xOut, keel::Allocator *mr)
{
    const keel::usize nSteps = t.size();
    keel::Array<keel::f64> y(nSteps, 0.0, mr);
    Value xm;
    keel::MutMatRef<keel::f64> trajRef{};
    if (xOut) {
        xm = Value::matrix(nSteps, s.n, ValueType::DOUBLE, mr);
        if (nSteps > 0u && s.n > 0u) {
            trajRef = keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(xm.dataMut<keel::f64>(), nSteps * s.n), nSteps, s.n);
        }
    }
    const keel::MatRef<keel::f64> aRef =
        (s.n > 0u) ? keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n) : keel::MatRef<keel::f64>{};
    keel::discard(stem::control::simulate_siso(aRef, s.b.as_ref(), s.c.as_ref(), s.d, s.ts,
                                       t, u, x0, y.as_mut_ref(), trajRef, mr));
    if (xOut) *xOut = keel::move(xm);
    return y;
}

void emitResponseOutputs(keel::ArrayRef<keel::f64> y,
                         keel::ArrayRef<keel::f64> t,
                         Value xOut,
                         keel::MutArrayRef<Value> outs,
                         keel::Allocator *mr)
{
    if (outs.size() >= 1u) outs[0] = fromCol(y, mr);
    if (outs.size() >= 2u) outs[1] = fromCol(t, mr);
    if (outs.size() >= 3u) outs[2] = keel::move(xOut);
}

void verifyLsimInputs(const Value &u, const Value &t, const Value &x0)
{
    argcheck::require(u, "lsim", "u", 2, argcheck::kNumericLogical);
    const ValueType tt = t.type();
    if (tt != ValueType::DOUBLE && tt != ValueType::SINGLE) {
        throw Error(keel::format("lsim: input 3 (t) must be a real double or single time vector (got a {} {} array).",
                                 t.dims().toString(), mtypeName(tt)),
                    0, 0, "lsim", "", "numkit:lsim:t");
    }
    argcheck::require(x0, "lsim", "x0", 4, argcheck::kNumericLogical);
    if (t.numel() < 2u) {
        throw Error("lsim: t must have at least 2 samples", 0, 0, "lsim", "", "numkit:lsim:t");
    }
}

Value buildLsimTimeGrid(const Value &sys, const Value &u, const Value &t, keel::Allocator *mr)
{
    if (!t.isUnset() && !t.isEmpty())
        return t;
    const keel::f64 ts = detail::ltiSampleTime(sys);
    if (ts == 0.0) {
        throw Error("lsim: time vector t is required for continuous-time models.",
                    0, 0, "lsim", "", "numkit:lsim:t");
    }
    const keel::f64 dt = (ts > 0.0) ? ts : 1.0;
    const keel::usize nSteps = u.numel();
    if (nSteps == 0u)
        return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    return reshape2D(colonRange(0.0, dt, keel::as<keel::f64>(nSteps - 1u) * dt, mr), nSteps, 1u, mr);
}

Value runLsimMimoReal(const Value &sd, keel::ArrayRef<keel::f64> tVec,
                      const Value &uIn, const Value &x0In, bool useFoh,
                      Value *xOut, keel::Allocator *mr)
{
    const Value &av = structs::field(sd, "A");
    const Value &bv = structs::field(sd, "B");
    const Value &cv = structs::field(sd, "C");
    const Value &dv = structs::field(sd, "D");
    const keel::usize n = av.dims().rows();
    const keel::usize nu = bv.dims().cols();
    const keel::usize ny = cv.dims().rows();
    const keel::usize nSteps = tVec.size();

    bool uTransposed = false;
    if (uIn.dims().rows() == nSteps && uIn.dims().cols() == nu) {
        uTransposed = false;
    } else if (uIn.dims().cols() == nSteps && uIn.dims().rows() == nu) {
        uTransposed = true;
    } else {
        throw Error("lsim: u dimensions must match time vector length and input count",
                    0, 0, "lsim", "", "numkit:lsim:size");
    }
    if (x0In.numel() != 0u && x0In.numel() != n) {
        throw Error(keel::format("lsim: input 4 (x0) must have one entry per state (got {} entries for {} states).",
                                 x0In.numel(), n),
                    0, 0, "lsim", "", "numkit:lsim:x0");
    }

    keel::Array<keel::f64> uCol = coerce::toDoubleArray(uIn, mr);
    if (uTransposed && nSteps > 0u && nu > 0u) {
        keel::Array<keel::f64> transposed(nSteps * nu, 0.0, mr);
        keel::discard(stem::control::transpose_2d(
            keel::MatRef<keel::f64>(uCol.as_ref(), nu, nSteps),
            keel::MutMatRef<keel::f64>(transposed.as_mut_ref(), nSteps, nu)));
        uCol = keel::move(transposed);
    }

    Value yOut = Value::matrix(nSteps, ny, ValueType::DOUBLE, mr);
    if (xOut)
        *xOut = Value::matrix(nSteps, n, ValueType::DOUBLE, mr);
    if (ny == 0u)
        return yOut;

    const auto a = coerce::toDoubleArray(av, mr);
    const auto b = coerce::toDoubleArray(bv, mr);
    const auto c = coerce::toDoubleArray(cv, mr);
    keel::Array<keel::f64> d = coerce::toDoubleArray(dv, mr);
    if (d.size() != ny * nu) {
        const keel::f64 dFill = (d.size() == 1u) ? d[0] : 0.0;
        d = keel::Array<keel::f64>(ny * nu, dFill, mr);
    }
    const keel::Array<keel::f64> x0 =
        (x0In.numel() == n && n > 0u) ? coerce::toDoubleArray(x0In, mr) : keel::Array<keel::f64>(mr);
    const keel::f64 ts = structs::field(sd, "Ts").toScalar();

    keel::MutMatRef<keel::f64> xRef{};
    if (xOut && nSteps > 0u && n > 0u) {
        xRef = keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(xOut->dataMut<keel::f64>(), nSteps * n), nSteps, n);
    }
    keel::discard(stem::control::simulate_mimo_ex(
        (n > 0u) ? keel::MatRef<keel::f64>(a.as_ref(), n, n) : keel::MatRef<keel::f64>{},
        (n > 0u && nu > 0u) ? keel::MatRef<keel::f64>(b.as_ref(), n, nu) : keel::MatRef<keel::f64>{},
        (ny > 0u && n > 0u) ? keel::MatRef<keel::f64>(c.as_ref(), ny, n) : keel::MatRef<keel::f64>{},
        (nu > 0u) ? keel::MatRef<keel::f64>(d.as_ref(), ny, nu) : keel::MatRef<keel::f64>{},
        ts, tVec,
        (nu > 0u) ? keel::MatRef<keel::f64>(uCol.as_ref(), nSteps, nu) : keel::MatRef<keel::f64>{},
        x0.as_ref(),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(yOut.dataMut<keel::f64>(), nSteps * ny), nSteps, ny),
        xRef, useFoh, mr));
    return yOut;
}

bool parseLsimUseFoh(const Value &x0, keel::ArrayRef<Value> opts)
{
    auto parseStr = [](const Value &v, bool &isZ) {
        if (!v.isText()) return false;
        keel::String m = v.toString();
        m.to_ascii_lower_in_place();
        if (m == "zoh") { isZ = true; return true; }
        if (m == "foh") { isZ = false; return true; }
        throw Error(keel::format("lsim: method must be 'zoh' or 'foh' (got '{}')", v.asStringRef()),
                    0, 0, "lsim", "", "numkit:lsim:method");
    };
    bool isZ = false;
    if (!opts.empty() && parseStr(opts[0], isZ)) return !isZ;
    if (!x0.isUnset() && parseStr(x0, isZ)) return !isZ;
    return true;
}

Value runLsimCore(const Value &sys, const Value &uIn, const Value &tIn,
                  const Value &x0In, bool useFoh, Value *xOut, keel::Allocator *mr)
{
    verifyLsimInputs(uIn, tIn, x0In);
    const auto t = coerce::toDoubleArray(tIn, mr);

    const bool isSS = detail::isLtiKind(sys, "ss");
    if (isSS) {
        const Value &sd = detail::ltiStruct(sys);
        const keel::usize nu = structs::field(sd, "B").dims().cols();
        const keel::usize ny = structs::field(sd, "C").dims().rows();
        if ((nu > 1u || ny > 1u) && !uIn.isComplex() && !x0In.isComplex())
            return runLsimMimoReal(sd, t.as_ref(), uIn, x0In, useFoh, xOut, mr);
    }

    const detail::SisoSsData s = detail::extractSisoSs(sys, "lsim", mr);
    if (uIn.numel() != t.size()) {
        throw Error("lsim: u and t must be the same length",
                    0, 0, "lsim", "", "numkit:lsim:size");
    }
    if (isSS && x0In.numel() != 0u && x0In.numel() != s.n) {
        throw Error(keel::format("lsim: input 4 (x0) must have one entry per state (got {} entries for {} states).",
                                 x0In.numel(), s.n),
                    0, 0, "lsim", "", "numkit:lsim:x0");
    }

    if (uIn.isComplex() || (isSS && x0In.isComplex())) {
        const keel::usize nSteps = t.size();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto uC = coerce::viewComplex(uIn, scratch);
        const auto x0C = (isSS && x0In.numel() == s.n && s.n > 0u)
            ? coerce::viewComplex(x0In, scratch)
            : keel::ArrayRef<keel::c64>{};
        Value yOut = Value::matrix(nSteps, 1u, ValueType::COMPLEX, mr);
        Value xm;
        keel::MutMatRef<keel::c64> xRef{};
        if (xOut) {
            xm = Value::matrix(nSteps, s.n, ValueType::COMPLEX, mr);
            if (nSteps > 0u && s.n > 0u) {
                xRef = keel::MutMatRef<keel::c64>(
                    keel::MutArrayRef<keel::c64>(xm.dataMut<keel::c64>(), nSteps * s.n), nSteps, s.n);
            }
        }
        const keel::MatRef<keel::f64> aRef =
            (s.n > 0u) ? keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n) : keel::MatRef<keel::f64>{};
        keel::discard(stem::control::simulate_siso_complex(
            aRef, s.b.as_ref(), s.c.as_ref(), s.d, s.ts, t.as_ref(),
            uC, x0C, keel::MutArrayRef<keel::c64>(yOut.dataMut<keel::c64>(), nSteps), xRef, mr));
        if (xOut) *xOut = keel::move(xm);
        return yOut;
    }

    const auto u = coerce::toDoubleArray(uIn, mr);
    const keel::Array<keel::f64> x0 =
        (isSS && x0In.numel() == s.n && s.n > 0u)
            ? coerce::toDoubleArray(x0In, mr)
            : keel::Array<keel::f64>(s.n, 0.0, mr);
    if (s.ts <= 0.0 && useFoh) {
        const keel::usize nSteps = t.size();
        Value yOut = Value::matrix(nSteps, 1u, ValueType::DOUBLE, mr);
        Value xm;
        keel::MutMatRef<keel::f64> trajRef{};
        if (xOut) {
            xm = Value::matrix(nSteps, s.n, ValueType::DOUBLE, mr);
            if (nSteps > 0u && s.n > 0u) {
                trajRef = keel::MutMatRef<keel::f64>(
                    keel::MutArrayRef<keel::f64>(xm.dataMut<keel::f64>(), nSteps * s.n), nSteps, s.n);
            }
        }
        const keel::MatRef<keel::f64> aRef =
            (s.n > 0u) ? keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n) : keel::MatRef<keel::f64>{};
        keel::discard(stem::control::simulate_siso_foh(
            aRef, s.b.as_ref(), s.c.as_ref(), s.d, s.ts, t.as_ref(), u.as_ref(), x0.as_ref(),
            keel::MutArrayRef<keel::f64>(yOut.dataMut<keel::f64>(), nSteps), trajRef, mr));
        if (xOut) *xOut = keel::move(xm);
        return yOut;
    }
    const auto y = runSisoSim(s, t.as_ref(), u.as_ref(), x0.as_ref(), xOut, mr);
    return fromCol(y.as_ref(), mr);
}

void runMimoStepOrImpulse(const Value &model, const Value &tIn, bool isImpulse,
                          keel::StringRef fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto m = detail::extractMimoSs(model, fn, false, scratch.allocator());
    const auto t = resolveTimeGrid(model, tIn, mr);
    const keel::usize nSteps = t.size();
    Value yOut = Value::matrix3dUninit(nSteps, m.ny, m.nu, ValueType::DOUBLE, mr);
    Value xOut;
    keel::MutVolRef<keel::f64> xVol{};
    if (outs.size() >= 3u) {
        xOut = Value::matrix3dUninit(nSteps, m.n, m.nu, ValueType::DOUBLE, mr);
        if (nSteps > 0u && m.n > 0u && m.nu > 0u) {
            xVol = keel::MutVolRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(xOut.dataMut<keel::f64>(), nSteps * m.n * m.nu),
                nSteps, m.n, m.nu);
        }
    }
    if (nSteps > 0u && m.ny > 0u && m.nu > 0u) {
        keel::MutVolRef<keel::f64> yVol(
            keel::MutArrayRef<keel::f64>(yOut.dataMut<keel::f64>(), nSteps * m.ny * m.nu),
            nSteps, m.ny, m.nu);
        keel::discard(stem::control::simulate_mimo_step_impulse(
            (m.n > 0u) ? keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n) : keel::MatRef<keel::f64>{},
            (m.n > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu) : keel::MatRef<keel::f64>{},
            (m.ny > 0u && m.n > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n) : keel::MatRef<keel::f64>{},
            keel::MatRef<keel::f64>(m.d.as_ref(), m.ny, m.nu),
            m.ts, t.as_ref(), isImpulse, yVol, xVol, scratch.allocator()));
    }
    if (outs.size() >= 1u) outs[0] = keel::move(yOut);
    if (outs.size() >= 2u) outs[1] = fromCol(t.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = keel::move(xOut);
}

} // namespace

void step(const Value &sys, const Value &tArg, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, tArg, opts), 0u, 6u, "step");
    Value model, tIn;
    resolveStepImpulseArgs(sys, tArg, opts, model, tIn, mr);
    const auto io = detail::ltiIoDims(model);
    if (io.ny > 1u || io.nu > 1u) {
        runMimoStepOrImpulse(model, tIn, /*isImpulse=*/false, "step", outs, mr);
        return;
    }
    const detail::SisoSsData s = detail::extractSisoSs(model, "step", mr);
    const auto t = resolveTimeGrid(model, tIn, mr);
    const keel::Array<keel::f64> u(t.size(), 1.0, mr);
    const keel::Array<keel::f64> x0(s.n, 0.0, mr);
    Value xOut;
    const auto y = runSisoSim(s, t.as_ref(), u.as_ref(), x0.as_ref(),
                              outs.size() >= 3u ? &xOut : nullptr, mr);
    emitResponseOutputs(y.as_ref(), t.as_ref(), keel::move(xOut), outs, mr);
}

void impulse(const Value &sys, const Value &tArg, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, tArg, opts), 0u, 6u, "impulse");
    Value model, tIn;
    resolveStepImpulseArgs(sys, tArg, opts, model, tIn, mr);
    const auto io = detail::ltiIoDims(model);
    if (io.ny > 1u || io.nu > 1u) {
        runMimoStepOrImpulse(model, tIn, /*isImpulse=*/true, "impulse", outs, mr);
        return;
    }
    const detail::SisoSsData s = detail::extractSisoSs(model, "impulse", mr);
    const auto t = resolveTimeGrid(model, tIn, mr);
    keel::Array<keel::f64> x0(s.n, 0.0, mr);
    keel::Array<keel::f64> u(t.size(), 0.0, mr);
    if (s.ts > 0.0) {
        if (!u.empty()) u[0] = 1.0 / s.ts;
    } else if (s.ts == -1.0) {
        if (!u.empty()) u[0] = 1.0;
    } else {
        x0 = s.b.clone();
    }
    Value xOut;
    const auto y = runSisoSim(s, t.as_ref(), u.as_ref(), x0.as_ref(),
                              outs.size() >= 3u ? &xOut : nullptr, mr);
    emitResponseOutputs(y.as_ref(), t.as_ref(), keel::move(xOut), outs, mr);
}

void initial(const Value &sys, const Value &x0Arg, const Value &tArg,
             keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, x0Arg, tArg, opts), 2u, 6u, "initial");
    if (!detail::isLtiKind(sys, "ss")) {
        throw Error("initial: input 1 (sys) must be a state-space (ss) model",
                    0, 0, "initial", "", "numkit:initial:kind");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto m = detail::extractMimoSs(sys, "initial", false, scratch.allocator());
    const Value tIn = tArg.isUnset() ? Value::matrix(1u, 0u, ValueType::DOUBLE, mr) : tArg;
    const auto t = resolveTimeGrid(sys, tIn, mr);
    const keel::usize nSteps = t.size();
    keel::Array<keel::f64> x0(m.n, 0.0, scratch.allocator());
    if (x0Arg.numel() == m.n && m.n > 0u) {
        x0 = coerce::toDoubleArray(x0Arg, scratch.allocator());
    } else if (x0Arg.numel() != 0u) {
        throw Error("initial: x0 length must equal the number of states",
                    0, 0, "initial", "", "numkit:initial:x0");
    }
    Value yOut = Value::matrix(nSteps, m.ny, ValueType::DOUBLE, mr);
    Value xOut;
    keel::MutMatRef<keel::f64> xRef{};
    if (outs.size() >= 3u) {
        xOut = Value::matrix(nSteps, m.n, ValueType::DOUBLE, mr);
        if (nSteps > 0u && m.n > 0u) {
            xRef = keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(xOut.dataMut<keel::f64>(), nSteps * m.n), nSteps, m.n);
        }
    }
    const keel::Array<keel::f64> uZeros(nSteps * m.nu, 0.0, scratch.allocator());
    keel::discard(stem::control::simulate_mimo_ex(
        (m.n > 0u) ? keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n) : keel::MatRef<keel::f64>{},
        (m.n > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu) : keel::MatRef<keel::f64>{},
        (m.ny > 0u && m.n > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n) : keel::MatRef<keel::f64>{},
        (m.ny > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.d.as_ref(), m.ny, m.nu) : keel::MatRef<keel::f64>{},
        m.ts, t.as_ref(),
        (m.nu > 0u) ? keel::MatRef<keel::f64>(uZeros.as_ref(), nSteps, m.nu) : keel::MatRef<keel::f64>{},
        x0.as_ref(),
        (m.ny > 0u && nSteps > 0u) ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(yOut.dataMut<keel::f64>(), nSteps * m.ny), nSteps, m.ny) : keel::MutMatRef<keel::f64>{},
        xRef, false, scratch.allocator()));
    if (outs.size() >= 1u) outs[0] = keel::move(yOut);
    if (outs.size() >= 2u) outs[1] = fromCol(t.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = keel::move(xOut);
}

void lsim(const Value &sys, const Value &u, const Value &t, const Value &x0,
          keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize total = detail::countTotalArgs(sys, u, t, x0, opts);
    argcheck::checkNargin(total, 2u, 7u, "lsim");
    const bool useFoh = parseLsimUseFoh(x0, opts);

    if (!sys.isStruct() && !sys.isObject()
        && (sys.isNumeric() || sys.isComplex())
        && (u.isNumeric() || u.isComplex())) {
        if (total >= 6u) {
            const Value model = ss(sys, u, t, x0, Value::scalar(0.0, mr), {}, mr);
            const Value x0Val = (total >= 7u) ? opts[2] : Value::Empty;
            Value xOut;
            Value y = runLsimCore(model, opts[0], opts[1], x0Val, useFoh,
                                  outs.size() >= 2u ? &xOut : nullptr, mr);
            if (outs.size() >= 1u) outs[0] = keel::move(y);
            if (outs.size() >= 2u) outs[1] = keel::move(xOut);
            return;
        }
        if (total >= 4u) {
            const Value model = tf(sys, u, Value::scalar(0.0, mr), {}, mr);
            const Value x0Val = (total >= 5u) ? opts[0] : Value::Empty;
            Value xOut;
            Value y = runLsimCore(model, t, x0, x0Val, useFoh,
                                  outs.size() >= 2u ? &xOut : nullptr, mr);
            if (outs.size() >= 1u) outs[0] = keel::move(y);
            if (outs.size() >= 2u) outs[1] = keel::move(xOut);
            return;
        }
    }

    const Value tGrid = buildLsimTimeGrid(sys, u, t, mr);
    const Value x0Val = (!x0.isUnset() && !x0.isText()) ? x0 : Value::Empty;
    Value xOut;
    Value y = runLsimCore(sys, u, tGrid, x0Val, useFoh,
                          outs.size() >= 3u ? &xOut : nullptr, mr);
    if (outs.size() >= 1u) outs[0] = keel::move(y);
    if (outs.size() >= 2u) outs[1] = fromCol(coerce::toDoubleArray(tGrid, mr).as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = keel::move(xOut);
}

} // namespace numkit::control

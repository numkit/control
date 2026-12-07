// Time-domain response functions: step, impulse, initial, lsim.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <stem/control.h>

namespace numkit::control {

namespace {

keel::Array<keel::f64> resolveTimeGrid(const Value &sys, const Value &tArg, keel::Allocator *mr)
{
    if (tArg.isUnset() || tArg.numel() <= 1u) {
        const Value poles = pole(sys, {}, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::f64 tOverride = (tArg.numel() == 1u) ? tArg.toScalar() : 0.0;
        auto res = stem::control::pick_time_grid(poles.viewComplex(scratch), tOverride, mr);
        return res.is_ok() ? keel::move(*res) : keel::Array<keel::f64>(mr);
    }
    return tArg.toDoubleArray(mr);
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
                keel::MutArrayRef<keel::f64>(xm.doubleDataMut(), nSteps * s.n), nSteps, s.n);
        }
    }
    const keel::MatRef<keel::f64> aRef =
        (s.n > 0u) ? keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n) : keel::MatRef<keel::f64>{};
    (void)stem::control::simulate_siso(aRef, s.b.as_ref(), s.c.as_ref(), s.d, s.ts,
                                       t, u, x0, y.as_mut_ref(), trajRef, mr);
    if (xOut) *xOut = keel::move(xm);
    return y;
}

void emitResponseOutputs(keel::ArrayRef<keel::f64> y,
                         keel::ArrayRef<keel::f64> t,
                         Value xOut,
                         keel::MutArrayRef<Value> outs,
                         keel::Allocator *mr)
{
    if (outs.size() >= 1u) outs[0] = Value::fromCol(y, mr);
    if (outs.size() >= 2u) outs[1] = Value::fromCol(t, mr);
    if (outs.size() >= 3u) outs[2] = keel::move(xOut);
}

void verifyLsimInputs(const Value &u, const Value &t, const Value &x0)
{
    argcheck::require(u, "lsim", "u", 2, argcheck::kNumericLogical);
    const ValueType tt = t.type();
    if (tt != ValueType::DOUBLE && tt != ValueType::SINGLE) {
        throw Error(keel::format("lsim: input 3 (t) must be a real double or single time vector (got a {} {} array).",
                                 t.shapeString(), mtypeName(tt)),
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
    return Value::colonRange(0.0, dt, keel::as<keel::f64>(nSteps - 1u) * dt, mr)
        .reshape(nSteps, 1u, mr);
}

Value runLsimMimoReal(const Value &sd, keel::ArrayRef<keel::f64> tVec,
                      const Value &uIn, const Value &x0In,
                      Value *xOut, keel::Allocator *mr)
{
    const Value &av = sd.field("A");
    const Value &bv = sd.field("B");
    const Value &cv = sd.field("C");
    const Value &dv = sd.field("D");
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

    keel::Array<keel::f64> uCol = uIn.toDoubleArray(mr);
    if (uTransposed && nSteps > 0u && nu > 0u) {
        keel::Array<keel::f64> transposed(nSteps * nu, 0.0, mr);
        (void)stem::control::transpose_2d(
            keel::MatRef<keel::f64>(uCol.as_ref(), nu, nSteps),
            keel::MutMatRef<keel::f64>(transposed.as_mut_ref(), nSteps, nu));
        uCol = keel::move(transposed);
    }

    Value yOut = Value::matrix(nSteps, ny, ValueType::DOUBLE, mr);
    if (xOut)
        *xOut = Value::matrix(nSteps, n, ValueType::DOUBLE, mr);
    if (ny == 0u)
        return yOut;

    const auto a = av.toDoubleArray(mr);
    const auto b = bv.toDoubleArray(mr);
    const auto c = cv.toDoubleArray(mr);
    keel::Array<keel::f64> d = dv.toDoubleArray(mr);
    if (d.size() != ny * nu) {
        const keel::f64 dFill = (d.size() == 1u) ? d[0] : 0.0;
        d = keel::Array<keel::f64>(ny * nu, dFill, mr);
    }
    const keel::Array<keel::f64> x0 =
        (x0In.numel() == n && n > 0u) ? x0In.toDoubleArray(mr) : keel::Array<keel::f64>(mr);
    const keel::f64 ts = sd.field("Ts").toScalar();

    keel::MutMatRef<keel::f64> xRef{};
    if (xOut && nSteps > 0u && n > 0u) {
        xRef = keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(xOut->doubleDataMut(), nSteps * n), nSteps, n);
    }
    (void)stem::control::simulate_mimo(
        (n > 0u) ? keel::MatRef<keel::f64>(a.as_ref(), n, n) : keel::MatRef<keel::f64>{},
        (n > 0u && nu > 0u) ? keel::MatRef<keel::f64>(b.as_ref(), n, nu) : keel::MatRef<keel::f64>{},
        (ny > 0u && n > 0u) ? keel::MatRef<keel::f64>(c.as_ref(), ny, n) : keel::MatRef<keel::f64>{},
        (nu > 0u) ? keel::MatRef<keel::f64>(d.as_ref(), ny, nu) : keel::MatRef<keel::f64>{},
        ts, tVec,
        (nu > 0u) ? keel::MatRef<keel::f64>(uCol.as_ref(), nSteps, nu) : keel::MatRef<keel::f64>{},
        x0.as_ref(),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(yOut.doubleDataMut(), nSteps * ny), nSteps, ny),
        xRef, mr);
    return yOut;
}

Value runLsimCore(const Value &sys, const Value &uIn, const Value &tIn,
                  const Value &x0In, Value *xOut, keel::Allocator *mr)
{
    verifyLsimInputs(uIn, tIn, x0In);
    const auto t = tIn.toDoubleArray(mr);

    const bool isSS = detail::isLtiKind(sys, "ss");
    if (isSS) {
        const Value &sd = detail::ltiStruct(sys);
        const keel::usize nu = sd.field("B").dims().cols();
        const keel::usize ny = sd.field("C").dims().rows();
        if ((nu > 1u || ny > 1u) && !uIn.isComplex() && !x0In.isComplex())
            return runLsimMimoReal(sd, t.as_ref(), uIn, x0In, xOut, mr);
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
        const auto uC = uIn.viewComplex(scratch);
        const auto x0C = (isSS && x0In.numel() == s.n && s.n > 0u)
            ? x0In.viewComplex(scratch)
            : keel::ArrayRef<keel::c64>{};
        Value yOut = Value::matrix(nSteps, 1u, ValueType::COMPLEX, mr);
        Value xm;
        keel::MutMatRef<keel::c64> xRef{};
        if (xOut) {
            xm = Value::matrix(nSteps, s.n, ValueType::COMPLEX, mr);
            if (nSteps > 0u && s.n > 0u) {
                xRef = keel::MutMatRef<keel::c64>(
                    keel::MutArrayRef<keel::c64>(xm.complexDataMut(), nSteps * s.n), nSteps, s.n);
            }
        }
        const keel::MatRef<keel::f64> aRef =
            (s.n > 0u) ? keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n) : keel::MatRef<keel::f64>{};
        (void)stem::control::simulate_siso_complex(
            aRef, s.b.as_ref(), s.c.as_ref(), s.d, s.ts, t.as_ref(),
            uC, x0C, keel::MutArrayRef<keel::c64>(yOut.complexDataMut(), nSteps), xRef, mr);
        if (xOut) *xOut = keel::move(xm);
        return yOut;
    }

    const auto u = uIn.toDoubleArray(mr);
    const keel::Array<keel::f64> x0 =
        (isSS && x0In.numel() == s.n && s.n > 0u)
            ? x0In.toDoubleArray(mr)
            : keel::Array<keel::f64>(s.n, 0.0, mr);
    const auto y = runSisoSim(s, t.as_ref(), u.as_ref(), x0.as_ref(), xOut, mr);
    return Value::fromCol(y.as_ref(), mr);
}

} // namespace

void step(const Value &sys, const Value &tArg, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, tArg, opts), 0u, 6u, "step");
    Value model, tIn;
    resolveStepImpulseArgs(sys, tArg, opts, model, tIn, mr);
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
    const detail::SisoSsData s = detail::extractSisoSs(model, "impulse", mr);
    const auto t = resolveTimeGrid(model, tIn, mr);
    keel::Array<keel::f64> x0(s.n, 0.0, mr);
    keel::Array<keel::f64> u(t.size(), 0.0, mr);
    if (s.ts > 0.0) {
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
    const detail::SisoSsData s = detail::extractSisoSs(sys, "initial", mr);
    const Value tIn = tArg.isUnset() ? Value::matrix(1u, 0u, ValueType::DOUBLE, mr) : tArg;
    const auto t = resolveTimeGrid(sys, tIn, mr);
    const keel::Array<keel::f64> u(t.size(), 0.0, mr);
    keel::Array<keel::f64> x0(s.n, 0.0, mr);
    if (x0Arg.numel() == s.n && s.n > 0u) {
        x0 = x0Arg.toDoubleArray(mr);
    } else if (x0Arg.numel() != 0u) {
        throw Error("initial: x0 length must equal the number of states",
                    0, 0, "initial", "", "numkit:initial:x0");
    }
    Value xOut;
    const auto y = runSisoSim(s, t.as_ref(), u.as_ref(), x0.as_ref(),
                              outs.size() >= 3u ? &xOut : nullptr, mr);
    emitResponseOutputs(y.as_ref(), t.as_ref(), keel::move(xOut), outs, mr);
}

void lsim(const Value &sys, const Value &u, const Value &t, const Value &x0,
          keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize total = detail::countTotalArgs(sys, u, t, x0, opts);
    argcheck::checkNargin(total, 2u, 7u, "lsim");

    if (!sys.isStruct() && !sys.isObject()
        && (sys.isNumeric() || sys.isComplex())
        && (u.isNumeric() || u.isComplex())) {
        if (total >= 6u) {
            const Value model = ss(sys, u, t, x0, Value::scalar(0.0, mr), {}, mr);
            const Value x0Val = (total >= 7u) ? opts[2] : Value::Empty;
            Value xOut;
            Value y = runLsimCore(model, opts[0], opts[1], x0Val,
                                  outs.size() >= 2u ? &xOut : nullptr, mr);
            if (outs.size() >= 1u) outs[0] = keel::move(y);
            if (outs.size() >= 2u) outs[1] = keel::move(xOut);
            return;
        }
        if (total >= 4u) {
            const Value model = tf(sys, u, Value::scalar(0.0, mr), {}, mr);
            const Value x0Val = (total >= 5u) ? opts[0] : Value::Empty;
            Value xOut;
            Value y = runLsimCore(model, t, x0, x0Val,
                                  outs.size() >= 2u ? &xOut : nullptr, mr);
            if (outs.size() >= 1u) outs[0] = keel::move(y);
            if (outs.size() >= 2u) outs[1] = keel::move(xOut);
            return;
        }
    }

    const Value tGrid = buildLsimTimeGrid(sys, u, t, mr);
    const Value x0Val = (!x0.isUnset() && !x0.isChar() && !x0.isString()) ? x0 : Value::Empty;
    Value xOut;
    Value y = runLsimCore(sys, u, tGrid, x0Val,
                          outs.size() >= 3u ? &xOut : nullptr, mr);
    if (outs.size() >= 1u) outs[0] = keel::move(y);
    if (outs.size() >= 2u) outs[1] = Value::fromCol(tGrid.toDoubleArray(mr).as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = keel::move(xOut);
}

} // namespace numkit::control

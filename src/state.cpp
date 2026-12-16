// State-space structural properties and pole placement: ctrb, obsv, gram, covar, acker, place.

#include "control_internal.hpp"

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/utf8.h>
#include <keel/vmath.h>
#include <stem/control.h>
#include <keel/core.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

struct StateMatrices
{
    Value a, b, c, d;
};

StateMatrices pullStateMatrices(const Value &sys, keel::StringRef fn, keel::Allocator *mr)
{
    const Value &sd = detail::ltiStruct(sys);
    StateMatrices out;
    if (detail::isLtiKind(sys, "ss")) {
        out.a = structs::field(sd, "A");
        out.b = structs::field(sd, "B");
        out.c = structs::field(sd, "C");
        out.d = structs::field(sd, "D");
        return out;
    }
    if (detail::isLtiKind(sys, "tf")) {
        auto [a, b, c, d] = tf2ss<4>(structs::field(sd, "num"), structs::field(sd, "den"), mr);
        out.a = keel::move(a);
        out.b = keel::move(b);
        out.c = keel::move(c);
        out.d = keel::move(d);
        return out;
    }
    if (detail::isLtiKind(sys, "zpk")) {
        auto [num, den] = zp2tf<2>(structs::field(sd, "z"), structs::field(sd, "p"), structs::field(sd, "k"), mr);
        auto [a, b, c, d] = tf2ss<4>(num, den, mr);
        out.a = keel::move(a);
        out.b = keel::move(b);
        out.c = keel::move(c);
        out.d = keel::move(d);
        return out;
    }
    throw Error(keel::format("{}: input 1 (sys) must be an LTI model (tf/zpk/ss)", fn),
                0, 0, fn, "", keel::format("numkit:{}:kind", fn));
}

void verifyPairMatrices(const Value &a, const Value &x, keel::StringRef fn,
                        keel::StringRef xName, keel::i32 xNum)
{
    detail::requireCoercibleMatrix(a, fn, "A", 1);
    detail::requireNonIntegerMatrix(a, fn, "A", 1);
    detail::requireCoercibleMatrix(x, fn, xName, xNum);
    detail::requireNonIntegerMatrix(x, fn, xName, xNum);
}

struct GramMode {
    char kind = 'c';
    bool chol = false;
};

GramMode parseGramType(const Value &type)
{
    if (!type.isText()) {
        throw Error(keel::format("gram: input 2 (type) must be 'c', 'o', 'cf', or 'of' (got a {} {} array).",
                                 type.dims().toString(), mtypeName(type.type())),
                    0, 0, "gram", "", "numkit:gram:type");
    }
    keel::String ts = type.toString();
    ts.to_ascii_lower_in_place();
    if (ts == "c")  return {'c', false};
    if (ts == "o")  return {'o', false};
    if (ts == "cf") return {'c', true};
    if (ts == "of") return {'o', true};
    throw Error(keel::format("gram: input 2 (type) must be 'c', 'o', 'cf', or 'of' (got '{}').", ts),
                0, 0, "gram", "", "numkit:gram:type");
}

void verifyPlaceInputs(const Value &av, const Value &bv, const Value &pv)
{
    detail::requireCoercibleMatrix(av, "place", "A", 1);
    detail::requireNonIntegerMatrix(av, "place", "A", 1);
    detail::requireCoercibleMatrix(bv, "place", "B", 2);
    detail::requireNonIntegerMatrix(bv, "place", "B", 2);
    argcheck::require(pv, "place", "p", 3, argcheck::kNumericLogical);
    detail::requireNonIntegerMatrix(pv, "place", "p", 3);

    const keel::usize n = av.dims().rows();
    if (av.dims().cols() != n)
        throw Error("place: A must be square", 0, 0, "place", "", "numkit:place:A");
    if (bv.dims().rows() != n || bv.dims().cols() == 0u)
        throw Error("place: B must have n rows and at least 1 column", 0, 0, "place", "", "numkit:place:B");
    if (pv.numel() != n)
        throw Error("place: pole list must have length n", 0, 0, "place", "", "numkit:place:p");
}

void raiseLyapError(bool discrete, keel::Error err)
{
    if (err.is_ok()) return;
    const keel::StringRef fn = discrete ? keel::StringRef("dlyap") : keel::StringRef("lyap");
    throw Error(discrete
                    ? "dlyap: system is singular (A has eigenvalues with product 1)"
                    : "lyap: system is singular (A has eigenvalues with zero sum)",
                0, 0, fn, "", keel::format("numkit:{}:singular", fn));
}

Value ctrbPair(const Value &av, const Value &bv, keel::Allocator *mr)
{
    verifyPairMatrices(av, bv, "ctrb", "B", 2);
    const keel::usize n = av.dims().rows();
    if (av.dims().cols() != n)
        throw Error("ctrb: A must be square", 0, 0, "ctrb", "", "numkit:ctrb:A");
    const keel::usize m = bv.dims().cols();
    if (bv.dims().rows() != n)
        throw Error("ctrb: B must have the same row count as A", 0, 0, "ctrb", "", "numkit:ctrb:B");

    if (n == 0u || m == 0u) {
        return Value::matrix(n, n * m,
                             (av.isComplex() || bv.isComplex()) ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    }

    if (av.isComplex() || bv.isComplex()) {
        const auto a = coerce::toComplexArray(av, mr);
        const auto b = coerce::toComplexArray(bv, mr);
        keel::Array<keel::c64> co(n * (n * m), keel::c64(0.0, 0.0), mr);
        keel::discard(stem::control::ctrb(
            keel::MatRef<keel::c64>(a.as_ref(), n, n),
            keel::MatRef<keel::c64>(b.as_ref(), n, m),
            keel::MutMatRef<keel::c64>(co.as_mut_ref(), n, n * m), mr));
        return fromBuffer(Dims(n, n * m), co.as_ref(), ValueType::COMPLEX, mr);
    }

    const auto a = coerce::toDoubleArray(av, mr);
    const auto b = coerce::toDoubleArray(bv, mr);
    keel::Array<keel::f64> co(n * (n * m), 0.0, mr);
    keel::discard(stem::control::ctrb(
        keel::MatRef<keel::f64>(a.as_ref(), n, n),
        keel::MatRef<keel::f64>(b.as_ref(), n, m),
        keel::MutMatRef<keel::f64>(co.as_mut_ref(), n, n * m), mr));
    return fromBuffer(Dims(n, n * m), co.as_ref(), ValueType::DOUBLE, mr);
}

Value obsvPair(const Value &av, const Value &cv, keel::Allocator *mr)
{
    verifyPairMatrices(av, cv, "obsv", "C", 2);
    const keel::usize n = av.dims().rows();
    if (av.dims().cols() != n)
        throw Error("obsv: A must be square", 0, 0, "obsv", "", "numkit:obsv:A");
    const keel::usize p = cv.dims().rows();
    if (cv.dims().cols() != n)
        throw Error("obsv: C must have the same column count as A", 0, 0, "obsv", "", "numkit:obsv:C");

    if (n == 0u || p == 0u) {
        return Value::matrix(n * p, n,
                             (av.isComplex() || cv.isComplex()) ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    }

    if (av.isComplex() || cv.isComplex()) {
        const auto a = coerce::toComplexArray(av, mr);
        const auto c = coerce::toComplexArray(cv, mr);
        keel::Array<keel::c64> ob((n * p) * n, keel::c64(0.0, 0.0), mr);
        keel::discard(stem::control::obsv(
            keel::MatRef<keel::c64>(a.as_ref(), n, n),
            keel::MatRef<keel::c64>(c.as_ref(), p, n),
            keel::MutMatRef<keel::c64>(ob.as_mut_ref(), n * p, n), mr));
        return fromBuffer(Dims(n * p, n), ob.as_ref(), ValueType::COMPLEX, mr);
    }

    const auto a = coerce::toDoubleArray(av, mr);
    const auto c = coerce::toDoubleArray(cv, mr);
    keel::Array<keel::f64> ob((n * p) * n, 0.0, mr);
    keel::discard(stem::control::obsv(
        keel::MatRef<keel::f64>(a.as_ref(), n, n),
        keel::MatRef<keel::f64>(c.as_ref(), p, n),
        keel::MutMatRef<keel::f64>(ob.as_mut_ref(), n * p, n), mr));
    return fromBuffer(Dims(n * p, n), ob.as_ref(), ValueType::DOUBLE, mr);
}

void verifyAckerInputs(const Value &av, const Value &bv, const Value &pv)
{
    detail::requireCoercibleMatrix(av, "acker", "A", 1);
    detail::requireNonIntegerMatrix(av, "acker", "A", 1);
    detail::requireCoercibleMatrix(bv, "acker", "B", 2);
    detail::requireNonIntegerMatrix(bv, "acker", "B", 2);
    argcheck::require(pv, "acker", "p", 3, argcheck::kNumericLogical);
    detail::requireNonIntegerMatrix(pv, "acker", "p", 3);

    const keel::usize n = av.dims().rows();
    if (av.dims().cols() != n)
        throw Error("acker: A must be square", 0, 0, "acker", "", "numkit:acker:A");
    if (bv.dims().rows() != n || bv.dims().cols() != 1u)
        throw Error("acker: B must be n x 1 (SISO only)", 0, 0, "acker", "", "numkit:acker:B");
    if (pv.numel() != n)
        throw Error("acker: pole list must have length n", 0, 0, "acker", "", "numkit:acker:p");
}

} // namespace

Value ctrb(const Value &aOrSys, const Value &b, keel::Allocator *mr)
{
    argcheck::checkNargin(b.isUnset() ? 1u : 2u, 1u, 2u, "ctrb");
    if (b.isUnset()) {
        auto abc = pullStateMatrices(aOrSys, "ctrb", mr);
        return ctrbPair(abc.a, abc.b, mr);
    }
    return ctrbPair(aOrSys, b, mr);
}

Value obsv(const Value &aOrSys, const Value &c, keel::Allocator *mr)
{
    argcheck::checkNargin(c.isUnset() ? 1u : 2u, 1u, 2u, "obsv");
    if (c.isUnset()) {
        auto abc = pullStateMatrices(aOrSys, "obsv", mr);
        return obsvPair(abc.a, abc.c, mr);
    }
    return obsvPair(aOrSys, c, mr);
}

Value gram(const Value &sys, const Value &type, keel::Allocator *mr)
{
    auto abc = pullStateMatrices(sys, "gram", mr);
    const GramMode gm = parseGramType(type);
    const keel::usize n = abc.a.dims().rows();
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    const bool discrete = (detail::ltiSampleTime(sys) != 0.0);

    const auto a = coerce::toDoubleArray(abc.a, mr);
    keel::Array<keel::f64> w(n * n, 0.0, mr);
    const auto gt = (gm.kind == 'c')
        ? stem::control::GramType::Controllability
        : stem::control::GramType::Observability;
    keel::Error st = keel::Error::ok();
    if (gm.kind == 'c') {
        const keel::usize m = abc.b.dims().cols();
        const auto b = coerce::toDoubleArray(abc.b, mr);
        const auto bcRef = (m > 0u) ? keel::MatRef<keel::f64>(b.as_ref(), n, m) : keel::MatRef<keel::f64>{};
        st = gm.chol
            ? stem::control::gram_cholesky(keel::MatRef<keel::f64>(a.as_ref(), n, n), bcRef, gt, discrete,
                                           keel::MutMatRef<keel::f64>(w.as_mut_ref(), n, n), mr)
            : stem::control::gram(keel::MatRef<keel::f64>(a.as_ref(), n, n), bcRef, gt, discrete,
                                  keel::MutMatRef<keel::f64>(w.as_mut_ref(), n, n), mr);
    } else {
        const keel::usize p = abc.c.dims().rows();
        const auto c = coerce::toDoubleArray(abc.c, mr);
        const auto bcRef = (p > 0u) ? keel::MatRef<keel::f64>(c.as_ref(), p, n) : keel::MatRef<keel::f64>{};
        st = gm.chol
            ? stem::control::gram_cholesky(keel::MatRef<keel::f64>(a.as_ref(), n, n), bcRef, gt, discrete,
                                           keel::MutMatRef<keel::f64>(w.as_mut_ref(), n, n), mr)
            : stem::control::gram(keel::MatRef<keel::f64>(a.as_ref(), n, n), bcRef, gt, discrete,
                                  keel::MutMatRef<keel::f64>(w.as_mut_ref(), n, n), mr);
    }
    raiseLyapError(discrete, st);
    return fromBuffer(Dims(n, n), w.as_ref(), ValueType::DOUBLE, mr);
}

void covar(const Value &sys, const Value &wv, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize total = detail::countTotalArgs(sys, wv, opts);
    argcheck::checkNargin(total, 2u, detail::isLtiModel(sys) ? 2u : 5u, "covar");

    auto abc = pullStateMatrices(sys, "covar", mr);
    const keel::usize n = abc.a.dims().rows();
    const keel::usize m = abc.b.dims().cols();
    const keel::usize p = abc.c.dims().rows();
    const bool discrete = (detail::ltiSampleTime(sys) != 0.0);

    const auto a = coerce::toDoubleArray(abc.a, mr);
    const auto b = coerce::toDoubleArray(abc.b, mr);
    const auto c = coerce::toDoubleArray(abc.c, mr);
    const auto d = coerce::toDoubleArray(abc.d, mr);

    keel::Array<keel::f64> pOut(p * p, 0.0, mr);
    keel::Array<keel::f64> qOut(n * n, 0.0, mr);

    const keel::MatRef<keel::f64> aRef = (n > 0u) ? keel::MatRef<keel::f64>(a.as_ref(), n, n) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> bRef = (n > 0u && m > 0u) ? keel::MatRef<keel::f64>(b.as_ref(), n, m) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> cRef = (p > 0u && n > 0u) ? keel::MatRef<keel::f64>(c.as_ref(), p, n) : keel::MatRef<keel::f64>{};
    const keel::MatRef<keel::f64> dRef = (p > 0u && m > 0u) ? keel::MatRef<keel::f64>(d.as_ref(), p, m) : keel::MatRef<keel::f64>{};
    const keel::MutMatRef<keel::f64> pRef = (p > 0u) ? keel::MutMatRef<keel::f64>(pOut.as_mut_ref(), p, p) : keel::MutMatRef<keel::f64>{};
    const keel::MutMatRef<keel::f64> qRef = (n > 0u) ? keel::MutMatRef<keel::f64>(qOut.as_mut_ref(), n, n) : keel::MutMatRef<keel::f64>{};

    keel::Error st = keel::Error::ok();
    if (wv.numel() == 1u) {
        const keel::f64 ws = wv.toScalar();
        if (!keel::is_finite(ws) || ws < 0.0) {
            throw Error("covar: white-noise intensity W must be positive semidefinite",
                        0, 0, "covar", "", "numkit:covar:negW");
        }
        st = stem::control::covar(aRef, bRef, cRef, dRef, ws, discrete, pRef, qRef, mr);
    } else {
        const auto w = coerce::toDoubleArray(wv, mr);
        const keel::MatRef<keel::f64> wRef = (m > 0u) ? keel::MatRef<keel::f64>(w.as_ref(), m, m) : keel::MatRef<keel::f64>{};
        if (m > 0u && !stem::control::is_psd_symmetric(wRef, mr)) {
            throw Error("covar: white-noise intensity matrix W must be symmetric positive semidefinite",
                        0, 0, "covar", "", "numkit:covar:negW");
        }
        st = stem::control::covar(aRef, bRef, cRef, dRef, wRef, discrete, pRef, qRef, mr);
    }
    raiseLyapError(discrete, st);

    if (outs.size() >= 1u) outs[0] = fromBuffer(Dims(p, p), pOut.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() >= 2u) outs[1] = fromBuffer(Dims(n, n), qOut.as_ref(), ValueType::DOUBLE, mr);
}

Value acker(const Value &av, const Value &bv, const Value &pv, keel::Allocator *mr)
{
    verifyAckerInputs(av, bv, pv);
    const keel::usize n = av.dims().rows();
    const bool wantSingle = (av.type() == ValueType::SINGLE || bv.type() == ValueType::SINGLE || pv.type() == ValueType::SINGLE);
    const bool wantComplex = (av.isComplex() || bv.isComplex());

    const Value pNorm = pv.isComplex()
        ? fromCol(coerce::toComplexArray(pv, mr).as_ref(), mr)
        : fromCol(coerce::toDoubleArray(pv, mr).as_ref(), mr);
    const Value coeffs = detail::polyFromRoots(pNorm, mr);
    const auto c = coerce::toDoubleArray(coeffs, mr);
    if (c.size() != n + 1u)
        throw Error("acker: poly(p) returned unexpected length", 0, 0, "acker", "", "numkit:acker:poly");

    if (n == 0u) {
        return Value::matrix(1u, 0u,
                             wantComplex ? ValueType::COMPLEX : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE), mr);
    }

    if (wantComplex) {
        const auto a = coerce::toComplexArray(av, mr);
        const auto b = coerce::toComplexArray(bv, mr);
        Value out = Value::matrix(1u, n, ValueType::COMPLEX, mr);
        if (!stem::control::acker_from_poly(
                keel::MatRef<keel::c64>(a.as_ref(), n, n), b.as_ref(), c.as_ref(),
                keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), n), mr).is_ok()) {
            throw Error("acker: controllability matrix is singular (system is uncontrollable)",
                        0, 0, "acker", "", "numkit:acker:singular");
        }
        return out;
    }

    const auto a = coerce::toDoubleArray(av, mr);
    const auto b = coerce::toDoubleArray(bv, mr);
    keel::Array<keel::f64> k(n, 0.0, mr);
    if (!stem::control::acker_from_poly(
            keel::MatRef<keel::f64>(a.as_ref(), n, n), b.as_ref(), c.as_ref(),
            k.as_mut_ref(), mr).is_ok()) {
        throw Error("acker: controllability matrix is singular (system is uncontrollable)",
                    0, 0, "acker", "", "numkit:acker:singular");
    }
    return fromBuffer(Dims(1u, k.size()), k.as_ref(),
                             wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

void place(const Value &a, const Value &b, const Value &p,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    verifyPlaceInputs(a, b, p);
    const keel::usize n = a.dims().rows();
    const keel::usize m = b.dims().cols();
    if (n == 0u) {
        if (outs.size() >= 1u) outs[0] = Value::matrix(m, 0u, ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(16.0, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto aArr = coerce::viewDouble(a, scratch);
    const auto bArr = coerce::viewDouble(b, scratch);
    const auto pCplx = coerce::viewComplex(p, scratch);
    Value kOut = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::f64 prec = 0.0;
    const keel::Error err = stem::control::place_mimo(
        keel::MatRef<keel::f64>(aArr, n, n),
        keel::MatRef<keel::f64>(bArr, n, m),
        pCplx,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(kOut.dataMut<keel::f64>(), m * n), m, n),
        &prec, scratch.allocator());
    if (!err.is_ok()) {
        if (err.code == keel::ErrorCode::InvalidArgument) {
            throw Error("place: pole multiplicity cannot exceed rank(B) (use acker for SISO repeated poles)",
                        0, 0, "place", "", "numkit:place:multiplicity");
        }
        throw Error("place: pole placement failed (uncontrollable system)",
                    0, 0, "place", "", "numkit:place:singular");
    }
    if (outs.size() >= 1u) outs[0] = keel::move(kOut);
    if (outs.size() >= 2u) outs[1] = Value::scalar(prec, mr);
}

} // namespace numkit::control

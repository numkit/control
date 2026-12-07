// Algebraic Riccati solvers and LQR design: care, dare, lqr, dlqr.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/vmath.h>
#include <stem/control.h>

namespace numkit::control {

namespace {

Value polesToValue(keel::ArrayRef<keel::c64> l, keel::Allocator *mr)
{
    const keel::usize n = l.size();
    if (n == 0u || keel::vmath::max_abs_imag(l.data(), n) == 0.0) {
        Value out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        if (n > 0u) keel::vmath::real(l.data(), out.doubleDataMut(), n);
        return out;
    }
    return Value::fromCol(l, mr);
}

void verifyRiccatiShapes(const Value &a, const Value &b, const Value &q,
                        const Value &r, const char *name,
                        keel::usize &n, keel::usize &m)
{
    if (a.dims().rows() != a.dims().cols())
        throw Error(keel::format("{}: A must be square", name), 0, 0, name, "", "numkit:care:A");
    n = a.dims().rows();
    m = b.dims().cols();
    if (b.dims().rows() != n)
        throw Error(keel::format("{}: B must have the same row count as A", name), 0, 0, name, "", "numkit:care:B");
    if (q.dims().rows() != n || q.dims().cols() != n)
        throw Error(keel::format("{}: Q must be n x n", name), 0, 0, name, "", "numkit:care:Q");
    if (r.dims().rows() != m || r.dims().cols() != m)
        throw Error(keel::format("{}: R must be m x m (m = columns of B)", name), 0, 0, name, "", "numkit:care:R");
}

void solveRiccati(const Value &av, const Value &bv, const Value &qv, const Value &rv,
                  bool discrete, const char *fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value r = rv.isUnset() ? Value::eye(bv.dims().cols(), ValueType::DOUBLE, mr) : rv;
    keel::usize n = 0u, m = 0u;
    verifyRiccatiShapes(av, bv, qv, r, fn, n, m);

    Value xOut = Value::matrix(n, n, ValueType::DOUBLE, mr);
    Value gOut = Value::matrix(m, n, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> poles(n, keel::c64(0.0, 0.0), scratch.allocator());

    const keel::MatRef<keel::f64> aRef(av.viewDouble(scratch), n, n);
    const keel::MatRef<keel::f64> bRef(bv.viewDouble(scratch), n, m);
    const keel::MatRef<keel::f64> qRef(qv.viewDouble(scratch), n, n);
    const keel::MatRef<keel::f64> rRef(r.viewDouble(scratch), m, m);
    const keel::MutMatRef<keel::f64> xRef(keel::MutArrayRef<keel::f64>(xOut.doubleDataMut(), n * n), n, n);
    const keel::MutMatRef<keel::f64> gRef(keel::MutArrayRef<keel::f64>(gOut.doubleDataMut(), m * n), m, n);

    const auto st = discrete
        ? stem::control::dare_with_poles(aRef, bRef, qRef, rRef, xRef, gRef, poles.as_mut_ref(), scratch.allocator())
        : stem::control::care_with_poles(aRef, bRef, qRef, rRef, xRef, gRef, poles.as_mut_ref(), scratch.allocator());

    if (!st.is_ok()) {
        if (st.code == keel::ErrorCode::Singular && st.os_error == 1)
            throw Error(keel::format("{}: R must be nonsingular", fn), 0, 0, fn, "", keel::format("numkit:{}:Rsingular", fn));
        if (st.code == keel::ErrorCode::NotConverged) {
            throw Error(keel::format("{}: {} sign iteration failed (singular embedding)",
                                     fn, discrete ? "symplectic" : "Hamiltonian"),
                        0, 0, fn, "", keel::format("numkit:{}:sign", fn));
        }
        throw Error(keel::format("{}: stable-subspace solve is singular", fn),
                    0, 0, fn, "", keel::format("numkit:{}:subspace", fn));
    }

    Value lOut = polesToValue(poles.as_ref(), mr);
    if (outs.size() >= 1u) outs[0] = keel::move(xOut);
    if (outs.size() >= 2u) outs[1] = keel::move(lOut);
    if (outs.size() >= 3u) outs[2] = keel::move(gOut);
}

void solveLqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR,
              const Value &rOrN, const Value &nOpt, bool discrete, const char *fn,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize total = 0u;
    if (!nOpt.isUnset()) total = 5u;
    else if (!rOrN.isUnset()) total = 4u;
    else if (!qOrR.isUnset()) total = 3u;
    else if (!bOrQ.isUnset()) total = 2u;
    else if (!aOrSys.isUnset()) total = 1u;

    Value a, b, q, r;
    if (!aOrSys.isUnset() && detail::isLtiModel(aOrSys)) {
        argcheck::checkNargin(total, 3u, 4u, fn);
        auto [aMat, bMat, cMat, dMat] = ssdata<4>(aOrSys, {}, mr);
        (void)cMat;
        (void)dMat;
        a = keel::move(aMat);
        b = keel::move(bMat);
        q = bOrQ;
        r = qOrR;
    } else {
        argcheck::checkNargin(total, 4u, 5u, fn);
        a = aOrSys;
        b = bOrQ;
        q = qOrR;
        r = rOrN;
    }

    auto [x, l, g] = discrete ? dare<3>(a, b, q, r, {}, mr) : care<3>(a, b, q, r, {}, mr);
    if (outs.size() >= 1u) outs[0] = keel::move(g);
    if (outs.size() >= 2u) outs[1] = keel::move(x);
    if (outs.size() >= 3u) outs[2] = keel::move(l);
}

} // namespace

void care(const Value &a, const Value &b, const Value &q, const Value &r,
          keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(a, b, q, r, opts), 3u, "care");
    solveRiccati(a, b, q, r, /*discrete=*/false, "care", outs, mr);
}

void dare(const Value &a, const Value &b, const Value &q, const Value &r,
          keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(a, b, q, r, opts), 3u, "dare");
    solveRiccati(a, b, q, r, /*discrete=*/true, "dare", outs, mr);
}

void lqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR, const Value &rOrN,
         const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    solveLqr(aOrSys, bOrQ, qOrR, rOrN, nOpt, /*discrete=*/false, "lqr", outs, mr);
}

void dlqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR, const Value &rOrN,
          const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    solveLqr(aOrSys, bOrQ, qOrR, rOrN, nOpt, /*discrete=*/true, "dlqr", outs, mr);
}

} // namespace numkit::control

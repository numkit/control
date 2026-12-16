// Continuous and discrete Lyapunov solvers: lyap, dlyap.

#include "control_internal.hpp"

#include <keel/complex.h>
#include <stem/control.h>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

void verifyLyapInputs(const Value &a, const Value &q, keel::StringRef name)
{
    detail::requireCoercibleMatrix(a, name, "A", 1);
    detail::requireCoercibleMatrix(q, name, "Q", 2);
    if (a.dims().rows() != a.dims().cols()) {
        throw Error(keel::format("{}: A must be square", name),
                    0, 0, name, "", keel::format("numkit:{}:A", name));
    }
    if (q.dims().rows() != a.dims().rows() || q.dims().cols() != a.dims().cols()) {
        throw Error(keel::format("{}: Q must match A in shape", name),
                    0, 0, name, "", keel::format("numkit:{}:Q", name));
    }
}

void verifySylvesterInputs(const Value &a, const Value &b, const Value &c, keel::StringRef name)
{
    detail::requireCoercibleMatrix(a, name, "A", 1);
    detail::requireCoercibleMatrix(b, name, "B", 2);
    detail::requireCoercibleMatrix(c, name, "C", 3);
    if (a.dims().rows() != a.dims().cols()) {
        throw Error(keel::format("{}: A must be square", name),
                    0, 0, name, "", keel::format("numkit:{}:A", name));
    }
    if (b.dims().rows() != b.dims().cols()) {
        throw Error(keel::format("{}: B must be square", name),
                    0, 0, name, "", keel::format("numkit:{}:B", name));
    }
    if (c.dims().rows() != a.dims().rows() || c.dims().cols() != b.dims().cols()) {
        throw Error(keel::format("{}: C must match rows(A) x cols(B)", name),
                    0, 0, name, "", keel::format("numkit:{}:C", name));
    }
}

void raiseLyapStatus(keel::Error err, keel::StringRef fn)
{
    if (!err.is_ok()) {
        throw Error(keel::format("{}: the Lyapunov equation is singular (check that A is stable / the equation is solvable)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:singular", fn));
    }
}

Value solveSylvester(const Value &av, const Value &bv, const Value &cv, bool discrete,
                     keel::StringRef fn, keel::Allocator *mr)
{
    verifySylvesterInputs(av, bv, cv, fn);
    const keel::usize m = av.dims().rows();
    const keel::usize n = bv.dims().rows();
    const bool isCplx = av.isComplex() || bv.isComplex() || cv.isComplex();
    if (m == 0u || n == 0u)
        return Value::matrix(m, n, isCplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);

    if (isCplx) {
        const auto a = coerce::toComplexArray(av, mr);
        const auto b = coerce::toComplexArray(bv, mr);
        const auto c = coerce::toComplexArray(cv, mr);
        Value out = Value::matrix(m, n, ValueType::COMPLEX, mr);
        const keel::MatRef<keel::c64> aRef(a.as_ref(), m, m);
        const keel::MatRef<keel::c64> bRef(b.as_ref(), n, n);
        const keel::MatRef<keel::c64> cRef(c.as_ref(), m, n);
        const keel::MutMatRef<keel::c64> xRef(
            keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), m * n), m, n);
        raiseLyapStatus(discrete ? stem::control::dlyap_sylvester(aRef, bRef, cRef, xRef, mr)
                                 : stem::control::lyap_sylvester(aRef, bRef, cRef, xRef, mr),
                        fn);
        return out;
    }

    const auto a = coerce::toDoubleArray(av, mr);
    const auto b = coerce::toDoubleArray(bv, mr);
    const auto c = coerce::toDoubleArray(cv, mr);
    Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    const keel::MatRef<keel::f64> aRef(a.as_ref(), m, m);
    const keel::MatRef<keel::f64> bRef(b.as_ref(), n, n);
    const keel::MatRef<keel::f64> cRef(c.as_ref(), m, n);
    const keel::MutMatRef<keel::f64> xRef(
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), m * n), m, n);
    raiseLyapStatus(discrete ? stem::control::dlyap_sylvester(aRef, bRef, cRef, xRef, mr)
                             : stem::control::lyap_sylvester(aRef, bRef, cRef, xRef, mr),
                    fn);
    return out;
}

Value solveLyapunov(const Value &av, const Value &qv, keel::ArrayRef<Value> opts,
                    bool discrete, keel::StringRef fn, keel::Allocator *mr)
{
    if (!opts.empty() && !opts[0].isUnset())
        return solveSylvester(av, qv, opts[0], discrete, fn, mr);
    verifyLyapInputs(av, qv, fn);
    const keel::usize n = av.dims().rows();
    const bool isCplx = av.isComplex() || qv.isComplex();
    if (n == 0u)
        return Value::matrix(0u, 0u, isCplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);

    if (isCplx) {
        const auto a = coerce::toComplexArray(av, mr);
        const auto q = coerce::toComplexArray(qv, mr);
        Value out = Value::matrix(n, n, ValueType::COMPLEX, mr);
        const keel::MatRef<keel::c64> aRef(a.as_ref(), n, n);
        const keel::MatRef<keel::c64> qRef(q.as_ref(), n, n);
        const keel::MutMatRef<keel::c64> xRef(
            keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), n * n), n, n);
        raiseLyapStatus(discrete ? stem::control::dlyap(aRef, qRef, xRef, mr)
                                 : stem::control::lyap(aRef, qRef, xRef, mr),
                        fn);
        return out;
    }

    const auto a = coerce::toDoubleArray(av, mr);
    const auto q = coerce::toDoubleArray(qv, mr);
    Value out = Value::matrix(n, n, ValueType::DOUBLE, mr);
    const keel::MatRef<keel::f64> aRef(a.as_ref(), n, n);
    const keel::MatRef<keel::f64> qRef(q.as_ref(), n, n);
    const keel::MutMatRef<keel::f64> xRef(
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n * n), n, n);
    raiseLyapStatus(discrete ? stem::control::dlyap(aRef, qRef, xRef, mr)
                             : stem::control::lyap(aRef, qRef, xRef, mr),
                    fn);
    return out;
}

} // namespace

Value lyap(const Value &a, const Value &q, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(a, q, opts), 2u, 4u, "lyap");
    return solveLyapunov(a, q, opts, /*discrete=*/false, "lyap", mr);
}

Value dlyap(const Value &a, const Value &q, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(a, q, opts), 2u, 4u, "dlyap");
    return solveLyapunov(a, q, opts, /*discrete=*/true, "dlyap", mr);
}

} // namespace numkit::control

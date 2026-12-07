// Continuous and discrete Lyapunov solvers: lyap, dlyap.

#include "control_internal.hpp"

#include <keel/complex.h>
#include <stem/control.h>

namespace numkit::control {

namespace {

void verifyLyapInputs(const Value &a, const Value &q, const char *name)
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

void raiseLyapStatus(keel::Error err, const char *fn)
{
    if (!err.is_ok()) {
        throw Error(keel::format("{}: the Lyapunov equation is singular (check that A is stable / the equation is solvable)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:singular", fn));
    }
}

Value solveLyapunov(const Value &av, const Value &qv, bool discrete, const char *fn, keel::Allocator *mr)
{
    verifyLyapInputs(av, qv, fn);
    const keel::usize n = av.dims().rows();
    const bool isCplx = av.isComplex() || qv.isComplex();
    if (n == 0u)
        return Value::matrix(0u, 0u, isCplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);

    if (isCplx) {
        const auto a = av.toComplexArray(mr);
        const auto q = qv.toComplexArray(mr);
        Value out = Value::matrix(n, n, ValueType::COMPLEX, mr);
        const keel::MatRef<keel::c64> aRef(a.as_ref(), n, n);
        const keel::MatRef<keel::c64> qRef(q.as_ref(), n, n);
        const keel::MutMatRef<keel::c64> xRef(
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), n * n), n, n);
        raiseLyapStatus(discrete ? stem::control::dlyap(aRef, qRef, xRef, mr)
                                 : stem::control::lyap(aRef, qRef, xRef, mr),
                        fn);
        return out;
    }

    const auto a = av.toDoubleArray(mr);
    const auto q = qv.toDoubleArray(mr);
    Value out = Value::matrix(n, n, ValueType::DOUBLE, mr);
    const keel::MatRef<keel::f64> aRef(a.as_ref(), n, n);
    const keel::MatRef<keel::f64> qRef(q.as_ref(), n, n);
    const keel::MutMatRef<keel::f64> xRef(
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n * n), n, n);
    raiseLyapStatus(discrete ? stem::control::dlyap(aRef, qRef, xRef, mr)
                             : stem::control::lyap(aRef, qRef, xRef, mr),
                    fn);
    return out;
}

} // namespace

Value lyap(const Value &a, const Value &q, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(a, q, opts), 2u, 4u, "lyap");
    return solveLyapunov(a, q, /*discrete=*/false, "lyap", mr);
}

Value dlyap(const Value &a, const Value &q, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(a, q, opts), 2u, 4u, "dlyap");
    return solveLyapunov(a, q, /*discrete=*/true, "dlyap", mr);
}

} // namespace numkit::control

// toolboxes/control/src/riccati/riccati.cpp
//
// Algebraic Riccati solvers (care / dare), delegated to stem::control.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/algo.h>
#include <stem/control.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/control/riccati/riccati.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/argcheck.hpp>


namespace numkit::control {

namespace {

Value polesToValue(keel::ArrayRef<keel::c64> l, keel::Allocator *mr) {
    const keel::usize n = l.size();
    if (n == 0 || keel::vmath::max_abs_imag(l.data(), n) == 0.0) {
        Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        if (n > 0) keel::vmath::real(l.data(), out.doubleDataMut(), n);
        return out;
    }
    return Value::fromCol(l, mr);
}

void riccati_argcheck(const Value &A, const Value &B, const Value &Q,
                      const Value &R, const char *name,
                      keel::usize &n, keel::usize &m) {
    if (A.dims().rows() != A.dims().cols())
        throw Error(keel::format("{}: A must be square", name),
                    0, 0, name, "", "numkit:care:A");
    n = A.dims().rows();
    m = B.dims().cols();
    if (B.dims().rows() != n)
        throw Error(keel::format("{}: B must have the same row count as A", name),
                    0, 0, name, "", "numkit:care:B");
    if (Q.dims().rows() != n || Q.dims().cols() != n)
        throw Error(keel::format("{}: Q must be n×n", name),
                    0, 0, name, "", "numkit:care:Q");
    if (R.dims().rows() != m || R.dims().cols() != m)
        throw Error(keel::format("{}: R must be m×m (m = columns of B)", name),
                    0, 0, name, "", "numkit:care:R");
}

} // anonymous

RiccatiResult care(const Value &Av, const Value &Bv, const Value &Qv,
                   const Value &Rv, keel::Allocator *mr)
{
    keel::usize n = 0, m = 0;
    riccati_argcheck(Av, Bv, Qv, Rv, "care", n, m);

    RiccatiResult out;
    out.X = Value::matrix(n, n, ValueType::DOUBLE, mr);
    out.G = Value::matrix(m, n, ValueType::DOUBLE, mr);

    auto scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> poles(n, keel::c64(0.0, 0.0), scratch.allocator());
    const auto st = stem::control::care_with_poles(
        keel::MatRef<keel::f64>(Av.viewDouble(scratch), n, n),
        keel::MatRef<keel::f64>(Bv.viewDouble(scratch), n, m),
        keel::MatRef<keel::f64>(Qv.viewDouble(scratch), n, n),
        keel::MatRef<keel::f64>(Rv.viewDouble(scratch), m, m),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.X.doubleDataMut(), n * n), n, n),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.G.doubleDataMut(), m * n), m, n),
        poles.as_mut_ref(),
        scratch.allocator());
    if (!st.is_ok()) {
        if (st.code == keel::ErrorCode::Singular && st.os_error == 1)
            throw Error("care: R must be nonsingular", 0, 0, "care", "", "numkit:care:Rsingular");
        if (st.code == keel::ErrorCode::NotConverged)
            throw Error("care: Hamiltonian sign iteration failed (singular embedding)",
                        0, 0, "care", "", "numkit:care:sign");
        throw Error("care: stable-subspace solve is singular",
                    0, 0, "care", "", "numkit:care:subspace");
    }
    out.L = polesToValue(poles.as_ref(), mr);
    return out;
}

RiccatiResult dare(const Value &Av, const Value &Bv, const Value &Qv,
                   const Value &Rv, keel::Allocator *mr)
{
    keel::usize n = 0, m = 0;
    riccati_argcheck(Av, Bv, Qv, Rv, "dare", n, m);

    RiccatiResult out;
    out.X = Value::matrix(n, n, ValueType::DOUBLE, mr);
    out.G = Value::matrix(m, n, ValueType::DOUBLE, mr);

    auto scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> poles(n, keel::c64(0.0, 0.0), scratch.allocator());
    const auto st = stem::control::dare_with_poles(
        keel::MatRef<keel::f64>(Av.viewDouble(scratch), n, n),
        keel::MatRef<keel::f64>(Bv.viewDouble(scratch), n, m),
        keel::MatRef<keel::f64>(Qv.viewDouble(scratch), n, n),
        keel::MatRef<keel::f64>(Rv.viewDouble(scratch), m, m),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.X.doubleDataMut(), n * n), n, n),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.G.doubleDataMut(), m * n), m, n),
        poles.as_mut_ref(),
        scratch.allocator());
    if (!st.is_ok()) {
        if (st.code == keel::ErrorCode::Singular && st.os_error == 1)
            throw Error("dare: R must be nonsingular", 0, 0, "dare", "", "numkit:dare:Rsingular");
        if (st.code == keel::ErrorCode::NotConverged)
            throw Error("dare: symplectic sign iteration failed (singular embedding)",
                        0, 0, "dare", "", "numkit:dare:sign");
        throw Error("dare: stable-subspace solve is singular",
                    0, 0, "dare", "", "numkit:dare:subspace");
    }
    out.L = polesToValue(poles.as_ref(), mr);
    return out;
}

} // namespace numkit::control

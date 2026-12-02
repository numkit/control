// toolboxes/control/src/internal/numerics.cpp
//
// Shared numerical kernels delegated to stem::control — see internal/numerics.hpp.

#include <keel/core.h>
#include <stem/control.h>
#include <keel/linalg.h>
#include <numkit/control/internal/numerics.hpp>

namespace numkit::control::internal {

bool solveInPlace(Mat &A, Mat &B, keel::usize n, keel::usize nrhs)
{
    if (n == 0) return true;
    if (A.size() < n * n || B.size() < n * nrhs) return false;
    keel::Array<keel::i32> piv(n, 0);
    keel::MutMatRef<keel::f64> aRef(A.as_mut_ref(), n, n);
    if (!keel::linalg::lu_factor(aRef, piv.as_mut_ref()).is_ok()) return false;
    if (nrhs == 0) return true;
    keel::MutMatRef<keel::f64> bRef(B.as_mut_ref(), n, nrhs);
    return keel::linalg::lu_solve(aRef.as_ref(), piv.as_ref(), bRef).is_ok();
}

bool solveInPlace(CMat &A, CMat &B, keel::usize n, keel::usize nrhs)
{
    if (n == 0) return true;
    if (A.size() < n * n || B.size() < n * nrhs) return false;
    keel::Array<keel::i32> piv(n, 0);
    keel::MutMatRef<keel::c64> aRef(A.as_mut_ref(), n, n);
    if (!keel::linalg::lu_factor(aRef, piv.as_mut_ref()).is_ok()) return false;
    if (nrhs == 0) return true;
    keel::MutMatRef<keel::c64> bRef(B.as_mut_ref(), n, nrhs);
    return keel::linalg::lu_solve(aRef.as_ref(), piv.as_ref(), bRef).is_ok();
}

Mat matmulSq(const Mat &A, const Mat &B, keel::usize n)
{
    Mat C(n * n, 0.0);
    if (n == 0) return C;
    (void)keel::linalg::matmul(
        keel::MatRef<keel::f64>(A.as_ref(), n, n),
        keel::MatRef<keel::f64>(B.as_ref(), n, n),
        keel::MutMatRef<keel::f64>(C.as_mut_ref(), n, n));
    return C;
}

CMat matmulSq(const CMat &A, const CMat &B, keel::usize n)
{
    CMat C(n * n, keel::c64(0.0, 0.0));
    if (n == 0) return C;
    (void)keel::linalg::matmul(
        keel::MatRef<keel::c64>(A.as_ref(), n, n),
        keel::MatRef<keel::c64>(B.as_ref(), n, n),
        keel::MutMatRef<keel::c64>(C.as_mut_ref(), n, n));
    return C;
}

Mat expm(const Mat &Ain, keel::usize n)
{
    if (n == 0) return Mat{};
    Mat X(n * n, 0.0);
    (void)keel::linalg::expm(
        keel::MatRef<keel::f64>(Ain.as_ref(), n, n),
        keel::MutMatRef<keel::f64>(X.as_mut_ref(), n, n));
    return X;
}

Vec charPoly(const Mat &A, keel::usize n)
{
    if (n == 0) {
        Vec coeff(1, 1.0);
        return coeff;
    }
    Vec coeff(n + 1, 0.0);
    (void)stem::control::char_poly(keel::MatRef<keel::f64>(A.as_ref(), n, n), coeff.as_mut_ref());
    return coeff;
}

} // namespace numkit::control::internal

// Inter-form conversions (tf <-> zpk <-> ss) and minimal realization (minreal).

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <stem/control.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

void checkTf2zp(const Value &num, const Value &den,
                keel::Array<keel::f64> &numOut, keel::Array<keel::f64> &denOut,
                keel::Allocator *mr)
{
    const auto nr = coerce::toDoubleArray(num, mr);
    const auto dr = coerce::toDoubleArray(den, mr);
    const auto ns = stem::control::poly_strip_leading(nr.as_ref());
    const auto ds = stem::control::poly_strip_leading(dr.as_ref());
    numOut = keel::Array<keel::f64>(ns, mr);
    denOut = keel::Array<keel::f64>(ds, mr);
    if (denOut.empty() || denOut[0] == 0.0)
        throw Error("tf2zp: denominator must have a nonzero leading coefficient",
                    0, 0, "tf2zp", "", "numkit:tf2zp:den");
}

void checkTf2ss(const Value &num, const Value &den,
                keel::Array<keel::f64> &numOut, keel::Array<keel::f64> &denOut,
                keel::Allocator *mr)
{
    const auto dr = coerce::toDoubleArray(den, mr);
    const auto ds = stem::control::poly_strip_leading(dr.as_ref());
    denOut = keel::Array<keel::f64>(ds, mr);
    if (denOut.empty() || denOut[0] == 0.0)
        throw Error("tf2ss: invalid denominator", 0, 0, "tf2ss", "", "numkit:tf2ss:den");
    numOut = coerce::toDoubleArray(num, mr);
    if (numOut.size() > denOut.size())
        throw Error("tf2ss: numerator longer than denominator (improper system)",
                    0, 0, "tf2ss", "", "numkit:tf2ss:improper");
}

void checkSs2tf(const Value &a, const Value &b, const Value &c, keel::i32 iu)
{
    const keel::usize n = a.dims().rows();
    if (a.dims().cols() != n)
        throw Error("ss2tf: A must be square", 0, 0, "ss2tf", "", "numkit:ss2tf:A");
    const keel::usize nin = (b.dims().cols() == 0u) ? 1u : b.dims().cols();
    if (iu < 1 || keel::as<keel::usize>(iu) > nin)
        throw Error("ss2tf: iu out of range", 0, 0, "ss2tf", "", "numkit:ss2tf:iu");
    if (c.dims().rows() != 1u)
        throw Error("ss2tf: only single-output systems supported (got C with rows != 1)",
                    0, 0, "ss2tf", "", "numkit:ss2tf:miso");
}

keel::Pair<Value, Value>
cancelTf(const Value &numV, const Value &denV, keel::f64 tol, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto numR = coerce::toDoubleArray(numV, scratch.allocator());
    const auto denR = coerce::toDoubleArray(denV, scratch.allocator());
    const auto res = stem::control::minreal_tf(numR.as_ref(), denR.as_ref(), tol, scratch.allocator());
    if (!res.is_ok())
        throw Error("minreal: denominator is identically zero",
                    0, 0, "minreal", "", "numkit:minreal:den");
    return {fromRow(res->num.as_ref(), mr), fromRow(res->den.as_ref(), mr)};
}

keel::f64 parseMinrealInputs(const Value &sys, const Value &tolVal, keel::ArrayRef<Value> opts)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, tolVal, opts), 1u, 5u, "minreal");
    keel::f64 tol = 0.0;
    if (!tolVal.isUnset() && !tolVal.isEmpty()) {
        const ValueType t = tolVal.type();
        const bool numericScalar = tolVal.isScalar()
            && (t == ValueType::DOUBLE || t == ValueType::SINGLE
                || t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE || isIntegerType(t));
        if (!numericScalar)
            throw Error(keel::format("minreal: input 2 (tol) must be a numeric scalar tolerance (got a {} {} array).",
                                     tolVal.dims().toString(), mtypeName(t)),
                        0, 0, "minreal", "", "numkit:minreal:tol");
        tol = tolVal.toComplexScalar().real();
    }
    const keel::StringRef k = detail::ltiKindOf(sys);
    if (k != "tf" && k != "zpk" && k != "ss")
        throw Error("minreal: expected an LTI model (tf / zpk / ss)",
                    0, 0, "minreal", "", "numkit:minreal:kind");
    if (k == "ss") {
        const Value &s = detail::ltiStruct(sys);
        const Value &bv = structs::field(s, "B");
        const Value &cv = structs::field(s, "C");
        if (cv.dims().rows() != 1u || bv.dims().cols() != 1u)
            throw Error("minreal: only SISO state-space is supported",
                        0, 0, "minreal", "", "numkit:minreal:mimo");
    }
    return tol;
}

} // namespace

void tf2zp(const Value &num, const Value &den,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::Array<keel::f64> numV, denV;
    checkTf2zp(num, den, numV, denV, mr);

    const keel::f64 k = numV.empty() ? 0.0 : numV[0] / denV[0];
    Value zRoots = detail::polyRoots(num, mr);
    Value pRoots = detail::polyRoots(den, mr);

    if (outs.size() >= 1u) outs[0] = keel::move(zRoots);
    if (outs.size() >= 2u) outs[1] = keel::move(pRoots);
    if (outs.size() >= 3u) outs[2] = Value::scalar(k, mr);
}

void zp2tf(const Value &z, const Value &p, const Value &k,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value den = detail::polyFromRoots(p, mr);
    Value num = detail::polyFromRoots(z, mr);

    if (num.numel() == 0u) {
        num = Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
        num.dataMut<keel::f64>()[0] = 1.0;
    }
    if (den.numel() == 0u) {
        den = Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
        den.dataMut<keel::f64>()[0] = 1.0;
    }

    const keel::f64 kVal = k.toScalar();
    num = numkit::coerce::scaleRealOrComplexRow(num, kVal, mr);

    if (outs.size() >= 1u) outs[0] = keel::move(num);
    if (outs.size() >= 2u) outs[1] = keel::move(den);
}

void tf2ss(const Value &num, const Value &den,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::Array<keel::f64> numV, denV;
    checkTf2ss(num, den, numV, denV, mr);

    auto resOpt = stem::control::tf2ss(numV.as_ref(), denV.as_ref(), mr);
    const stem::control::StateSpace res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::control::StateSpace(mr);
    if (outs.size() >= 1u) outs[0] = Value::fromMdRef(keel::MatRef<keel::f64>(res.a.as_ref(), res.n, res.n), mr);
    if (outs.size() >= 2u) outs[1] = Value::fromMdRef(keel::MatRef<keel::f64>(res.b.as_ref(), res.n, 1u), mr);
    if (outs.size() >= 3u) outs[2] = Value::fromMdRef(keel::MatRef<keel::f64>(res.c.as_ref(), 1u, res.n), mr);
    if (outs.size() >= 4u) outs[3] = Value::scalar(res.d, mr);
}

void ss2tf(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iuVal,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 iu = 1;
    if (!iuVal.isUnset() && !iuVal.isEmpty()) {
        const keel::f64 rawIu = argcheck::expectedReal(iuVal, 5, "iu", "ss2tf");
        iu = argcheck::expectedPositiveInteger(rawIu, 5, "iu", "ss2tf");
    }
    checkSs2tf(a, b, c, iu);

    const keel::usize n = a.dims().rows();
    const keel::usize nin = (b.dims().cols() == 0u) ? 1u : b.dims().cols();
    const keel::usize inIdx = keel::as<keel::usize>(iu - 1);

    keel::f64 dScalar = 0.0;
    if (d.numel() > 0u) {
        const keel::usize dRows = (d.dims().rows() == 0u) ? 1u : d.dims().rows();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto dRef = coerce::viewDouble(d, scratch);
        const keel::usize idx = inIdx * dRows;
        dScalar = (idx < dRef.size()) ? dRef[idx] : dRef[0];
    }

    if (n == 0u) {
        const keel::f64 num1[1] = {dScalar};
        const keel::f64 den1[1] = {1.0};
        if (outs.size() >= 1u) outs[0] = fromRow(keel::ArrayRef<keel::f64>(num1, 1u), mr);
        if (outs.size() >= 2u) outs[1] = fromRow(keel::ArrayRef<keel::f64>(den1, 1u), mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const auto av = coerce::viewDouble(a, scratch);
    const auto bv = (b.dims().cols() == nin) ? coerce::viewDouble(b, scratch) : keel::ArrayRef<keel::f64>{};
    const auto cv = coerce::viewDouble(c, scratch);

    keel::Array<keel::f64> bBuf(n * nin, 0.0, sa);
    if (!bv.empty())
        keel::copy_n(bv.data(), keel::min(bv.size(), n * nin), bBuf.data());

    auto resOpt = stem::control::ss2tf(
        keel::MatRef<keel::f64>(av, n, n),
        keel::MatRef<keel::f64>(bBuf.as_ref(), n, nin),
        cv, dScalar, inIdx, sa);
    const stem::control::TransferFunction res =
        resOpt.is_ok() ? keel::move(*resOpt) : stem::control::TransferFunction(sa);
    if (outs.size() >= 1u) outs[0] = fromRow(res.num.as_ref(), mr);
    if (outs.size() >= 2u) outs[1] = fromRow(res.den.as_ref(), mr);
}

Value minreal(const Value &sys, const Value &tolVal,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::f64 tol = parseMinrealInputs(sys, tolVal, opts);
    const Value &d = detail::ltiStruct(sys);
    const keel::StringRef kind = detail::ltiKindOf(sys);
    if (kind == "tf") {
        auto [n2, d2] = cancelTf(structs::field(d, "num"), structs::field(d, "den"), tol, mr);
        Value s = detail::taggedLtiStruct("tf", detail::ltiSampleTime(sys), mr);
        structs::fieldMut(s, "num") = keel::move(n2);
        structs::fieldMut(s, "den") = keel::move(d2);
        return detail::wrapLtiObject("tf", keel::move(s), mr);
    }
    if (kind == "zpk") {
        auto [num, den] = zp2tf<2>(structs::field(d, "z"), structs::field(d, "p"), structs::field(d, "k"), mr);
        auto [n2, d2] = cancelTf(num, den, tol, mr);
        Value s = detail::taggedLtiStruct("tf", detail::ltiSampleTime(sys), mr);
        structs::fieldMut(s, "num") = keel::move(n2);
        structs::fieldMut(s, "den") = keel::move(d2);
        return detail::wrapLtiObject("tf", keel::move(s), mr);
    }
    auto [num, den] = ss2tf<2>(structs::field(d, "A"), structs::field(d, "B"), structs::field(d, "C"), structs::field(d, "D"), Value(), mr);
    auto [n2, d2] = cancelTf(num, den, tol, mr);
    auto [ar, br, cr, dr] = tf2ss<4>(n2, d2, mr);
    Value s = detail::taggedLtiStruct("ss", detail::ltiSampleTime(sys), mr);
    structs::fieldMut(s, "A") = keel::move(ar);
    structs::fieldMut(s, "B") = keel::move(br);
    structs::fieldMut(s, "C") = keel::move(cr);
    structs::fieldMut(s, "D") = keel::move(dr);
    return detail::wrapLtiObject("ss", keel::move(s), mr);
}

} // namespace numkit::control

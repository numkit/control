// Shared internal LTI conversion, normalization, and validation helpers.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/math.h>
#include <stem/control.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control::detail {

namespace {

const Value &unwrapCell1x1(const Value &v) noexcept
{
    if (v.isCell() && v.numel() == 1u)
        return numkit::cells::at(v, 0u);
    return v;
}

stem::control::StateSpace sisoTfToSs(const Value &tfStruct, const Value &numElem,
                                     const Value &denElem, keel::StringRef fn,
                                     keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto [nv, dv] = tfChannelNumDenPositive(tfStruct, numElem, denElem, scratch.allocator());
    validateNonZeroDen(dv.as_ref(), fn);
    auto res = stem::control::tf2ss(nv.as_ref(), dv.as_ref(), mr);
    if (!res.is_ok()) {
        throw Error(keel::format("{}: tf2ss failed for channel transfer function", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tf2ss", fn));
    }
    return stem::control::StateSpace(res->n, keel::move(res->a), keel::move(res->b),
                                     keel::move(res->c), res->d);
}

MimoSsValues packMimoSsFromBlocks(keel::usize ny, keel::usize nu,
                                  keel::ArrayRef<stem::control::StateSpace> blocks,
                                  keel::f64 ts, keel::StringRef fn, keel::Allocator *mr)
{
    auto ssRes = stem::control::mimo_ss_from_siso_blocks(ny, nu, blocks, mr);
    if (!ssRes.is_ok()) {
        throw Error(keel::format("{}: failed to construct MIMO state-space realization", fn),
                    0, 0, fn, "", keel::format("numkit:{}:mimoSs", fn));
    }
    return {ssRes->n, ssRes->ny, ssRes->nu, ts,
            keel::move(ssRes->a), keel::move(ssRes->b),
            keel::move(ssRes->c), keel::move(ssRes->d)};
}

} // namespace

bool isDelayVarTf(const Value &tfStruct) noexcept
{
    if (!numkit::structs::hasField(tfStruct, "variable"))
        return false;
    const Value &vf = numkit::structs::field(tfStruct, "variable");
    if (!vf.isText())
        return false;
    const keel::StringRef vs = vf.asStringRef();
    return vs == "z^-1" || vs == "q^-1";
}

keel::f64 validateSampleTime(const Value &tsVal, keel::StringRef fn, keel::f64 fallback)
{
    if (tsVal.isUnset() || tsVal.isEmpty())
        return fallback;
    if (!tsVal.isScalar() || !tsVal.isNumeric() || tsVal.isComplex()) {
        throw Error(keel::format("{}: sample time Ts must be a real scalar", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidTs", fn));
    }
    const keel::f64 ts = tsVal.toScalar();
    if (!keel::is_finite(ts) || (ts < 0.0 && ts != -1.0)) {
        throw Error(keel::format("{}: sample time Ts must be >= 0 or -1 (unspecified)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidTs", fn));
    }
    return ts;
}

void validateNonZeroDen(keel::ArrayRef<keel::f64> den, keel::StringRef fn)
{
    const auto stripped = stem::control::poly_strip_leading(den);
    if (stripped.empty() || (stripped.size() == 1u && stripped[0] == 0.0)) {
        throw Error(keel::format("{}: denominator polynomial must not be identically zero", fn),
                    0, 0, fn, "", keel::format("numkit:{}:zeroDenominator", fn));
    }
}

LtiIoDims ltiIoDims(const Value &sys)
{
    if (!isLtiModel(sys))
        return {};
    const Value &d = ltiStruct(sys);
    const keel::StringRef kind = ltiKindOf(sys);
    if (kind == "tf" && numkit::structs::hasField(d, "num")) {
        const Value &num = numkit::structs::field(d, "num");
        if (num.isCell())
            return {num.dims().rows(), num.dims().cols()};
        if (num.isEmpty() && numkit::structs::hasField(d, "den") && numkit::structs::field(d, "den").isEmpty())
            return {0u, 0u};
        return {1u, 1u};
    }
    if (kind == "zpk" && numkit::structs::hasField(d, "z")) {
        const Value &z = numkit::structs::field(d, "z");
        if (z.isCell())
            return {z.dims().rows(), z.dims().cols()};
        if (numkit::structs::hasField(d, "k")) {
            const Value &k = numkit::structs::field(d, "k");
            if (k.numel() > 1u)
                return {k.dims().rows(), k.dims().cols()};
        }
        return {1u, 1u};
    }
    if (kind == "ss" && numkit::structs::hasField(d, "D")) {
        const Value &bv = numkit::structs::field(d, "B");
        const Value &cv = numkit::structs::field(d, "C");
        const Value &dv = numkit::structs::field(d, "D");
        const keel::usize ny = (cv.dims().rows() > 0u) ? cv.dims().rows() : dv.dims().rows();
        const keel::usize nu = (bv.dims().cols() > 0u) ? bv.dims().cols() : dv.dims().cols();
        return {ny, nu};
    }
    if (kind == "frd" && numkit::structs::hasField(d, "resp")) {
        const Value &rv = numkit::structs::field(d, "resp");
        if (rv.dims().ndims() >= 3u)
            return {rv.dims().rows(), rv.dims().cols()};
        if (rv.dims().rows() > 1u && rv.dims().cols() > 1u)
            return {rv.dims().rows(), rv.dims().cols()};
        return {1u, 1u};
    }
    return {};
}

keel::Pair<keel::Array<keel::f64>, keel::Array<keel::f64>>
tfChannelNumDenPositive(const Value &tfStruct, const Value &numElem,
                        const Value &denElem, keel::Allocator *mr)
{
    keel::Array<keel::f64> numArr = numkit::coerce::toDoubleArray(numElem, mr);
    keel::Array<keel::f64> denArr = numkit::coerce::toDoubleArray(denElem, mr);
    if (!isDelayVarTf(tfStruct) || numArr.size() == denArr.size())
        return {keel::move(numArr), keel::move(denArr)};

    const keel::usize len = keel::max(numArr.size(), denArr.size());
    keel::Array<keel::f64> nOut(len, 0.0, mr);
    keel::Array<keel::f64> dOut(len, 0.0, mr);
    if (!numArr.empty())
        keel::copy_n(numArr.data(), numArr.size(), nOut.data());
    if (!denArr.empty())
        keel::copy_n(denArr.data(), denArr.size(), dOut.data());
    return {keel::move(nOut), keel::move(dOut)};
}

SisoSsData extractSisoSs(const Value &sys, keel::StringRef fn, keel::Allocator *mr)
{
    if (!isLtiModel(sys)) {
        throw Error(keel::format("{}: input 1 (sys) must be an LTI model (tf/zpk/ss)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:kind", fn));
    }
    const Value &d = ltiStruct(sys);
    const keel::StringRef k = ltiKindOf(sys);
    Value av, bv, cv, dv;
    if (k == "ss") {
        av = numkit::structs::field(d, "A");
        bv = numkit::structs::field(d, "B");
        cv = numkit::structs::field(d, "C");
        dv = numkit::structs::field(d, "D");
    } else if (k == "tf") {
        const Value &numRaw = unwrapCell1x1(numkit::structs::field(d, "num"));
        const Value &denRaw = unwrapCell1x1(numkit::structs::field(d, "den"));
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto [na, da] = tfChannelNumDenPositive(d, numRaw, denRaw, scratch.allocator());
        validateNonZeroDen(da.as_ref(), fn);
        auto [aOut, bOut, cOut, dOut] = tf2ss<4>(
            fromRow(na.as_ref(), scratch.allocator()),
            fromRow(da.as_ref(), scratch.allocator()), mr);
        av = keel::move(aOut);
        bv = keel::move(bOut);
        cv = keel::move(cOut);
        dv = keel::move(dOut);
    } else if (k == "zpk") {
        const Value &zr = unwrapCell1x1(numkit::structs::field(d, "z"));
        const Value &pr = unwrapCell1x1(numkit::structs::field(d, "p"));
        const Value &kr = numkit::structs::field(d, "k");
        auto [num, den] = zp2tf<2>(zr, pr, kr, mr);
        auto [aOut, bOut, cOut, dOut] = tf2ss<4>(num, den, mr);
        av = keel::move(aOut);
        bv = keel::move(bOut);
        cv = keel::move(cOut);
        dv = keel::move(dOut);
    } else {
        throw Error(keel::format("{}: expected an LTI model (tf/zpk/ss)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:kind", fn));
    }
    SisoSsData out;
    out.n = av.dims().rows();
    out.ts = ltiSampleTime(sys);
    out.a = numkit::coerce::toDoubleArray(av, mr);
    out.b = numkit::coerce::toDoubleArray(bv, mr);
    out.c = numkit::coerce::toDoubleArray(cv, mr);
    out.d = (dv.numel() == 0u) ? 0.0 : dv.toScalar();
    return out;
}

MimoSsValues extractMimoSs(const Value &sys, keel::StringRef fn, bool allowNumeric, keel::Allocator *mr)
{
    if (!isLtiModel(sys)) {
        if (allowNumeric && (sys.isNumeric() || sys.isLogical())
            && !sys.isComplex() && sys.dims().ndims() <= 2u) {
            MimoSsValues out;
            out.n = 0u;
            out.ny = sys.dims().rows();
            out.nu = sys.dims().cols();
            out.ts = 0.0;
            out.a = keel::Array<keel::f64>(mr);
            out.b = keel::Array<keel::f64>(mr);
            out.c = keel::Array<keel::f64>(mr);
            out.d = numkit::coerce::toDoubleArray(sys, mr);
            return out;
        }
        throw Error(keel::format("{}: expected an LTI model (tf/zpk/ss)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:kind", fn));
    }

    const keel::StringRef kind = ltiKindOf(sys);
    const LtiIoDims dims = ltiIoDims(sys);
    if (kind == "ss") {
        const Value &sd = ltiStruct(sys);
        MimoSsValues out;
        out.n = numkit::structs::field(sd, "A").dims().rows();
        out.ny = dims.ny;
        out.nu = dims.nu;
        out.ts = ltiSampleTime(sys);
        out.a = numkit::coerce::toDoubleArray(numkit::structs::field(sd, "A"), mr);
        out.b = numkit::coerce::toDoubleArray(numkit::structs::field(sd, "B"), mr);
        out.c = numkit::coerce::toDoubleArray(numkit::structs::field(sd, "C"), mr);
        out.d = numkit::coerce::toDoubleArray(numkit::structs::field(sd, "D"), mr);
        return out;
    }

    if (kind == "tf") {
        const Value &sd = ltiStruct(sys);
        const Value &num = numkit::structs::field(sd, "num");
        const Value &den = numkit::structs::field(sd, "den");
        if (!num.isCell() && !den.isCell()) {
            SisoSsData s = extractSisoSs(sys, fn, mr);
            MimoSsValues out;
            out.n = s.n;
            out.ny = 1u;
            out.nu = 1u;
            out.ts = s.ts;
            out.a = keel::move(s.a);
            out.b = keel::move(s.b);
            out.c = keel::move(s.c);
            out.d = keel::Array<keel::f64>(1u, s.d, mr);
            return out;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<stem::control::StateSpace> blocks(dims.ny * dims.nu, scratch.allocator());
        numkit::cells::forEach(num, [&](keel::usize idx, const Value &nc) {
            blocks[idx] = sisoTfToSs(sd, nc, numkit::cells::at(den, idx), fn, scratch.allocator());
        });
        return packMimoSsFromBlocks(dims.ny, dims.nu, blocks.as_ref(),
                                      ltiSampleTime(sys), fn, mr);
    }

    if (kind == "zpk") {
        const Value &sd = ltiStruct(sys);
        const Value &z = numkit::structs::field(sd, "z");
        const Value &p = numkit::structs::field(sd, "p");
        const Value &k = numkit::structs::field(sd, "k");
        if (!z.isCell() && !p.isCell() && k.numel() <= 1u) {
            SisoSsData s = extractSisoSs(sys, fn, mr);
            MimoSsValues out;
            out.n = s.n;
            out.ny = 1u;
            out.nu = 1u;
            out.ts = s.ts;
            out.a = keel::move(s.a);
            out.b = keel::move(s.b);
            out.c = keel::move(s.c);
            out.d = keel::Array<keel::f64>(1u, s.d, mr);
            return out;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::Array<keel::f64> kArr = numkit::coerce::toDoubleArray(k, scratch.allocator());
        keel::Array<stem::control::StateSpace> blocks(dims.ny * dims.nu, scratch.allocator());
        numkit::cells::forEach(z, [&](keel::usize idx, const Value &zc) {
            auto [nv, dv] = zp2tf<2>(zc, numkit::cells::at(p, idx),
                                      Value::scalar(kArr[idx], scratch.allocator()),
                                      scratch.allocator());
            blocks[idx] = sisoTfToSs(sd, nv, dv, fn, scratch.allocator());
        });
        return packMimoSsFromBlocks(dims.ny, dims.nu, blocks.as_ref(),
                                      ltiSampleTime(sys), fn, mr);
    }

    throw Error(keel::format("{}: expected an LTI model (tf/zpk/ss)", fn),
                0, 0, fn, "", keel::format("numkit:{}:kind", fn));
}

keel::Pair<keel::Array<keel::f64>, keel::Array<keel::f64>>
extractOpenLoopNumDen(const Value &sys, keel::StringRef fn, keel::Allocator *mr)
{
    if (isLtiModel(sys)) {
        const Value &d = ltiStruct(sys);
        const keel::StringRef k = ltiKindOf(sys);
        if (k == "tf") {
            return tfChannelNumDenPositive(
                d, unwrapCell1x1(numkit::structs::field(d, "num")), unwrapCell1x1(numkit::structs::field(d, "den")), mr);
        }
        if (k == "zpk") {
            auto [num, den] = zp2tf<2>(unwrapCell1x1(numkit::structs::field(d, "z")),
                                        unwrapCell1x1(numkit::structs::field(d, "p")), numkit::structs::field(d, "k"), mr);
            return {numkit::coerce::toDoubleArray(num, mr), numkit::coerce::toDoubleArray(den, mr)};
        }
        if (k == "ss") {
            auto [num, den] = ss2tf<2>(numkit::structs::field(d, "A"), numkit::structs::field(d, "B"),
                                       numkit::structs::field(d, "C"), numkit::structs::field(d, "D"), Value(), mr);
            return {numkit::coerce::toDoubleArray(num, mr), numkit::coerce::toDoubleArray(den, mr)};
        }
    }
    throw Error(keel::format("{}: expected an LTI model (tf/zpk/ss)", fn),
                0, 0, fn, "", keel::format("numkit:{}:kind", fn));
}

Value collapseRealIfZeroImag(const Value &v, keel::Allocator *mr)
{
    if (!v.isComplex())
        return v;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cv = numkit::coerce::viewComplex(v, scratch);
    if (stem::poly::has_significant_imag(cv, 1e-13))
        return v;
    Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
    if (v.numel() > 0u)
        keel::vmath::real(cv.data(), out.dataMut<keel::f64>(), v.numel());
    return out;
}

Value polyRoots(const Value &p, keel::Allocator *mr)
{
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty())
        throw Error("roots: argument must be a vector", 0, 0, "roots", "", "numkit:roots:notVector");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool isCplx = p.isComplex();
    auto rsRes = isCplx
        ? stem::poly::roots(numkit::coerce::viewComplex(p, scratch), scratch.allocator())
        : stem::poly::roots(numkit::coerce::viewDouble(p, scratch), scratch.allocator());
    if (!rsRes.is_ok())
        throw Error("roots: input must not contain NaN or Inf", 0, 0, "roots", "", "numkit:roots:nonFinite");
    const keel::usize k = rsRes->size();
    if (!isCplx && !stem::poly::has_significant_imag(rsRes->as_ref())) {
        Value out = Value::matrixUninit(k, 1u, ValueType::DOUBLE, mr);
        if (k > 0u) keel::vmath::real(rsRes->data(), out.dataMut<keel::f64>(), k);
        return out;
    }
    return fromCol(rsRes->as_ref(), mr);
}

Value polyFromRoots(const Value &r, keel::Allocator *mr)
{
    if (r.isEmpty())
        return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return fromRow(stem::poly::from_roots(numkit::coerce::viewComplex(r, scratch), scratch.allocator()).as_ref(), mr);
}

} // namespace numkit::control::detail

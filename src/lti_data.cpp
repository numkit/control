// LTI data extractors, ord2, ss2ss, and modred.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <stem/control.h>
#include <keel/core.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

bool parseWantVector(keel::ArrayRef<Value> opts)
{
    if (opts.empty()) return false;
    const Value &v = opts[0];
    if (!v.isText()) return false;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    return s == "v" || s == "vector";
}

Value padToLen(const Value &row, keel::usize targetLen, bool padRight, keel::Allocator *mr)
{
    const keel::usize n = row.numel();
    if (n >= targetLen) {
        if (row.isComplex()) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            return fromRow(coerce::viewComplex(row, scratch), mr);
        }
        Value r = Value::forDimsUninit(Dims(1u, n), ValueType::DOUBLE, mr);
        coerce::copyAsDouble(row, r.dataMut<keel::f64>());
        return r;
    }
    Value out = Value::matrix(1u, targetLen, ValueType::DOUBLE, mr);
    coerce::copyAsDouble(row, padRight ? out.dataMut<keel::f64>() : (out.dataMut<keel::f64>() + (targetLen - n)));
    return out;
}

Value wrapCell(const Value &v, keel::Allocator *mr)
{
    Value c = cells::create(1u, 1u, mr);
    cells::atMut(c, 0u) = v;
    return c;
}

Value colVec(const Value &v, keel::Allocator *mr)
{
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        return fromCol(coerce::viewComplex(v, scratch), mr);
    }
    Value r = Value::forDimsUninit(Dims(n, 1u), ValueType::DOUBLE, mr);
    coerce::copyAsDouble(v, r.dataMut<keel::f64>());
    return r;
}

void validateTfdata(const Value &sys)
{
    const keel::StringRef k = detail::ltiKindOf(sys);
    if (k != "tf" && k != "zpk" && k != "ss")
        throw Error("tfdata: input must be tf / zpk / ss", 0, 0, "tfdata", "", "numkit:tfdata:kind");
}

void validateZpkdata(const Value &sys)
{
    const keel::StringRef k = detail::ltiKindOf(sys);
    if (k != "zpk" && k != "tf" && k != "ss")
        throw Error("zpkdata: input must be tf / zpk / ss", 0, 0, "zpkdata", "", "numkit:zpkdata:kind");
}

void validateSsdata(const Value &sys)
{
    const keel::StringRef k = detail::ltiKindOf(sys);
    if (k != "ss" && k != "tf" && k != "zpk")
        throw Error("ssdata: input must be tf / zpk / ss", 0, 0, "ssdata", "", "numkit:ssdata:kind");
}

void validateSs2ss(const Value &sys, const Value &t, keel::ArrayRef<Value> opts,
                   Value &tcOut, keel::Allocator *mr)
{
    const keel::usize nArgs = detail::countTotalArgs(sys, t, opts);
    argcheck::checkNargin(nArgs, 2u, detail::isLtiModel(sys) ? 2u : 5u, "ss2ss");
    if (detail::ltiKindOf(sys) != "ss")
        throw Error("ss2ss: input must be an ss model", 0, 0, "ss2ss", "", "numkit:ss2ss:kind");
    detail::requireCoercibleMatrix(t, "ss2ss", "T", 2);
    detail::requireNonIntegerMatrix(t, "ss2ss", "T", 2);
    tcOut = numkit::coerce::toDoubleMatrixWithStringCodes(t, mr);
    const Value &s = detail::ltiStruct(sys);
    const Value &av = structs::field(s, "A");
    const keel::usize n = av.dims().rows();
    if (av.dims().cols() != n || tcOut.dims().rows() != n || tcOut.dims().cols() != n)
        throw Error("ss2ss: T must be n x n with n = order(sys)",
                    0, 0, "ss2ss", "", "numkit:ss2ss:size");
}

} // namespace

void tfdata(const Value &sys, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    validateTfdata(sys);
    const bool asVector = parseWantVector(opts);
    const Value &s = detail::ltiStruct(sys);
    const keel::StringRef k = detail::ltiKindOf(sys);
    const keel::f64 tsVal = detail::ltiSampleTime(sys);
    const auto io = detail::ltiIoDims(sys);

    Value num, den;
    bool delayVar = false;
    if (k == "tf") {
        delayVar = detail::isDelayVarTf(s);
        num = structs::field(s, "num");
        den = structs::field(s, "den");
        if (num.isCell() && den.isCell()) {
            const keel::usize ny = num.dims().rows();
            const keel::usize nu = num.dims().cols();
            if (ny * nu == 1u && asVector) {
                num = cells::at(num, 0u);
                den = cells::at(den, 0u);
            } else {
                Value numOut = cells::create(ny, nu, mr);
                Value denOut = cells::fromGrid(ny, nu, mr, [&](keel::usize r, keel::usize c) {
                    const keel::usize idx = c * ny + r;
                    const Value &ni = cells::at(num, idx);
                    const Value &di = cells::at(den, idx);
                    const keel::usize L = keel::max(ni.numel(), di.numel());
                    cells::atMut(numOut, idx) = padToLen(ni, L, delayVar, mr);
                    return padToLen(di, L, delayVar, mr);
                });
                if (outs.size() >= 1u) outs[0] = keel::move(numOut);
                if (outs.size() >= 2u) outs[1] = keel::move(denOut);
                if (outs.size() >= 3u) outs[2] = Value::scalar(tsVal, mr);
                return;
            }
        }
    } else if (k == "zpk") {
        const Value &zv = structs::field(s, "z");
        const Value &pv = structs::field(s, "p");
        const Value &kv = structs::field(s, "k");
        if (io.ny > 1u || io.nu > 1u) {
            Value numOut = cells::create(io.ny, io.nu, mr);
            Value denOut = cells::fromGrid(io.ny, io.nu, mr, [&](keel::usize r, keel::usize c) {
                const keel::usize idx = c * io.ny + r;
                const Value &zi = zv.isCell() ? cells::at(zv, idx) : zv;
                const Value &pi = pv.isCell() ? cells::at(pv, idx) : pv;
                const keel::f64 kij = kv.numel() > 1u ? kv.data<keel::f64>()[idx] : kv.toScalar();
                auto [nij, dij] = zp2tf<2>(zi, pi, Value::scalar(kij, mr), mr);
                const keel::usize L = keel::max(nij.numel(), dij.numel());
                cells::atMut(numOut, idx) = padToLen(nij, L, false, mr);
                return padToLen(dij, L, false, mr);
            });
            if (outs.size() >= 1u) outs[0] = keel::move(numOut);
            if (outs.size() >= 2u) outs[1] = keel::move(denOut);
            if (outs.size() >= 3u) outs[2] = Value::scalar(tsVal, mr);
            return;
        }
        keel::tie(num, den) = zp2tf<2>(zv, pv, kv, mr);
    } else {
        const Value &av = structs::field(s, "A");
        const Value &bv = structs::field(s, "B");
        const Value &cv = structs::field(s, "C");
        const Value &dv = structs::field(s, "D");
        if (io.ny > 1u || io.nu > 1u) {
            const keel::usize n = av.dims().rows();
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            Value numOut = cells::create(io.ny, io.nu, mr);
            Value denOut = cells::fromGrid(io.ny, io.nu, mr, [&](keel::usize iy, keel::usize iu) {
                if (n == 0u) {
                    const keel::f64 dVal = dv.dims().rows() == io.ny && dv.dims().cols() == io.nu
                        ? dv.data<keel::f64>()[iu * io.ny + iy] : (dv.numel() > 0u ? dv.toScalar() : 0.0);
                    cells::atMut(numOut, iu * io.ny + iy) = Value::scalar(dVal, mr);
                    return Value::scalar(1.0, mr);
                }
                Value crow = indexRows(cv, &iy, 1u, scratch.allocator());
                Value drow = Value::matrix(1u, io.nu, ValueType::DOUBLE, scratch.allocator());
                if (dv.dims().rows() == io.ny && dv.dims().cols() == io.nu) {
                    drow = indexRows(dv, &iy, 1u, scratch.allocator());
                } else if (dv.numel() > 0u) {
                    keel::fill_n(drow.dataMut<keel::f64>(), io.nu, dv.toScalar());
                }
                auto [nij, dij] = ss2tf<2>(av, bv, crow, drow,
                                           Value::scalar(keel::as<keel::f64>(iu + 1u), scratch.allocator()),
                                           mr);
                if (const auto minRes = stem::control::minreal_tf(
                        coerce::viewDouble(nij, scratch), coerce::viewDouble(dij, scratch), 1e-9, scratch.allocator());
                    minRes.is_ok()) {
                    nij = fromRow(minRes->num.as_ref(), mr);
                    dij = fromRow(minRes->den.as_ref(), mr);
                }
                const keel::usize L = keel::max(nij.numel(), dij.numel());
                cells::atMut(numOut, iu * io.ny + iy) = padToLen(nij, L, false, mr);
                return padToLen(dij, L, false, mr);
            });
            if (outs.size() >= 1u) outs[0] = keel::move(numOut);
            if (outs.size() >= 2u) outs[1] = keel::move(denOut);
            if (outs.size() >= 3u) outs[2] = Value::scalar(tsVal, mr);
            return;
        }
        keel::tie(num, den) = ss2tf<2>(av, bv, cv, dv, Value(), mr);
    }

    const keel::usize L = keel::max(num.numel(), den.numel());
    Value np = padToLen(num, L, delayVar, mr);
    Value dp = padToLen(den, L, delayVar, mr);
    if (outs.size() >= 1u) outs[0] = asVector ? keel::move(np) : wrapCell(np, mr);
    if (outs.size() >= 2u) outs[1] = asVector ? keel::move(dp) : wrapCell(dp, mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(tsVal, mr);
}

void zpkdata(const Value &sys, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    validateZpkdata(sys);
    const bool asVector = parseWantVector(opts);
    const Value &s = detail::ltiStruct(sys);
    const keel::StringRef kind = detail::ltiKindOf(sys);
    const keel::f64 tsVal = detail::ltiSampleTime(sys);
    const auto io = detail::ltiIoDims(sys);

    if (io.ny > 1u || io.nu > 1u) {
        if (kind == "zpk") {
            const Value &zv = structs::field(s, "z");
            const Value &pv = structs::field(s, "p");
            Value zOut = cells::fromGrid(io.ny, io.nu, mr, [&](keel::usize r, keel::usize c) {
                return colVec(zv.isCell() ? cells::at(zv, c * io.ny + r) : zv, mr);
            });
            Value pOut = cells::fromGrid(io.ny, io.nu, mr, [&](keel::usize r, keel::usize c) {
                return colVec(pv.isCell() ? cells::at(pv, c * io.ny + r) : pv, mr);
            });
            if (outs.size() >= 1u) outs[0] = keel::move(zOut);
            if (outs.size() >= 2u) outs[1] = keel::move(pOut);
            if (outs.size() >= 3u) outs[2] = structs::field(s, "k");
            if (outs.size() >= 4u) outs[3] = Value::scalar(tsVal, mr);
            return;
        }
        auto [numCell, denCell] = tfdata<2>(sys, {}, mr);
        Value pCell = cells::create(io.ny, io.nu, mr);
        Value kMat = Value::matrix(io.ny, io.nu, ValueType::DOUBLE, mr);
        Value zCell = cells::fromGrid(io.ny, io.nu, mr, [&](keel::usize r, keel::usize c) {
            const keel::usize idx = c * io.ny + r;
            auto [z0, p0, k0] = tf2zp<3>(cells::at(numCell, idx), cells::at(denCell, idx), mr);
            cells::atMut(pCell, idx) = colVec(p0, mr);
            kMat.dataMut<keel::f64>()[idx] = k0.toScalar();
            return colVec(z0, mr);
        });
        if (outs.size() >= 1u) outs[0] = keel::move(zCell);
        if (outs.size() >= 2u) outs[1] = keel::move(pCell);
        if (outs.size() >= 3u) outs[2] = keel::move(kMat);
        if (outs.size() >= 4u) outs[3] = Value::scalar(tsVal, mr);
        return;
    }

    Value z, p, k;
    if (kind == "zpk") {
        z = colVec(structs::field(s, "z"), mr);
        p = colVec(structs::field(s, "p"), mr);
        k = Value::scalar(structs::field(s, "k").toScalar(), mr);
    } else if (kind == "tf") {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto [na, da] = detail::tfChannelNumDenPositive(s, structs::field(s, "num"), structs::field(s, "den"), scratch.allocator());
        auto [z0, p0, k0] = tf2zp<3>(fromRow(na.as_ref(), scratch.allocator()),
                                     fromRow(da.as_ref(), scratch.allocator()), mr);
        z = colVec(z0, mr);
        p = colVec(p0, mr);
        k = Value::scalar(k0.toScalar(), mr);
    } else {
        auto [n, d] = ss2tf<2>(structs::field(s, "A"), structs::field(s, "B"), structs::field(s, "C"), structs::field(s, "D"), Value(), mr);
        auto [z0, p0, k0] = tf2zp<3>(n, d, mr);
        z = colVec(z0, mr);
        p = colVec(p0, mr);
        k = Value::scalar(k0.toScalar(), mr);
    }
    if (outs.size() >= 1u) outs[0] = asVector ? keel::move(z) : wrapCell(z, mr);
    if (outs.size() >= 2u) outs[1] = asVector ? keel::move(p) : wrapCell(p, mr);
    if (outs.size() >= 3u) outs[2] = keel::move(k);
    if (outs.size() >= 4u) outs[3] = Value::scalar(tsVal, mr);
}

void ssdata(const Value &sys, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opts);
    validateSsdata(sys);
    const Value &s = detail::ltiStruct(sys);
    const keel::StringRef kind = detail::ltiKindOf(sys);
    const keel::f64 tsVal = detail::ltiSampleTime(sys);
    const auto io = detail::ltiIoDims(sys);
    Value a, b, c, d;
    if (kind == "ss") {
        a = structs::field(s, "A");
        b = structs::field(s, "B");
        c = structs::field(s, "C");
        d = structs::field(s, "D");
    } else if (io.ny > 1u || io.nu > 1u) {
        const auto m = detail::extractMimoSs(sys, "ssdata", false, mr);
        a = Value::fromMdRef(keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n), mr);
        b = Value::fromMdRef(keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu), mr);
        c = Value::fromMdRef(keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n), mr);
        d = Value::fromMdRef(keel::MatRef<keel::f64>(m.d.as_ref(), m.ny, m.nu), mr);
    } else if (kind == "tf") {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto [na, da] = detail::tfChannelNumDenPositive(s, structs::field(s, "num"), structs::field(s, "den"), scratch.allocator());
        keel::tie(a, b, c, d) = tf2ss<4>(fromRow(na.as_ref(), scratch.allocator()),
                                         fromRow(da.as_ref(), scratch.allocator()), mr);
    } else {
        auto [n, den] = zp2tf<2>(structs::field(s, "z"), structs::field(s, "p"), structs::field(s, "k"), mr);
        keel::tie(a, b, c, d) = tf2ss<4>(n, den, mr);
    }
    if (outs.size() >= 1u) outs[0] = keel::move(a);
    if (outs.size() >= 2u) outs[1] = keel::move(b);
    if (outs.size() >= 3u) outs[2] = keel::move(c);
    if (outs.size() >= 4u) outs[3] = keel::move(d);
    if (outs.size() >= 5u) outs[4] = Value::scalar(tsVal, mr);
}

void frdata(const Value &sys, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (detail::ltiKindOf(sys) != "frd")
        throw Error("frdata: input must be an frd model", 0, 0, "frdata", "", "numkit:frdata:kind");
    const bool asVector = parseWantVector(opts);
    const Value &s = detail::ltiStruct(sys);
    const Value &rv = structs::field(s, "resp");
    if (outs.size() >= 1u) {
        if (asVector) {
            outs[0] = colVec(rv, mr);
        } else if (rv.dims().ndims() >= 3u) {
            outs[0] = rv;
        } else {
            const keel::usize nw = rv.numel();
            const Dims d3(1u, 1u, nw);
            if (rv.isComplex()) {
                Value r3 = Value::forDimsUninit(d3, ValueType::COMPLEX, mr);
                coerce::copyAsComplex(rv, r3.dataMut<keel::c64>());
                outs[0] = keel::move(r3);
            } else {
                Value r3 = Value::forDimsUninit(d3, ValueType::DOUBLE, mr);
                coerce::copyAsDouble(rv, r3.dataMut<keel::f64>());
                outs[0] = keel::move(r3);
            }
        }
    }
    if (outs.size() >= 2u) outs[1] = colVec(structs::field(s, "freq"), mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(detail::ltiSampleTime(sys), mr);
}

void ord2(const Value &wnVal, const Value &zVal,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 wn = argcheck::expectedReal(wnVal, 1, "wn", "ord2");
    const keel::f64 z  = argcheck::expectedReal(zVal, 2, "z", "ord2");
    if (outs.size() <= 2u) {
        if (outs.size() >= 1u) outs[0] = Value::scalar(1.0, mr);
        if (outs.size() >= 2u) {
            Value den = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
            den.dataMut<keel::f64>()[0] = 1.0;
            den.dataMut<keel::f64>()[1] = 2.0 * z * wn;
            den.dataMut<keel::f64>()[2] = wn * wn;
            outs[1] = keel::move(den);
        }
        return;
    }
    Value a = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
    a.dataMut<keel::f64>()[0] = 0.0;
    a.dataMut<keel::f64>()[1] = -wn * wn;
    a.dataMut<keel::f64>()[2] = 1.0;
    a.dataMut<keel::f64>()[3] = -2.0 * z * wn;
    Value b = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
    b.dataMut<keel::f64>()[0] = 0.0;
    b.dataMut<keel::f64>()[1] = 1.0;
    Value c = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    c.dataMut<keel::f64>()[0] = 1.0;
    c.dataMut<keel::f64>()[1] = 0.0;
    outs[0] = keel::move(a);
    if (outs.size() >= 2u) outs[1] = keel::move(b);
    if (outs.size() >= 3u) outs[2] = keel::move(c);
    if (outs.size() >= 4u) outs[3] = Value::scalar(0.0, mr);
}

Value ss2ss(const Value &sys, const Value &t, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value tc;
    validateSs2ss(sys, t, opts, tc, mr);
    const Value &s = detail::ltiStruct(sys);
    const Value &av = structs::field(s, "A");
    const Value &bv = structs::field(s, "B");
    const Value &cv = structs::field(s, "C");
    const Value &dv = structs::field(s, "D");
    const keel::usize n = av.dims().rows();
    const keel::usize m = bv.dims().cols();
    const keel::usize p = cv.dims().rows();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (tc.isComplex() || av.isComplex() || bv.isComplex() || cv.isComplex()) {
        Value aNew = Value::matrix(n, n, ValueType::COMPLEX, mr);
        Value bNew = Value::matrix(n, m, ValueType::COMPLEX, mr);
        Value cNew = Value::matrix(p, n, ValueType::COMPLEX, mr);
        if (!stem::control::ss_similarity_transform(
                keel::MatRef<keel::c64>(coerce::viewComplex(av, scratch), n, n),
                keel::MatRef<keel::c64>(coerce::viewComplex(bv, scratch), n, m),
                keel::MatRef<keel::c64>(coerce::viewComplex(cv, scratch), p, n),
                keel::MatRef<keel::c64>(coerce::viewComplex(tc, scratch), n, n),
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(aNew.dataMut<keel::c64>(), n * n), n, n),
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(bNew.dataMut<keel::c64>(), n * m), n, m),
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(cNew.dataMut<keel::c64>(), p * n), p, n),
                scratch.allocator()).is_ok()) {
            throw Error("ss2ss: T is singular", 0, 0, "ss2ss", "", "numkit:ss2ss:singular");
        }
        Value out = detail::taggedLtiStruct("ss", structs::field(s, "Ts").toScalar(), mr);
        structs::fieldMut(out, "A") = keel::move(aNew);
        structs::fieldMut(out, "B") = keel::move(bNew);
        structs::fieldMut(out, "C") = keel::move(cNew);
        structs::fieldMut(out, "D") = dv;
        return detail::wrapLtiObject("ss", keel::move(out), mr);
    }

    Value aNew = Value::matrix(n, n, ValueType::DOUBLE, mr);
    Value bNew = Value::matrix(n, m, ValueType::DOUBLE, mr);
    Value cNew = Value::matrix(p, n, ValueType::DOUBLE, mr);
    if (!stem::control::ss_similarity_transform(
            keel::MatRef<keel::f64>(coerce::viewDouble(av, scratch), n, n),
            keel::MatRef<keel::f64>(coerce::viewDouble(bv, scratch), n, m),
            keel::MatRef<keel::f64>(coerce::viewDouble(cv, scratch), p, n),
            keel::MatRef<keel::f64>(coerce::viewDouble(tc, scratch), n, n),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(aNew.dataMut<keel::f64>(), n * n), n, n),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bNew.dataMut<keel::f64>(), n * m), n, m),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(cNew.dataMut<keel::f64>(), p * n), p, n),
            scratch.allocator()).is_ok()) {
        throw Error("ss2ss: T is singular", 0, 0, "ss2ss", "", "numkit:ss2ss:singular");
    }
    Value out = detail::taggedLtiStruct("ss", structs::field(s, "Ts").toScalar(), mr);
    structs::fieldMut(out, "A") = keel::move(aNew);
    structs::fieldMut(out, "B") = keel::move(bNew);
    structs::fieldMut(out, "C") = keel::move(cNew);
    structs::fieldMut(out, "D") = dv;
    return detail::wrapLtiObject("ss", keel::move(out), mr);
}

Value modred(const Value &sys, const Value &elim, const Value &method, keel::Allocator *mr)
{
    keel::unused(method);
    auto [av, bv, cv, dv] = ssdata<4>(sys, {}, mr);
    const keel::f64 ts = detail::ltiSampleTime(sys);
    const keel::usize n = av.dims().rows();
    const keel::usize nu = bv.dims().cols();
    const keel::usize ny = cv.dims().rows();

    if (!elim.isEmpty() && (!elim.isNumeric() || elim.isComplex()))
        throw Error("modred: state elimination indices must be real numeric.",
                    0, 0, "modred", "", "numkit:modred:elim");
    if (av.numel() < n * n || bv.numel() < n * nu || cv.numel() < ny * n)
        throw Error("modred: inconsistent state-space matrix dimensions.",
                    0, 0, "modred", "", "numkit:modred:dims");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto aRef = (n > 0u) ? keel::MatRef<keel::f64>(coerce::viewDouble(av, scratch), n, n) : keel::MatRef<keel::f64>{};
    const auto bRef = (n > 0u && nu > 0u) ? keel::MatRef<keel::f64>(coerce::viewDouble(bv, scratch), n, nu) : keel::MatRef<keel::f64>{};
    const auto cRef = (ny > 0u && n > 0u) ? keel::MatRef<keel::f64>(coerce::viewDouble(cv, scratch), ny, n) : keel::MatRef<keel::f64>{};
    keel::MatRef<keel::f64> dRef{};
    if (dv.numel() == ny * nu && ny > 0u && nu > 0u)
        dRef = keel::MatRef<keel::f64>(coerce::viewDouble(dv, scratch), ny, nu);
    else if (dv.numel() >= 1u)
        dRef = keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(coerce::viewDouble(dv, scratch).data(), 1u), 1u, 1u);

    const auto elimVec = elim.isEmpty() ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(elim, scratch);
    const auto res = stem::control::modred_truncate(aRef, bRef, cRef, dRef, ny, nu, elimVec, scratch.allocator());
    if (!res.is_ok())
        throw Error("modred: state elimination index out of range.",
                    0, 0, "modred", "", "numkit:modred:elim");

    const keel::usize nk = res->nk;
    Value ar = Value::fromMdRef(keel::MatRef<keel::f64>(res->a.as_ref(), nk, nk), mr);
    Value br = Value::fromMdRef(keel::MatRef<keel::f64>(res->b.as_ref(), nk, nu), mr);
    Value cr = Value::fromMdRef(keel::MatRef<keel::f64>(res->c.as_ref(), ny, nk), mr);
    Value dr = Value::fromMdRef(keel::MatRef<keel::f64>(res->d.as_ref(), ny, nu), mr);
    return ss(ar, br, cr, dr, Value::scalar(ts, mr), {}, mr);
}

} // namespace numkit::control

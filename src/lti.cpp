// LTI system constructors: tf, zpk, ss, filt, frd.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

Value rowVec(const Value &v, keel::Allocator *mr)
{
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        return fromRow(coerce::viewComplex(v, scratch), mr);
    }
    Value r = Value::forDimsUninit(Dims(1u, n), ValueType::DOUBLE, mr);
    coerce::copyAsDouble(v, r.dataMut<keel::f64>());
    return r;
}

Value checkedRowVec(const Value &v, keel::StringRef fn, bool checkNonZeroDen, keel::Allocator *mr)
{
    Value rv = rowVec(v, mr);
    if (checkNonZeroDen && !rv.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        detail::validateNonZeroDen(coerce::viewDouble(rv, scratch), fn);
    }
    return rv;
}

Value tfCoeffArg(const Value &v, keel::StringRef fn, keel::StringRef argName,
                 bool broadNum, keel::Allocator *mr)
{
    const Value u = cells::unwrapSingletons(v);
    const ValueType t = u.type();
    if (u.isCell())
        throw Error(keel::format("{}: input ({}) uses the cell (MIMO) coefficient form — mismatched cell structure.",
                                 fn, argName),
                    0, 0, fn, "", keel::format("numkit:{}:mimoUnsupported", fn));
    if (u.numel() == 0u)
        throw Error(keel::format("{}: input ({}) must not be empty (got a {} {} array).",
                                 fn, argName, u.dims().toString(), mtypeName(t)),
                    0, 0, fn, "", keel::format("numkit:{}:{}", fn, argName));
    Value coerced;
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX) {
        coerced = u;
    } else {
        const bool numericCoercible = (t == ValueType::SINGLE || t == ValueType::COMPLEX_SINGLE || isIntegerType(t));
        if (numericCoercible || (broadNum && (t == ValueType::LOGICAL
                                              || t == ValueType::CHAR
                                              || t == ValueType::STRING)))
            coerced = numkit::coerce::toDoubleMatrixWithStringCodes(u, mr);
        else
            throw Error(keel::format("{}: input ({}) must be a numeric or complex coefficient vector (got a {} {} array).",
                                     fn, argName, u.dims().toString(), mtypeName(t)),
                        0, 0, fn, "", keel::format("numkit:{}:inputType", fn));
    }
    if (argName == "den" && !coerced.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        detail::validateNonZeroDen(coerce::viewDouble(coerced, scratch), fn);
    }
    return coerced;
}

bool buildMimoCellTf(const Value &num, const Value &den, keel::StringRef fn,
                     bool broadNum, Value &numOut, Value &denOut,
                     keel::Allocator *mr)
{
    const Value uNum = cells::unwrapSingletons(num);
    const Value uDen = cells::unwrapSingletons(den);
    if (!uNum.isCell() && !uDen.isCell()) return false;

    keel::usize r = 1u, c = 1u;
    if (uNum.isCell() && uDen.isCell()) {
        if (uNum.dims().rows() != uDen.dims().rows()
            || uNum.dims().cols() != uDen.dims().cols())
            throw Error(keel::format("{}: cell arrays num and den must have matching dimensions", fn),
                        0, 0, fn, "", keel::format("numkit:{}:mimoSize", fn));
        r = uNum.dims().rows();
        c = uNum.dims().cols();
    } else if (uNum.isCell()) {
        r = uNum.dims().rows();
        c = uNum.dims().cols();
    } else {
        r = uDen.dims().rows();
        c = uDen.dims().cols();
    }

    numOut = cells::fromGrid(r, c, mr, [&](keel::usize row, keel::usize col) {
        const keel::usize idx = col * r + row;
        const Value &ni = uNum.isCell() ? cells::at(uNum, idx) : uNum;
        return rowVec(tfCoeffArg(ni, fn, "num", broadNum, mr), mr);
    });
    denOut = cells::fromGrid(r, c, mr, [&](keel::usize row, keel::usize col) {
        const keel::usize idx = col * r + row;
        const Value &di = uDen.isCell() ? cells::at(uDen, idx) : uDen;
        return rowVec(tfCoeffArg(di, fn, "den", false, mr), mr);
    });
    return true;
}

Value ssMatArg(const Value &m, keel::StringRef fn, keel::StringRef argName, keel::Allocator *mr)
{
    const ValueType t = m.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return m;
    if (t == ValueType::SINGLE || t == ValueType::COMPLEX_SINGLE || isIntegerType(t))
        return numkit::coerce::toDoubleMatrixWithStringCodes(m, mr);
    throw Error(keel::format("{}: input ({}) must be a numeric or complex matrix (got a {} {} array).",
                             fn, argName, m.dims().toString(), mtypeName(t)),
                0, 0, fn, "", keel::format("numkit:{}:inputType", fn));
}

Value expandScalarBlock(const Value &m, keel::usize r, keel::usize c, keel::Allocator *mr)
{
    if (m.numel() != 1u || (r == 1u && c == 1u) || r == 0u || c == 0u)
        return m;
    if (m.isComplex()) {
        Value out = Value::matrixUninit(r, c, ValueType::COMPLEX, mr);
        keel::fill_n(out.dataMut<keel::c64>(), r * c, m.toComplexScalar());
        return out;
    }
    Value out = Value::matrixUninit(r, c, ValueType::DOUBLE, mr);
    keel::fill_n(out.dataMut<keel::f64>(), r * c, m.toScalar());
    return out;
}

void validateSsBlocks(const Value &a, const Value &b, const Value &c, const Value &d,
                      Value &av, Value &bv, Value &cv, Value &dv, keel::Allocator *mr)
{
    av = ssMatArg(a, "ss", "A", mr);
    bv = ssMatArg(b, "ss", "B", mr);
    cv = ssMatArg(c, "ss", "C", mr);
    dv = ssMatArg(d, "ss", "D", mr);

    const auto blockErr = [&](keel::StringRef arg, const Value &v) {
        throw Error(keel::format("ss: input ({}) has shape {}, which is inconsistent with the other A/B/C/D blocks.",
                                 arg, v.dims().toString()),
                    0, 0, "ss", "", keel::format("numkit:ss:{}", arg));
    };
    if (av.numel() > 1u && av.dims().rows() != av.dims().cols())
        blockErr("A", av);
    const keel::usize n = (av.numel() == 0u) ? 0u : av.dims().rows();
    const bool bEmpty = (bv.numel() == 0u);
    const bool cEmpty = (cv.numel() == 0u);
    keel::usize m = bEmpty ? ((dv.numel() > 0u) ? dv.dims().cols() : 0u)
                           : ((bv.numel() == 1u) ? 1u : bv.dims().cols());
    keel::usize p = cEmpty ? ((dv.numel() > 0u) ? dv.dims().rows() : 0u)
                           : ((cv.numel() == 1u) ? 1u : cv.dims().rows());
    if (!bEmpty && bv.numel() > 1u && bv.dims().rows() != n) blockErr("B", bv);
    if (!cEmpty && cv.numel() > 1u && cv.dims().cols() != n) blockErr("C", cv);
    if (dv.numel() > 1u && (dv.dims().rows() != p || dv.dims().cols() != m))
        blockErr("D", dv);
    if (bEmpty && n == 0u)
        bv = Value::matrix(0u, m, ValueType::DOUBLE, mr);
    else
        bv = expandScalarBlock(bv, n, m, mr);
    if (cEmpty && n == 0u)
        cv = Value::matrix(p, 0u, ValueType::DOUBLE, mr);
    else
        cv = expandScalarBlock(cv, p, n, mr);
    if (dv.isEmpty())
        dv = Value::matrix(p ? p : 1u, m ? m : 1u, ValueType::DOUBLE, mr);
    else
        dv = expandScalarBlock(dv, p ? p : 1u, m ? m : 1u, mr);
}

Value copyNumericMat(const Value &m, keel::Allocator *mr)
{
    const keel::usize r = m.dims().rows();
    const keel::usize c = m.dims().cols();
    if (m.isComplex()) {
        Value out = Value::forDimsUninit(Dims(r, c), ValueType::COMPLEX, mr);
        coerce::copyAsComplex(m, out.dataMut<keel::c64>());
        return out;
    }
    Value out = Value::forDimsUninit(Dims(r, c), ValueType::DOUBLE, mr);
    coerce::copyAsDouble(m, out.dataMut<keel::f64>());
    return out;
}

keel::f64 scalarTsOr(const Value &ts, keel::f64 fallback)
{
    if (ts.isUnset() || ts.isEmpty()) return fallback;
    return ts.toScalar();
}

bool tryLtiVariable(const Value &first, const Value &second, const Value &third,
                    bool allowDelayVar, keel::String &varOut, keel::f64 &tsOut)
{
    if (!third.isUnset() || !first.isText())
        return false;
    varOut = first.toString();
    const bool isBaseVar = (varOut == "s" || varOut == "p" || varOut == "z" || varOut == "q");
    const bool isDelayVar = allowDelayVar && (varOut == "z^-1" || varOut == "q^-1");
    if (!isBaseVar && !isDelayVar)
        return false;
    tsOut = (varOut == "s" || varOut == "p") ? 0.0 : scalarTsOr(second, -1.0);
    return true;
}

Value buildTfCore(const Value &num, const Value &den, keel::f64 ts,
                  bool broadNum, bool addDelayVar, keel::Allocator *mr)
{
    Value numC, denC;
    Value s = detail::taggedLtiStruct("tf", ts, mr);
    if (buildMimoCellTf(num, den, broadNum ? "filt" : "tf", broadNum, numC, denC, mr)) {
        structs::fieldMut(s, "num") = keel::move(numC);
        structs::fieldMut(s, "den") = keel::move(denC);
    } else {
        const keel::StringRef fn = broadNum ? keel::StringRef("filt") : keel::StringRef("tf");
        numC = tfCoeffArg(num, fn, "num", broadNum, mr);
        denC = tfCoeffArg(den, fn, "den", false, mr);
        structs::fieldMut(s, "num") = rowVec(numC, mr);
        structs::fieldMut(s, "den") = rowVec(denC, mr);
    }
    if (addDelayVar)
        structs::fieldMut(s, "variable") = Value::fromString("z^-1", mr);
    return detail::wrapLtiObject("tf", keel::move(s), mr);
}

keel::String findNvString(const Value &tsArg, keel::ArrayRef<Value> opts,
                          keel::StringRef wantKey, bool &tsConsumedAsKey)
{
    auto eqKey = [](const Value &kVal, keel::StringRef target) {
        if (!kVal.isText()) return false;
        keel::String s = kVal.toString();
        s.to_ascii_lower_in_place();
        keel::String t = keel::String::from(target);
        t.to_ascii_lower_in_place();
        return s == t;
    };
    tsConsumedAsKey = tsArg.isText();
    if (tsConsumedAsKey) {
        if (eqKey(tsArg, wantKey) && opts.size() >= 1u && opts[0].isText())
            return opts[0].toString();
        if (opts.size() >= 3u && eqKey(opts[1], wantKey) && opts[2].isText())
            return opts[2].toString();
        return {};
    }
    if (opts.size() >= 2u && eqKey(opts[0], wantKey) && opts[1].isText())
        return opts[1].toString();
    if (opts.size() >= 4u && eqKey(opts[2], wantKey) && opts[3].isText())
        return opts[3].toString();
    return {};
}

Value buildStaticGainTf(const Value &gainMat, keel::f64 ts, keel::Allocator *mr)
{
    const Value gm = copyNumericMat(ssMatArg(gainMat, "tf", "num", mr), mr);
    const keel::usize ny = gm.dims().rows();
    const keel::usize nu = gm.dims().cols();
    Value numC = cells::fromGrid(ny, nu, mr, [&](keel::usize r, keel::usize c) {
        const keel::usize idx = c * ny + r;
        if (gm.isComplex())
            return Value::complexScalar(gm.data<keel::c64>()[idx], mr);
        return Value::scalar(gm.data<keel::f64>()[idx], mr);
    });
    Value denC = cells::fromGrid(ny, nu, mr, [&](keel::usize, keel::usize) {
        return Value::scalar(1.0, mr);
    });
    Value s = detail::taggedLtiStruct("tf", ts, mr);
    structs::fieldMut(s, "num") = keel::move(numC);
    structs::fieldMut(s, "den") = keel::move(denC);
    return detail::wrapLtiObject("tf", keel::move(s), mr);
}

Value buildZpkCore(const Value &z, const Value &p, const Value &k, keel::f64 ts, keel::Allocator *mr)
{
    Value s = detail::taggedLtiStruct("zpk", ts, mr);
    const bool mimo = z.isCell() || p.isCell() || k.numel() > 1u;
    if (!mimo) {
        structs::fieldMut(s, "z") = rowVec(z, mr);
        structs::fieldMut(s, "p") = rowVec(p, mr);
        structs::fieldMut(s, "k") = Value::scalar(k.toScalar(), mr);
        return detail::wrapLtiObject("zpk", keel::move(s), mr);
    }
    const keel::usize ny = z.isCell() ? z.dims().rows() : (p.isCell() ? p.dims().rows() : k.dims().rows());
    const keel::usize nu = z.isCell() ? z.dims().cols() : (p.isCell() ? p.dims().cols() : k.dims().cols());
    if ((z.isCell() && (z.dims().rows() != ny || z.dims().cols() != nu))
        || (p.isCell() && (p.dims().rows() != ny || p.dims().cols() != nu))
        || (k.numel() > 1u && (k.dims().rows() != ny || k.dims().cols() != nu))) {
        throw Error("zpk: MIMO Z, P, and K dimensions must match",
                    0, 0, "zpk", "", "numkit:zpk:mimoSize");
    }
    Value zCell = cells::fromGrid(ny, nu, mr, [&](keel::usize r, keel::usize c) {
        const Value &elem = z.isCell() ? cells::at(z, c * ny + r) : z;
        return rowVec(elem, mr);
    });
    Value pCell = cells::fromGrid(ny, nu, mr, [&](keel::usize r, keel::usize c) {
        const Value &elem = p.isCell() ? cells::at(p, c * ny + r) : p;
        return rowVec(elem, mr);
    });
    Value kMat = (k.numel() == 1u && (ny > 1u || nu > 1u))
        ? expandScalarBlock(copyNumericMat(ssMatArg(k, "zpk", "k", mr), mr), ny, nu, mr)
        : copyNumericMat(ssMatArg(k, "zpk", "k", mr), mr);
    structs::fieldMut(s, "z") = keel::move(zCell);
    structs::fieldMut(s, "p") = keel::move(pCell);
    structs::fieldMut(s, "k") = keel::move(kMat);
    return detail::wrapLtiObject("zpk", keel::move(s), mr);
}

Value buildSsCore(const Value &a, const Value &b, const Value &c, const Value &d,
                  keel::f64 ts, keel::Allocator *mr)
{
    Value av, bv, cv, dv;
    validateSsBlocks(a, b, c, d, av, bv, cv, dv, mr);
    Value s = detail::taggedLtiStruct("ss", ts, mr);
    structs::fieldMut(s, "A") = copyNumericMat(av, mr);
    structs::fieldMut(s, "B") = copyNumericMat(bv, mr);
    structs::fieldMut(s, "C") = copyNumericMat(cv, mr);
    structs::fieldMut(s, "D") = copyNumericMat(dv, mr);
    return detail::wrapLtiObject("ss", keel::move(s), mr);
}

} // namespace

Value tf(const Value &num, const Value &den, const Value &ts,
         keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (num.isUnset()) {
        Value s = detail::taggedLtiStruct("tf", 0.0, mr);
        structs::fieldMut(s, "num") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "den") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return detail::wrapLtiObject("tf", keel::move(s), mr);
    }
    keel::String var;
    keel::f64 varTs = 0.0;
    if (opts.empty() && tryLtiVariable(num, den, ts, true, var, varTs)) {
        Value numV = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        if (var == "z^-1" || var == "q^-1") {
            numV.dataMut<keel::f64>()[0] = 0.0;
            numV.dataMut<keel::f64>()[1] = 1.0;
            return buildTfCore(numV, Value::scalar(1.0, mr), varTs, false, true, mr);
        }
        numV.dataMut<keel::f64>()[0] = 1.0;
        numV.dataMut<keel::f64>()[1] = 0.0;
        return buildTfCore(numV, Value::scalar(1.0, mr), varTs, false, false, mr);
    }
    if (den.isUnset()) {
        if (detail::isLtiModel(num)) {
            const Value &d = detail::ltiStruct(num);
            if (detail::isLtiKind(num, "tf"))
                return num.isObject() ? num : detail::wrapLtiObject("tf", d, mr);
            const auto io = detail::ltiIoDims(num);
            const Value vFlag[] = {Value::fromString("v", mr)};
            const auto optSlice = (io.ny == 1u && io.nu == 1u)
                ? keel::ArrayRef<Value>(vFlag, 1u) : keel::ArrayRef<Value>{};
            auto [nOut, dOut] = tfdata<2>(num, optSlice, mr);
            return buildTfCore(nOut, dOut, detail::ltiSampleTime(num), false, false, mr);
        }
        if ((num.isNumeric() || num.isComplex())
            && (num.dims().rows() > 1u || num.dims().cols() > 1u)) {
            return buildStaticGainTf(num, 0.0, mr);
        }
        return buildTfCore(num, Value::scalar(1.0, mr), 0.0, false, false, mr);
    }
    bool tsConsumed = false;
    const keel::String nvVar = findNvString(ts, opts, "Variable", tsConsumed);
    const bool delayVar = (nvVar == "z^-1" || nvVar == "q^-1");
    const keel::f64 defaultTs = (delayVar || nvVar == "z" || nvVar == "q") ? -1.0 : 0.0;
    const keel::f64 tsVal = tsConsumed ? defaultTs : detail::validateSampleTime(ts, "tf", defaultTs);
    return buildTfCore(num, den, tsVal, false, delayVar, mr);
}

Value zpk(const Value &z, const Value &p, const Value &k, const Value &ts,
          keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (z.isUnset()) {
        Value s = detail::taggedLtiStruct("zpk", 0.0, mr);
        structs::fieldMut(s, "z") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "p") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "k") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return detail::wrapLtiObject("zpk", keel::move(s), mr);
    }
    keel::String var;
    keel::f64 varTs = 0.0;
    if (opts.empty() && k.isUnset() && tryLtiVariable(z, p, ts, false, var, varTs)) {
        return buildZpkCore(Value::scalar(0.0, mr),
                            Value::matrix(0u, 0u, ValueType::DOUBLE, mr),
                            Value::scalar(1.0, mr), varTs, mr);
    }
    if (p.isUnset()) {
        if (detail::isLtiModel(z)) {
            const auto io = detail::ltiIoDims(z);
            const Value vFlag[] = {Value::fromString("v", mr)};
            const auto optSlice = (io.ny == 1u && io.nu == 1u)
                ? keel::ArrayRef<Value>(vFlag, 1u) : keel::ArrayRef<Value>{};
            auto [zv, pv, kv] = zpkdata<3>(z, optSlice, mr);
            return buildZpkCore(zv, pv, kv, detail::ltiSampleTime(z), mr);
        }
        Value emptyVec = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return buildZpkCore(emptyVec, emptyVec, z, 0.0, mr);
    }
    if (k.isUnset())
        argcheck::checkNargin(2u, 3u, "zpk");
    if (!z.isCell() && !p.isCell() && k.numel() != 1u) {
        throw Error("zpk: scalar gain k is required when z and p are vectors",
                    0, 0, "zpk", "", "numkit:zpk:gainSize");
    }
    return buildZpkCore(z, p, k, detail::validateSampleTime(ts, "zpk", 0.0), mr);
}

Value ss(const Value &a, const Value &b, const Value &c, const Value &d,
         const Value &ts, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (a.isUnset()) {
        Value s = detail::taggedLtiStruct("ss", 0.0, mr);
        structs::fieldMut(s, "A") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "B") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "C") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "D") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return detail::wrapLtiObject("ss", keel::move(s), mr);
    }
    if (b.isUnset()) {
        if (detail::isLtiModel(a)) {
            auto [ao, bo, co, doOut] = ssdata<4>(a, {}, mr);
            return buildSsCore(ao, bo, co, doOut, detail::ltiSampleTime(a), mr);
        }
        const Value dm = copyNumericMat(ssMatArg(a, "ss", "D", mr), mr);
        return buildSsCore(Value::matrix(0u, 0u, ValueType::DOUBLE, mr),
                           Value::matrix(0u, dm.dims().cols(), ValueType::DOUBLE, mr),
                           Value::matrix(dm.dims().rows(), 0u, ValueType::DOUBLE, mr),
                           dm, 0.0, mr);
    }
    if (c.isUnset()) argcheck::checkNargin(2u, 4u, "ss");
    if (d.isUnset()) argcheck::checkNargin(3u, 4u, "ss");
    return buildSsCore(a, b, c, d, detail::validateSampleTime(ts, "ss", 0.0), mr);
}

Value filt(const Value &num, const Value &den, const Value &ts,
           keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (num.isUnset()) {
        Value s = detail::taggedLtiStruct("tf", -1.0, mr);
        structs::fieldMut(s, "num") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "den") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "variable") = Value::fromString("z^-1", mr);
        return detail::wrapLtiObject("tf", keel::move(s), mr);
    }
    if (den.isUnset())
        return buildTfCore(num, Value::scalar(1.0, mr), -1.0, true, true, mr);
    return buildTfCore(num, den, detail::validateSampleTime(ts, "filt", -1.0), true, true, mr);
}

Value frd(const Value &response, const Value &frequency, const Value &ts,
          keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (response.isUnset()) {
        Value s = detail::taggedLtiStruct("frd", 0.0, mr);
        structs::fieldMut(s, "resp") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        structs::fieldMut(s, "freq") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return detail::wrapLtiObject("frd", keel::move(s), mr);
    }
    if (frequency.isUnset())
        argcheck::checkNargin(1u, 2u, "frd");
    bool tsConsumed = false;
    const keel::String freqUnit = findNvString(ts, opts, "FrequencyUnit", tsConsumed);
    const keel::usize nw = frequency.numel();
    Value fv = Value::forDimsUninit(Dims(nw, 1u), ValueType::DOUBLE, mr);
    coerce::copyAsDouble(frequency, fv.dataMut<keel::f64>());

    Value respVal;
    keel::f64 tsVal = 0.0;
    if (detail::isLtiModel(response)) {
        if (detail::isLtiKind(response, "frd"))
            return response;
        respVal = freqresp(response, fv, {}, mr);
        tsVal = tsConsumed ? detail::ltiSampleTime(response)
                           : detail::validateSampleTime(ts, "frd", detail::ltiSampleTime(response));
    } else {
        tsVal = tsConsumed ? 0.0 : detail::validateSampleTime(ts, "frd", 0.0);
        if (response.dims().ndims() >= 3u) {
            if (response.dims().pages() != nw)
                throw Error("frd: 3D response third dimension must match length(frequency)",
                            0, 0, "frd", "", "numkit:frd:size");
            respVal = response;
        } else {
            if (response.numel() != nw)
                throw Error("frd: response and frequency must have the same length",
                            0, 0, "frd", "", "numkit:frd:size");
            const Dims d3(1u, 1u, nw);
            if (response.isComplex()) {
                respVal = Value::forDimsUninit(d3, ValueType::COMPLEX, mr);
                coerce::copyAsComplex(response, respVal.dataMut<keel::c64>());
            } else {
                respVal = Value::forDimsUninit(d3, ValueType::DOUBLE, mr);
                coerce::copyAsDouble(response, respVal.dataMut<keel::f64>());
            }
        }
    }

    Value s = detail::taggedLtiStruct("frd", tsVal, mr);
    structs::fieldMut(s, "resp") = keel::move(respVal);
    structs::fieldMut(s, "freq") = keel::move(fv);
    if (!freqUnit.empty())
        structs::fieldMut(s, "FrequencyUnit") = Value::fromString(freqUnit.as_ref(), mr);
    return detail::wrapLtiObject("frd", keel::move(s), mr);
}

} // namespace numkit::control

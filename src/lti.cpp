// LTI system constructors: tf, zpk, ss, filt, frd.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/complex.h>

namespace numkit::control {

namespace {

Value rowVec(const Value &v, keel::Allocator *mr)
{
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        return Value::fromRow(v.viewComplex(scratch), mr);
    }
    Value r = Value::forDimsUninit(Dims(1u, n), ValueType::DOUBLE, mr);
    v.copyAsDouble(r.doubleDataMut());
    return r;
}

Value tfCoeffArg(const Value &v, const char *fn, const char *argName,
                 bool broadNum, keel::Allocator *mr)
{
    const Value u = v.unwrapSingletonCells();
    const ValueType t = u.type();
    if (u.isCell())
        throw Error(keel::format("{}: input ({}) uses the cell (MIMO) coefficient form — only SISO models are supported in this build.",
                                 fn, argName),
                    0, 0, fn, "", keel::format("numkit:{}:mimoUnsupported", fn));
    if (u.numel() == 0u)
        throw Error(keel::format("{}: input ({}) must not be empty (got a {} {} array).",
                                 fn, argName, u.shapeString(), mtypeName(t)),
                    0, 0, fn, "", keel::format("numkit:{}:{}", fn, argName));
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return u;
    const bool numericCoercible = (t == ValueType::SINGLE || t == ValueType::COMPLEX_SINGLE || isIntegerType(t));
    if (numericCoercible || (broadNum && (t == ValueType::LOGICAL
                                          || t == ValueType::CHAR
                                          || t == ValueType::STRING)))
        return numkit::toDoubleMatrixWithStringCodes(u, mr);
    throw Error(keel::format("{}: input ({}) must be a numeric or complex coefficient vector (got a {} {} array).",
                             fn, argName, u.shapeString(), mtypeName(t)),
                0, 0, fn, "", keel::format("numkit:{}:inputType", fn));
}

bool buildMimoCellTf(const Value &num, const Value &den, const char *fn,
                     bool broadNum, Value &numOut, Value &denOut,
                     keel::Allocator *mr)
{
    const Value uNum = num.unwrapSingletonCells();
    const Value uDen = den.unwrapSingletonCells();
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

    numOut = Value::cellFromGrid(r, c, mr, [&](keel::usize row, keel::usize col) {
        const keel::usize idx = col * r + row;
        const Value &ni = uNum.isCell() ? uNum.cellAt(idx) : uNum;
        return rowVec(tfCoeffArg(ni, fn, "num", broadNum, mr), mr);
    });
    denOut = Value::cellFromGrid(r, c, mr, [&](keel::usize row, keel::usize col) {
        const keel::usize idx = col * r + row;
        const Value &di = uDen.isCell() ? uDen.cellAt(idx) : uDen;
        return rowVec(tfCoeffArg(di, fn, "den", false, mr), mr);
    });
    return true;
}

Value ssMatArg(const Value &m, const char *fn, const char *argName, keel::Allocator *mr)
{
    const ValueType t = m.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return m;
    if (t == ValueType::SINGLE || t == ValueType::COMPLEX_SINGLE || isIntegerType(t))
        return numkit::toDoubleMatrixWithStringCodes(m, mr);
    throw Error(keel::format("{}: input ({}) must be a numeric or complex matrix (got a {} {} array).",
                             fn, argName, m.shapeString(), mtypeName(t)),
                0, 0, fn, "", keel::format("numkit:{}:inputType", fn));
}

Value expandScalarBlock(const Value &m, keel::usize r, keel::usize c, keel::Allocator *mr)
{
    if (m.numel() != 1u || (r == 1u && c == 1u) || r == 0u || c == 0u)
        return m;
    if (m.isComplex()) {
        Value out = Value::matrixUninit(r, c, ValueType::COMPLEX, mr);
        keel::fill_n(out.complexDataMut(), r * c, m.toComplexScalar());
        return out;
    }
    Value out = Value::matrixUninit(r, c, ValueType::DOUBLE, mr);
    keel::fill_n(out.doubleDataMut(), r * c, m.toScalar());
    return out;
}

void validateSsBlocks(const Value &a, const Value &b, const Value &c, const Value &d,
                      Value &av, Value &bv, Value &cv, Value &dv, keel::Allocator *mr)
{
    av = ssMatArg(a, "ss", "A", mr);
    bv = ssMatArg(b, "ss", "B", mr);
    cv = ssMatArg(c, "ss", "C", mr);
    dv = ssMatArg(d, "ss", "D", mr);

    const auto blockErr = [&](const char *arg, const Value &v) {
        throw Error(keel::format("ss: input ({}) has shape {}, which is inconsistent with the other A/B/C/D blocks.",
                                 arg, v.shapeString()),
                    0, 0, "ss", "", keel::format("numkit:ss:{}", arg));
    };
    if (av.numel() > 1u && av.dims().rows() != av.dims().cols())
        blockErr("A", av);
    const keel::usize n = (av.numel() == 0u) ? 0u : av.dims().rows();
    const keel::usize m = (bv.numel() == 0u) ? 0u : ((bv.numel() == 1u) ? 1u : bv.dims().cols());
    const keel::usize p = (cv.numel() == 0u) ? 0u : ((cv.numel() == 1u) ? 1u : cv.dims().rows());
    if (bv.numel() > 1u && bv.dims().rows() != n) blockErr("B", bv);
    if (cv.numel() > 1u && cv.dims().cols() != n) blockErr("C", cv);
    if (dv.numel() > 1u && (dv.dims().rows() != p || dv.dims().cols() != m))
        blockErr("D", dv);
    bv = expandScalarBlock(bv, n, m, mr);
    cv = expandScalarBlock(cv, p, n, mr);
    dv = expandScalarBlock(dv, p ? p : 1u, m ? m : 1u, mr);
}

Value copyNumericMat(const Value &m, keel::Allocator *mr)
{
    const keel::usize r = m.dims().rows();
    const keel::usize c = m.dims().cols();
    if (m.isComplex()) {
        Value out = Value::forDimsUninit(Dims(r, c), ValueType::COMPLEX, mr);
        m.copyAsComplex(out.complexDataMut());
        return out;
    }
    Value out = Value::forDimsUninit(Dims(r, c), ValueType::DOUBLE, mr);
    m.copyAsDouble(out.doubleDataMut());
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
        s.field("num") = keel::move(numC);
        s.field("den") = keel::move(denC);
    } else {
        const char *fn = broadNum ? "filt" : "tf";
        numC = tfCoeffArg(num, fn, "num", broadNum, mr);
        denC = tfCoeffArg(den, fn, "den", false, mr);
        s.field("num") = rowVec(numC, mr);
        s.field("den") = rowVec(denC, mr);
    }
    if (addDelayVar)
        s.field("variable") = Value::fromString("z^-1", mr);
    return detail::wrapLtiObject("tf", keel::move(s), mr);
}

Value buildZpkCore(const Value &z, const Value &p, keel::f64 k, keel::f64 ts, keel::Allocator *mr)
{
    Value s = detail::taggedLtiStruct("zpk", ts, mr);
    s.field("z") = rowVec(z, mr);
    s.field("p") = rowVec(p, mr);
    s.field("k") = Value::scalar(k, mr);
    return detail::wrapLtiObject("zpk", keel::move(s), mr);
}

Value buildSsCore(const Value &a, const Value &b, const Value &c, const Value &d,
                  keel::f64 ts, keel::Allocator *mr)
{
    Value av, bv, cv, dv;
    validateSsBlocks(a, b, c, d, av, bv, cv, dv, mr);
    Value s = detail::taggedLtiStruct("ss", ts, mr);
    s.field("A") = copyNumericMat(av, mr);
    s.field("B") = copyNumericMat(bv, mr);
    s.field("C") = copyNumericMat(cv, mr);
    s.field("D") = copyNumericMat(dv, mr);
    return detail::wrapLtiObject("ss", keel::move(s), mr);
}

} // namespace

Value tf(const Value &num, const Value &den, const Value &ts,
         keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    if (num.isUnset()) {
        Value s = detail::taggedLtiStruct("tf", 0.0, mr);
        s.field("num") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("den") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return detail::wrapLtiObject("tf", keel::move(s), mr);
    }
    keel::String var;
    keel::f64 varTs = 0.0;
    if (opts.empty() && tryLtiVariable(num, den, ts, true, var, varTs)) {
        Value numV = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        if (var == "z^-1" || var == "q^-1") {
            numV.doubleDataMut()[0] = 0.0;
            numV.doubleDataMut()[1] = 1.0;
            return buildTfCore(numV, Value::scalar(1.0, mr), varTs, false, true, mr);
        }
        numV.doubleDataMut()[0] = 1.0;
        numV.doubleDataMut()[1] = 0.0;
        return buildTfCore(numV, Value::scalar(1.0, mr), varTs, false, false, mr);
    }
    if (den.isUnset()) {
        if (detail::isLtiModel(num)) {
            const Value &d = detail::ltiStruct(num);
            if (detail::isLtiKind(num, "tf"))
                return num.isObject() ? num : detail::wrapLtiObject("tf", d, mr);
            const Value vFlag[] = {Value::fromString("v", mr)};
            auto [nOut, dOut] = tfdata<2>(num, keel::ArrayRef<Value>(vFlag, 1u), mr);
            return buildTfCore(nOut, dOut, detail::ltiSampleTime(num), false, false, mr);
        }
        return buildTfCore(num, Value::scalar(1.0, mr), 0.0, false, false, mr);
    }
    return buildTfCore(num, den, scalarTsOr(ts, 0.0), false, false, mr);
}

Value zpk(const Value &z, const Value &p, const Value &k, const Value &ts,
          keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    if (z.isUnset()) {
        Value s = detail::taggedLtiStruct("zpk", 0.0, mr);
        s.field("z") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("p") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("k") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return detail::wrapLtiObject("zpk", keel::move(s), mr);
    }
    keel::String var;
    keel::f64 varTs = 0.0;
    if (opts.empty() && k.isUnset() && tryLtiVariable(z, p, ts, false, var, varTs)) {
        return buildZpkCore(Value::scalar(0.0, mr),
                            Value::matrix(0u, 0u, ValueType::DOUBLE, mr),
                            1.0, varTs, mr);
    }
    if (p.isUnset()) {
        if (detail::isLtiModel(z)) {
            const Value vFlag[] = {Value::fromString("v", mr)};
            auto [zv, pv, kv] = zpkdata<3>(z, keel::ArrayRef<Value>(vFlag, 1u), mr);
            return buildZpkCore(zv, pv, kv.toScalar(), detail::ltiSampleTime(z), mr);
        }
        return buildZpkCore(Value::matrix(0u, 0u, ValueType::DOUBLE, mr),
                            Value::matrix(0u, 0u, ValueType::DOUBLE, mr),
                            z.toScalar(), 0.0, mr);
    }
    if (k.isUnset())
        argcheck::checkNargin(2u, 3u, "zpk");
    return buildZpkCore(z, p, k.toScalar(), scalarTsOr(ts, 0.0), mr);
}

Value ss(const Value &a, const Value &b, const Value &c, const Value &d,
         const Value &ts, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    if (a.isUnset()) {
        Value s = detail::taggedLtiStruct("ss", 0.0, mr);
        s.field("A") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("B") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("C") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("D") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return detail::wrapLtiObject("ss", keel::move(s), mr);
    }
    if (b.isUnset()) {
        if (detail::isLtiModel(a)) {
            auto [ao, bo, co, doOut] = ssdata<4>(a, {}, mr);
            return buildSsCore(ao, bo, co, doOut, detail::ltiSampleTime(a), mr);
        }
        Value emptyMat = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return buildSsCore(emptyMat, emptyMat, emptyMat, a, 0.0, mr);
    }
    if (c.isUnset()) argcheck::checkNargin(2u, 4u, "ss");
    if (d.isUnset()) argcheck::checkNargin(3u, 4u, "ss");
    return buildSsCore(a, b, c, d, scalarTsOr(ts, 0.0), mr);
}

Value filt(const Value &num, const Value &den, const Value &ts,
           keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    if (num.isUnset()) {
        Value s = detail::taggedLtiStruct("tf", -1.0, mr);
        s.field("num") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("den") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("variable") = Value::fromString("z^-1", mr);
        return detail::wrapLtiObject("tf", keel::move(s), mr);
    }
    if (den.isUnset())
        return buildTfCore(num, Value::scalar(1.0, mr), -1.0, true, true, mr);
    return buildTfCore(num, den, scalarTsOr(ts, -1.0), true, true, mr);
}

Value frd(const Value &response, const Value &frequency, const Value &ts,
          keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    if (response.isUnset()) {
        Value s = detail::taggedLtiStruct("frd", 0.0, mr);
        s.field("resp") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        s.field("freq") = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return detail::wrapLtiObject("frd", keel::move(s), mr);
    }
    if (frequency.isUnset())
        argcheck::checkNargin(1u, 2u, "frd");
    if (response.numel() != frequency.numel())
        throw Error("frd: response and frequency must have the same length",
                    0, 0, "frd", "", "numkit:frd:size");
    Value s = detail::taggedLtiStruct("frd", scalarTsOr(ts, 0.0), mr);
    const keel::usize n = frequency.numel();
    if (response.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        s.field("resp") = Value::fromCol(response.viewComplex(scratch), mr);
    } else {
        Value rv = Value::forDimsUninit(Dims(n, 1u), ValueType::DOUBLE, mr);
        response.copyAsDouble(rv.doubleDataMut());
        s.field("resp") = keel::move(rv);
    }
    Value fv = Value::forDimsUninit(Dims(n, 1u), ValueType::DOUBLE, mr);
    frequency.copyAsDouble(fv.doubleDataMut());
    s.field("freq") = keel::move(fv);
    return detail::wrapLtiObject("frd", keel::move(s), mr);
}

} // namespace numkit::control

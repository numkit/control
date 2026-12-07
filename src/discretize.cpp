// Sample-time conversions: c2d and d2c.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <stem/control.h>

#include <numkit/builtin/polyfun.hpp>

namespace numkit::control {

namespace {

keel::String parseMethodString(const Value &v)
{
    if (v.isUnset() || v.isEmpty()) return {};
    if (!v.isChar() && !v.isString())
        throw Error("control discretize: expected a string method",
                    0, 0, "discretize", "", "numkit:discretize:type");
    return v.toString();
}

Value packDiscretized(keel::ArrayRef<keel::f64> ad, keel::ArrayRef<keel::f64> bd,
                      keel::ArrayRef<keel::f64> cd, keel::f64 dd, keel::usize n,
                      keel::f64 ts, keel::StringRef origKind, keel::Allocator *mr)
{
    Value av = Value::fromMdRef(keel::MatRef<keel::f64>(ad, n, n), mr);
    Value bv = Value::fromMdRef(keel::MatRef<keel::f64>(bd, n, 1u), mr);
    Value cv = Value::fromMdRef(keel::MatRef<keel::f64>(cd, 1u, n), mr);
    Value dv = Value::scalar(dd, mr);

    if (origKind == "ss")
        return ss(av, bv, cv, dv, Value::scalar(ts, mr), {}, mr);
    auto [numV, denV] = ss2tf<2>(av, bv, cv, dv, Value(), mr);
    if (origKind == "tf")
        return tf(numV, denV, Value::scalar(ts, mr), {}, mr);
    if (origKind == "zpk") {
        Value zv = numkit::builtin::roots(numV, mr);
        Value pv = numkit::builtin::roots(denV, mr);
        const auto numArr = numV.toDoubleArray(mr);
        const auto denArr = denV.toDoubleArray(mr);
        const auto numTrim = stem::control::poly_strip_leading(numArr.as_ref());
        const auto denTrim = stem::control::poly_strip_leading(denArr.as_ref());
        const keel::f64 k = (!numTrim.empty() && !denTrim.empty() && denTrim[0] != 0.0)
                          ? numTrim[0] / denTrim[0] : 0.0;
        return zpk(zv, pv, Value::scalar(k, mr), Value::scalar(ts, mr), {}, mr);
    }
    return ss(av, bv, cv, dv, Value::scalar(ts, mr), {}, mr);
}

void validateC2d(const Value &sys, keel::f64 ts, keel::StringRef method)
{
    if (ts <= 0.0)
        throw Error("c2d: Ts must be positive", 0, 0, "c2d", "", "numkit:c2d:Ts");
    if (!detail::isLtiKind(sys, "ss") && !detail::isLtiKind(sys, "tf") && !detail::isLtiKind(sys, "zpk"))
        throw Error("c2d/d2c: expected an LTI struct (tf/zpk/ss)",
                    0, 0, "discretize", "", "numkit:control:kind");
    if (detail::ltiSampleTime(sys) > 0.0)
        throw Error("c2d: input system is already discrete (Ts > 0)",
                    0, 0, "c2d", "", "numkit:c2d:already_discrete");
    if (!method.empty() && method != "zoh" && method != "foh"
        && method != "tustin" && method != "tutsin" && method != "bilinear")
        throw Error("c2d: method must be 'zoh', 'foh', or 'tustin'",
                    0, 0, "c2d", "", "numkit:c2d:method");
}

void validateD2c(const Value &sys, keel::StringRef method)
{
    if (!detail::isLtiKind(sys, "ss") && !detail::isLtiKind(sys, "tf") && !detail::isLtiKind(sys, "zpk"))
        throw Error("c2d/d2c: expected an LTI struct (tf/zpk/ss)",
                    0, 0, "discretize", "", "numkit:control:kind");
    if (detail::ltiSampleTime(sys) <= 0.0)
        throw Error("d2c: input system is already continuous (Ts == 0)",
                    0, 0, "d2c", "", "numkit:d2c:already_continuous");
    const bool isZoh = method.empty() || method == "zoh";
    const bool isTustin = method == "tustin" || method == "bilinear";
    if (!isZoh && !isTustin)
        throw Error("d2c: method must be 'zoh' or 'tustin'",
                    0, 0, "d2c", "", "numkit:d2c:method");
}

Value c2dMimoSs(const Value &sys, keel::f64 ts, keel::StringRef method, keel::Allocator *mr)
{
    const Value &sd = detail::ltiStruct(sys);
    const Value &av = sd.field("A");
    const Value &bv = sd.field("B");
    const Value &cv = sd.field("C");
    const Value &dv = sd.field("D");
    const keel::usize n = av.dims().rows();
    const keel::usize nu = bv.dims().cols();
    const keel::usize ny = cv.dims().rows();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto aArr = av.viewDouble(scratch);
    const auto bArr = bv.viewDouble(scratch);
    const auto cArr = cv.viewDouble(scratch);
    keel::Array<keel::f64> dArr(ny * nu, 0.0, mr);
    if (dv.numel() == ny * nu && ny > 0u && nu > 0u)
        dv.copyAsDouble(dArr.data());
    else if (dv.numel() == 1u && ny > 0u && nu > 0u)
        keel::fill_n(dArr.data(), ny * nu, dv.toScalar());

    keel::Array<keel::f64> ad(n * n, 0.0, mr);
    keel::Array<keel::f64> bd(n * nu, 0.0, mr);
    keel::Array<keel::f64> cd(ny * n, 0.0, mr);
    keel::Array<keel::f64> dd(ny * nu, 0.0, mr);
    Value gVal = Value::eye(n, n + nu, ValueType::DOUBLE, mr);
    keel::MutArrayRef<keel::f64> gRef(gVal.doubleDataMut(), n * (n + nu));

    if (method.empty() || method == "zoh") {
        if (n > 0u && nu > 0u) {
            (void)stem::control::c2d_zoh(
                keel::MatRef<keel::f64>(aArr, n, n),
                keel::MatRef<keel::f64>(bArr, n, nu),
                ts,
                keel::MutMatRef<keel::f64>(ad.as_mut_ref(), n, n),
                keel::MutMatRef<keel::f64>(bd.as_mut_ref(), n, nu),
                mr);
        } else if (n > 0u) {
            keel::Array<keel::f64> bZero(n, 0.0, mr);
            keel::Array<keel::f64> bdZero(n, 0.0, mr);
            (void)stem::control::c2d_zoh(
                keel::MatRef<keel::f64>(aArr, n, n),
                keel::MatRef<keel::f64>(bZero.as_ref(), n, 1u),
                ts,
                keel::MutMatRef<keel::f64>(ad.as_mut_ref(), n, n),
                keel::MutMatRef<keel::f64>(bdZero.as_mut_ref(), n, 1u),
                mr);
        }
        if (ny * n > 0u) keel::copy_n(cArr.data(), ny * n, cd.data());
        dd = dArr.clone();
    } else if (n == 0u) {
        dd = dArr.clone();
    } else {
        (void)stem::control::c2d_foh(
            keel::MatRef<keel::f64>(aArr, n, n),
            (nu > 0u) ? keel::MatRef<keel::f64>(bArr, n, nu) : keel::MatRef<keel::f64>{},
            (ny > 0u) ? keel::MatRef<keel::f64>(cArr, ny, n) : keel::MatRef<keel::f64>{},
            (ny > 0u && nu > 0u) ? keel::MatRef<keel::f64>(dArr.as_ref(), ny, nu) : keel::MatRef<keel::f64>{},
            ts,
            keel::MutMatRef<keel::f64>(ad.as_mut_ref(), n, n),
            (nu > 0u) ? keel::MutMatRef<keel::f64>(bd.as_mut_ref(), n, nu) : keel::MutMatRef<keel::f64>{},
            (ny > 0u) ? keel::MutMatRef<keel::f64>(cd.as_mut_ref(), ny, n) : keel::MutMatRef<keel::f64>{},
            (ny > 0u && nu > 0u) ? keel::MutMatRef<keel::f64>(dd.as_mut_ref(), ny, nu) : keel::MutMatRef<keel::f64>{},
            keel::MutMatRef<keel::f64>(gRef, n, n + nu),
            mr);
    }

    Value adV = Value::fromMdRef(keel::MatRef<keel::f64>(ad.as_ref(), n, n), mr);
    Value bdV = Value::fromMdRef(keel::MatRef<keel::f64>(bd.as_ref(), n, nu), mr);
    Value cdV = (method.empty() || method == "zoh")
              ? cv : Value::fromMdRef(keel::MatRef<keel::f64>(cd.as_ref(), ny, n), mr);
    Value ddV = Value::fromMdRef(keel::MatRef<keel::f64>(dd.as_ref(), ny, nu), mr);
    Value res = ss(adV, bdV, cdV, ddV, Value::scalar(ts, mr), {}, mr);
    if (Value *rd = detail::ltiDataMutPtr(res))
        rd->field("G") = keel::move(gVal);
    return res;
}

} // namespace

void c2d(const Value &sys, const Value &tsVal, const Value &methodVal,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!sys.isStruct() && !sys.isObject() && sys.isNumeric()
        && tsVal.isNumeric() && !methodVal.isUnset() && methodVal.isNumeric()) {
        const keel::usize n = sys.dims().rows();
        const keel::usize m = tsVal.dims().cols();
        Value cv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
        Value dv = Value::matrix(1u, m, ValueType::DOUBLE, mr);
        Value sysC = ss(sys, tsVal, cv, dv, Value::scalar(0.0, mr), {}, mr);
        Value sysD = c2d(sysC, methodVal, Value::fromString("zoh", mr), mr);
        const Value &sd = detail::ltiStruct(sysD);
        if (outs.size() >= 1u) outs[0] = sd.field("A");
        if (outs.size() >= 2u) outs[1] = sd.field("B");
        return;
    }

    const keel::f64 ts = tsVal.toScalar();
    const keel::String method = parseMethodString(methodVal);
    validateC2d(sys, ts, method.as_ref());

    Value res;
    if (detail::isLtiKind(sys, "ss") && (method.empty() || method == "zoh" || method == "foh")) {
        res = c2dMimoSs(sys, ts, method.as_ref(), mr);
    } else {
        const detail::SisoSsData s = detail::extractSisoSs(sys, "c2d", mr);
        keel::Array<keel::f64> ad(s.n * s.n, 0.0, mr);
        keel::Array<keel::f64> bd(s.n, 0.0, mr);
        keel::Array<keel::f64> cd(s.n, 0.0, mr);
        keel::f64 dd = s.d;
        const keel::f64 dIn[1] = {s.d};
        keel::f64 dOut[1] = {s.d};

        if (method.empty() || method == "zoh") {
            if (s.n > 0u) {
                (void)stem::control::c2d_zoh(
                    keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n),
                    keel::MatRef<keel::f64>(s.b.as_ref(), s.n, 1u),
                    ts,
                    keel::MutMatRef<keel::f64>(ad.as_mut_ref(), s.n, s.n),
                    keel::MutMatRef<keel::f64>(bd.as_mut_ref(), s.n, 1u),
                    mr);
            }
            cd = s.c.clone();
        } else if (method == "tustin" || method == "tutsin" || method == "bilinear") {
            if (s.n > 0u) {
                if (!stem::control::c2d_tustin(
                        keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n),
                        keel::MatRef<keel::f64>(s.b.as_ref(), s.n, 1u),
                        keel::MatRef<keel::f64>(s.c.as_ref(), 1u, s.n),
                        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(dIn, 1u), 1u, 1u),
                        ts,
                        keel::MutMatRef<keel::f64>(ad.as_mut_ref(), s.n, s.n),
                        keel::MutMatRef<keel::f64>(bd.as_mut_ref(), s.n, 1u),
                        keel::MutMatRef<keel::f64>(cd.as_mut_ref(), 1u, s.n),
                        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(dOut, 1u), 1u, 1u),
                        mr).is_ok()) {
                    throw Error("c2d (tustin): I - A*Ts/2 is singular", 0, 0, "c2d", "", "numkit:c2d:singular");
                }
                dd = dOut[0];
            }
        } else {
            if (s.n > 0u) {
                (void)stem::control::c2d_foh(
                    keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n),
                    keel::MatRef<keel::f64>(s.b.as_ref(), s.n, 1u),
                    keel::MatRef<keel::f64>(s.c.as_ref(), 1u, s.n),
                    keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(dIn, 1u), 1u, 1u),
                    ts,
                    keel::MutMatRef<keel::f64>(ad.as_mut_ref(), s.n, s.n),
                    keel::MutMatRef<keel::f64>(bd.as_mut_ref(), s.n, 1u),
                    keel::MutMatRef<keel::f64>(cd.as_mut_ref(), 1u, s.n),
                    keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(dOut, 1u), 1u, 1u),
                    {}, mr);
                dd = dOut[0];
            }
        }
        const keel::String k = detail::ltiKindOf(sys);
        const keel::StringRef origKind = !k.empty() ? k.as_ref() : keel::StringRef("ss");
        res = packDiscretized(ad.as_ref(), bd.as_ref(), cd.as_ref(), dd, s.n, ts, origKind, mr);
    }

    if (outs.size() >= 2u) {
        outs[1] = (detail::isLtiModel(res) && detail::ltiStruct(res).hasField("G"))
                  ? detail::ltiStruct(res).field("G")
                  : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    }
    if (outs.size() >= 1u) outs[0] = keel::move(res);
}

Value d2c(const Value &sys, const Value &methodVal, const Value &opt, keel::Allocator *mr)
{
    (void)opt;
    const keel::String method = parseMethodString(methodVal);
    validateD2c(sys, method.as_ref());
    const detail::SisoSsData s = detail::extractSisoSs(sys, "d2c", mr);
    const bool isZoh = method.empty() || method == "zoh";
    const keel::String k = detail::ltiKindOf(sys);
    const keel::StringRef origKind = !k.empty() ? k.as_ref() : keel::StringRef("ss");

    if (s.n == 0u)
        return packDiscretized({}, {}, {}, s.d, 0u, 0.0, origKind, mr);

    if (isZoh) {
        const auto res = stem::control::d2c_zoh(
            keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n),
            s.b.as_ref(), s.c.as_ref(), s.d, s.ts, mr);
        if (!res.is_ok())
            throw Error("d2c (zoh): matrix logarithm failed (singular or zero pole)",
                        0, 0, "d2c", "", "numkit:d2c:singular");
        return packDiscretized(res->a.as_ref(), res->b.as_ref(), res->c.as_ref(), res->d,
                               res->n, 0.0, origKind, mr);
    }

    const auto res = stem::control::d2c_tustin(
        keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n),
        s.b.as_ref(), s.c.as_ref(), s.d, s.ts, mr);
    if (!res.is_ok())
        throw Error("d2c (tustin): A_d + I is singular", 0, 0, "d2c", "", "numkit:d2c:singular");
    return packDiscretized(res->a.as_ref(), res->b.as_ref(), res->c.as_ref(), res->d,
                           res->n, 0.0, origKind, mr);
}

} // namespace numkit::control

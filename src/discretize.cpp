// Sample-time conversions: c2d and d2c.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <stem/control.h>
#include <keel/core.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

keel::String parseMethodString(const Value &v)
{
    if (v.isUnset() || v.isEmpty()) return {};
    if (!v.isText())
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
        Value zv = detail::polyRoots(numV, mr);
        Value pv = detail::polyRoots(denV, mr);
        const auto numArr = coerce::toDoubleArray(numV, mr);
        const auto denArr = coerce::toDoubleArray(denV, mr);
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
        && method != "tustin" && method != "tutsin" && method != "bilinear"
        && method != "matched") {
        throw Error("c2d: method must be 'zoh', 'foh', 'tustin', or 'matched'",
                    0, 0, "c2d", "", "numkit:c2d:method");
    }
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
    const bool isMatched = method == "matched";
    if (!isZoh && !isTustin && !isMatched)
        throw Error("d2c: method must be 'zoh', 'tustin', or 'matched'",
                    0, 0, "d2c", "", "numkit:d2c:method");
}

Value packMimoDiscretized(keel::ArrayRef<keel::f64> ad, keel::ArrayRef<keel::f64> bd,
                          keel::ArrayRef<keel::f64> cd, keel::ArrayRef<keel::f64> dd,
                          keel::usize n, keel::usize ny, keel::usize nu, keel::f64 ts,
                          const Value *gVal, keel::Allocator *mr)
{
    Value adV = Value::fromMdRef(keel::MatRef<keel::f64>(ad, n, n), mr);
    Value bdV = Value::fromMdRef(keel::MatRef<keel::f64>(bd, n, nu), mr);
    Value cdV = Value::fromMdRef(keel::MatRef<keel::f64>(cd, ny, n), mr);
    Value ddV = Value::fromMdRef(keel::MatRef<keel::f64>(dd, ny, nu), mr);
    Value res = ss(adV, bdV, cdV, ddV, Value::scalar(ts, mr), {}, mr);
    if (gVal) {
        if (Value *rd = detail::ltiDataMutPtr(res))
            structs::fieldMut(*rd, "G") = *gVal;
    }
    return res;
}

Value c2dMimoSs(const Value &sys, keel::f64 ts, keel::StringRef method, keel::Allocator *mr)
{
    const auto m = detail::extractMimoSs(sys, "c2d", false, mr);
    const keel::usize n = m.n, nu = m.nu, ny = m.ny;
    keel::Array<keel::f64> ad(n * n, 0.0, mr);
    keel::Array<keel::f64> bd(n * nu, 0.0, mr);
    keel::Array<keel::f64> cd(ny * n, 0.0, mr);
    keel::Array<keel::f64> dd(ny * nu, 0.0, mr);
    Value gVal = createEye(n, n + nu, ValueType::DOUBLE, mr);
    keel::MutArrayRef<keel::f64> gRef(gVal.dataMut<keel::f64>(), n * (n + nu));

    if (method.empty() || method == "zoh") {
        if (n > 0u && nu > 0u) {
            keel::discard(stem::control::c2d_zoh(
                keel::MatRef<keel::f64>(m.a.as_ref(), n, n),
                keel::MatRef<keel::f64>(m.b.as_ref(), n, nu),
                ts,
                keel::MutMatRef<keel::f64>(ad.as_mut_ref(), n, n),
                keel::MutMatRef<keel::f64>(bd.as_mut_ref(), n, nu),
                mr));
        } else if (n > 0u) {
            keel::Array<keel::f64> bZero(n, 0.0, mr);
            keel::Array<keel::f64> bdZero(n, 0.0, mr);
            keel::discard(stem::control::c2d_zoh(
                keel::MatRef<keel::f64>(m.a.as_ref(), n, n),
                keel::MatRef<keel::f64>(bZero.as_ref(), n, 1u),
                ts,
                keel::MutMatRef<keel::f64>(ad.as_mut_ref(), n, n),
                keel::MutMatRef<keel::f64>(bdZero.as_mut_ref(), n, 1u),
                mr));
        }
        if (ny * n > 0u) keel::copy_n(m.c.data(), ny * n, cd.data());
        dd = m.d.clone();
    } else if (n == 0u) {
        dd = m.d.clone();
    } else if (method == "tustin" || method == "tutsin" || method == "bilinear") {
        if (!stem::control::c2d_tustin(
                keel::MatRef<keel::f64>(m.a.as_ref(), n, n),
                (nu > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), n, nu) : keel::MatRef<keel::f64>{},
                (ny > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), ny, n) : keel::MatRef<keel::f64>{},
                (ny > 0u && nu > 0u) ? keel::MatRef<keel::f64>(m.d.as_ref(), ny, nu) : keel::MatRef<keel::f64>{},
                ts,
                keel::MutMatRef<keel::f64>(ad.as_mut_ref(), n, n),
                (nu > 0u) ? keel::MutMatRef<keel::f64>(bd.as_mut_ref(), n, nu) : keel::MutMatRef<keel::f64>{},
                (ny > 0u) ? keel::MutMatRef<keel::f64>(cd.as_mut_ref(), ny, n) : keel::MutMatRef<keel::f64>{},
                (ny > 0u && nu > 0u) ? keel::MutMatRef<keel::f64>(dd.as_mut_ref(), ny, nu) : keel::MutMatRef<keel::f64>{},
                mr).is_ok()) {
            throw Error("c2d (tustin): I - A*Ts/2 is singular", 0, 0, "c2d", "", "numkit:c2d:singular");
        }
    } else {
        keel::discard(stem::control::c2d_foh(
            keel::MatRef<keel::f64>(m.a.as_ref(), n, n),
            (nu > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), n, nu) : keel::MatRef<keel::f64>{},
            (ny > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), ny, n) : keel::MatRef<keel::f64>{},
            (ny > 0u && nu > 0u) ? keel::MatRef<keel::f64>(m.d.as_ref(), ny, nu) : keel::MatRef<keel::f64>{},
            ts,
            keel::MutMatRef<keel::f64>(ad.as_mut_ref(), n, n),
            (nu > 0u) ? keel::MutMatRef<keel::f64>(bd.as_mut_ref(), n, nu) : keel::MutMatRef<keel::f64>{},
            (ny > 0u) ? keel::MutMatRef<keel::f64>(cd.as_mut_ref(), ny, n) : keel::MutMatRef<keel::f64>{},
            (ny > 0u && nu > 0u) ? keel::MutMatRef<keel::f64>(dd.as_mut_ref(), ny, nu) : keel::MutMatRef<keel::f64>{},
            keel::MutMatRef<keel::f64>(gRef, n, n + nu),
            mr));
    }

    return packMimoDiscretized(ad.as_ref(), bd.as_ref(), cd.as_ref(), dd.as_ref(),
                               n, ny, nu, ts, &gVal, mr);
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
        if (outs.size() >= 1u) outs[0] = structs::field(sd, "A");
        if (outs.size() >= 2u) outs[1] = structs::field(sd, "B");
        return;
    }

    const keel::f64 ts = tsVal.toScalar();
    const keel::String method = parseMethodString(methodVal);
    validateC2d(sys, ts, method.as_ref());

    const auto io = detail::ltiIoDims(sys);
    const keel::StringRef k = detail::ltiKindOf(sys);
    const keel::StringRef origKind = !k.empty() ? k : keel::StringRef("ss");

    Value res;
    if (method == "matched") {
        if (io.ny != 1u || io.nu != 1u)
            throw Error("c2d (matched): only SISO models supported", 0, 0, "c2d", "", "numkit:c2d:mimo");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto [num, den] = detail::extractOpenLoopNumDen(sys, "c2d", scratch.allocator());
        const auto mres = stem::control::c2d_matched(num.as_ref(), den.as_ref(), ts, scratch.allocator());
        if (!mres.is_ok())
            throw Error("c2d (matched): failed to match poles/zeros", 0, 0, "c2d", "", "numkit:c2d:matched");
        Value tfVal = tf(fromRow(mres->num.as_ref(), mr), fromRow(mres->den.as_ref(), mr),
                         Value::scalar(ts, mr), {}, mr);
        res = (origKind == "zpk") ? zpk(tfVal, Value(), Value(), Value(), {}, mr)
            : (origKind == "ss" ? ss(tfVal, Value(), Value(), Value(), Value(), {}, mr) : tfVal);
    } else if (io.ny > 1u || io.nu > 1u
               || (detail::isLtiKind(sys, "ss") && (method.empty() || method == "zoh" || method == "foh"))) {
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
                keel::discard(stem::control::c2d_zoh(
                    keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n),
                    keel::MatRef<keel::f64>(s.b.as_ref(), s.n, 1u),
                    ts,
                    keel::MutMatRef<keel::f64>(ad.as_mut_ref(), s.n, s.n),
                    keel::MutMatRef<keel::f64>(bd.as_mut_ref(), s.n, 1u),
                    mr));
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
                keel::discard(stem::control::c2d_foh(
                    keel::MatRef<keel::f64>(s.a.as_ref(), s.n, s.n),
                    keel::MatRef<keel::f64>(s.b.as_ref(), s.n, 1u),
                    keel::MatRef<keel::f64>(s.c.as_ref(), 1u, s.n),
                    keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(dIn, 1u), 1u, 1u),
                    ts,
                    keel::MutMatRef<keel::f64>(ad.as_mut_ref(), s.n, s.n),
                    keel::MutMatRef<keel::f64>(bd.as_mut_ref(), s.n, 1u),
                    keel::MutMatRef<keel::f64>(cd.as_mut_ref(), 1u, s.n),
                    keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(dOut, 1u), 1u, 1u),
                    {}, mr));
                dd = dOut[0];
            }
        }
        res = packDiscretized(ad.as_ref(), bd.as_ref(), cd.as_ref(), dd, s.n, ts, origKind, mr);
    }

    if (outs.size() >= 2u) {
        outs[1] = (detail::isLtiModel(res) && structs::hasField(detail::ltiStruct(res), "G"))
                  ? structs::field(detail::ltiStruct(res), "G")
                  : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    }
    if (outs.size() >= 1u) outs[0] = keel::move(res);
}

Value d2c(const Value &sys, const Value &methodVal, const Value &opt, keel::Allocator *mr)
{
    keel::unused(opt);
    const keel::String method = parseMethodString(methodVal);
    validateD2c(sys, method.as_ref());
    const keel::f64 ts = detail::ltiSampleTime(sys);
    const auto io = detail::ltiIoDims(sys);
    const keel::StringRef k = detail::ltiKindOf(sys);
    const keel::StringRef origKind = !k.empty() ? k : keel::StringRef("ss");

    if (method == "matched") {
        if (io.ny != 1u || io.nu != 1u)
            throw Error("d2c (matched): only SISO models supported", 0, 0, "d2c", "", "numkit:d2c:mimo");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto [num, den] = detail::extractOpenLoopNumDen(sys, "d2c", scratch.allocator());
        const auto mres = stem::control::d2c_matched(num.as_ref(), den.as_ref(), ts, scratch.allocator());
        if (!mres.is_ok())
            throw Error("d2c (matched): failed to convert poles/zeros (negative real pole or origin pole)",
                        0, 0, "d2c", "", "numkit:d2c:singular");
        Value tfVal = tf(fromRow(mres->num.as_ref(), mr), fromRow(mres->den.as_ref(), mr),
                         Value::scalar(0.0, mr), {}, mr);
        if (origKind == "zpk") return zpk(tfVal, Value(), Value(), Value(), {}, mr);
        if (origKind == "ss") return ss(tfVal, Value(), Value(), Value(), Value(), {}, mr);
        return tfVal;
    }

    const bool isZoh = method.empty() || method == "zoh";
    if (io.ny > 1u || io.nu > 1u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto m = detail::extractMimoSs(sys, "d2c", false, scratch.allocator());
        if (m.n == 0u) {
            return packMimoDiscretized({}, {}, {}, m.d.as_ref(), 0u, m.ny, m.nu, 0.0, nullptr, mr);
        }
        const auto aRef = keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n);
        const auto bRef = (m.nu > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu) : keel::MatRef<keel::f64>{};
        const auto cRef = (m.ny > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n) : keel::MatRef<keel::f64>{};
        const auto dRef = (m.ny > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.d.as_ref(), m.ny, m.nu) : keel::MatRef<keel::f64>{};
        const auto res = isZoh
            ? stem::control::d2c_zoh_mimo(aRef, bRef, cRef, dRef, ts, mr)
            : stem::control::d2c_tustin_mimo(aRef, bRef, cRef, dRef, ts, mr);
        if (!res.is_ok())
            throw Error("d2c: discrete-to-continuous MIMO conversion failed (singular)", 0, 0, "d2c", "", "numkit:d2c:singular");
        return packMimoDiscretized(res->a.as_ref(), res->b.as_ref(), res->c.as_ref(), res->d.as_ref(),
                                   res->n, res->ny, res->nu, 0.0, nullptr, mr);
    }

    const detail::SisoSsData s = detail::extractSisoSs(sys, "d2c", mr);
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

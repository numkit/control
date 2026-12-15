// LTI model predicates and analytic properties.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <keel/complex.h>
#include <stem/control.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control {

namespace {

keel::Array<keel::f64> charPoly(const Value &a, keel::Allocator *mr)
{
    const keel::usize n = a.dims().rows();
    if (n == 0u)
        return keel::Array<keel::f64>(1u, 1.0, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> coeff(n + 1u, 0.0, mr);
    keel::discard(stem::control::char_poly(
        keel::MatRef<keel::f64>(coerce::viewDouble(a, scratch), n, n),
        coeff.as_mut_ref(),
        scratch.allocator()));
    return coeff;
}

Value toColVec(const Value &v, keel::Allocator *mr)
{
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        return fromCol(coerce::viewComplex(v, scratch), mr);
    }
    Value col = Value::forDimsUninit(Dims(n, 1u), ValueType::DOUBLE, mr);
    coerce::copyAsDouble(v, col.dataMut<keel::f64>());
    return col;
}

Value polesOf(const Value &sys, keel::Allocator *mr)
{
    if (detail::isLtiModel(sys)) {
        const auto io = detail::ltiIoDims(sys);
        if (io.ny > 1u || io.nu > 1u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto m = detail::extractMimoSs(sys, "pole", false, scratch.allocator());
            if (m.n == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
            keel::Array<keel::f64> coeff(m.n + 1u, 0.0, scratch.allocator());
            keel::discard(stem::control::char_poly(
                keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n),
                coeff.as_mut_ref(), scratch.allocator()));
            return detail::polyRoots(fromRow(coeff.as_ref(), scratch.allocator()), mr);
        }
        const Value &d = detail::ltiStruct(sys);
        if (detail::isLtiKind(sys, "tf")) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            auto [na, da] = detail::tfChannelNumDenPositive(
                d, structs::field(d, "num"), structs::field(d, "den"), scratch.allocator());
            keel::unused(na);
            return detail::polyRoots(fromRow(da.as_ref(), scratch.allocator()), mr);
        }
        if (detail::isLtiKind(sys, "zpk"))
            return toColVec(structs::field(d, "p"), mr);
        if (detail::isLtiKind(sys, "ss")) {
            const auto cp = charPoly(structs::field(d, "A"), mr);
            return detail::polyRoots(fromRow(cp.as_ref(), mr), mr);
        }
    }
    if ((sys.isNumeric() || sys.isComplex()) && !sys.isObject()
        && sys.dims().rows() == sys.dims().cols()) {
        const auto cp = charPoly(sys, mr);
        return detail::polyRoots(fromRow(cp.as_ref(), mr), mr);
    }
    throw Error("expected an LTI model (tf/zpk/ss)", 0, 0, "lti", "", "numkit:lti:kind");
}

Value zerosOf(const Value &sys, keel::Allocator *mr, keel::f64 *gainOut = nullptr)
{
    const Value &d = detail::ltiStruct(sys);
    if (detail::isLtiKind(sys, "tf")) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto [na, da] = detail::tfChannelNumDenPositive(d, structs::field(d, "num"), structs::field(d, "den"), scratch.allocator());
        const Value nv = fromRow(na.as_ref(), scratch.allocator());
        if (gainOut) {
            const auto ns = stem::control::poly_strip_leading(na.as_ref());
            const auto ds = stem::control::poly_strip_leading(da.as_ref());
            *gainOut = (ns.empty() || ds.empty() || ds[0] == 0.0) ? 0.0 : (ns[0] / ds[0]);
        }
        return detail::polyRoots(nv, mr);
    }
    if (detail::isLtiKind(sys, "zpk")) {
        if (gainOut)
            *gainOut = structs::field(d, "k").toScalar();
        return toColVec(structs::field(d, "z"), mr);
    }
    if (detail::isLtiKind(sys, "ss")) {
        const Value &av = structs::field(d, "A");
        const Value &bv = structs::field(d, "B");
        const Value &cv = structs::field(d, "C");
        const Value &dv = structs::field(d, "D");
        if (bv.dims().cols() != 1u || cv.dims().rows() != 1u) {
            throw Error("zero(sys): MIMO state-space transmission zeros require a generalised eigenvalue solver; not yet implemented in this build.",
                        0, 0, "zero", "", "numkit:zero:miso");
        }
        auto [num, den] = ss2tf<2>(av, bv, cv, dv, Value(), mr);
        if (gainOut) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto ns = stem::control::poly_strip_leading(coerce::viewDouble(num, scratch));
            const auto ds = stem::control::poly_strip_leading(coerce::viewDouble(den, scratch));
            *gainOut = (ns.empty() || ds.empty() || ds[0] == 0.0) ? 0.0 : (ns[0] / ds[0]);
        }
        return detail::polyRoots(num, mr);
    }
    throw Error("expected an LTI struct (tf/zpk/ss)", 0, 0, "lti", "", "numkit:lti:kind");
}

void validatePoleLike(const Value &sys)
{
    if (detail::isLtiKind(sys, "tf") || detail::isLtiKind(sys, "zpk") || detail::isLtiKind(sys, "ss"))
        return;
    if ((sys.isNumeric() || sys.isComplex()) && !sys.isObject()
        && sys.dims().rows() == sys.dims().cols())
        return;
    throw Error("expected an LTI struct (tf/zpk/ss)", 0, 0, "lti", "", "numkit:lti:kind");
}

void validateZeroLike(const Value &sys)
{
    if (detail::isLtiKind(sys, "tf") || detail::isLtiKind(sys, "zpk")) return;
    if (detail::isLtiKind(sys, "ss")) {
        const Value &d = detail::ltiStruct(sys);
        if (structs::field(d, "B").dims().cols() != 1u || structs::field(d, "C").dims().rows() != 1u) {
            throw Error("zero(sys): MIMO state-space transmission zeros require a generalised eigenvalue solver; not yet implemented in this build.",
                        0, 0, "zero", "", "numkit:zero:miso");
        }
        return;
    }
    throw Error("expected an LTI model (tf/zpk/ss)", 0, 0, "lti", "", "numkit:lti:kind");
}

} // namespace

Value isct(const Value &sys, keel::Allocator *mr)
{
    return Value::logicalScalar(detail::ltiSampleTime(sys) == 0.0, mr);
}

Value isdt(const Value &sys, keel::Allocator *mr)
{
    const keel::f64 ts = detail::ltiSampleTime(sys);
    return Value::logicalScalar(ts > 0.0 || ts == -1.0, mr);
}

Value issiso(const Value &sys, keel::Allocator *mr)
{
    detail::requireLtiModel(sys, "issiso", /*acceptFrD=*/true);
    const auto io = detail::ltiIoDims(sys);
    return Value::logicalScalar(io.ny == 1u && io.nu == 1u, mr);
}

Value isproper(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    detail::requireLtiModel(sys, "isproper", /*acceptFrD=*/true);
    const Value &d = detail::ltiStruct(sys);
    if (detail::isLtiKind(sys, "tf")) {
        const Value &num = structs::field(d, "num");
        const Value &den = structs::field(d, "den");
        const bool delayVar = detail::isDelayVarTf(d);
        if (delayVar) return Value::logicalScalar(true, mr);
        if (num.isCell() && den.isCell()) {
            bool ok = true;
            cells::forEach(num, [&](keel::usize idx, const Value &nc) {
                if (nc.numel() > cells::at(den, idx).numel()) ok = false;
            });
            return Value::logicalScalar(ok, mr);
        }
        return Value::logicalScalar(num.numel() <= den.numel(), mr);
    }
    if (detail::isLtiKind(sys, "zpk")) {
        const Value &z = structs::field(d, "z");
        const Value &p = structs::field(d, "p");
        if (z.isCell() && p.isCell()) {
            bool ok = true;
            cells::forEach(z, [&](keel::usize idx, const Value &zc) {
                if (zc.numel() > cells::at(p, idx).numel()) ok = false;
            });
            return Value::logicalScalar(ok, mr);
        }
        return Value::logicalScalar(z.numel() <= p.numel(), mr);
    }
    if (detail::isLtiKind(sys, "frd") || detail::isLtiKind(sys, "ss"))
        return Value::logicalScalar(true, mr);
    return Value::logicalScalar(false, mr);
}

Value isstable(const Value &sys, const Value &arg2, const Value &arg3,
               PluginContext *ctx, keel::Allocator *mr)
{
    if (!mr && ctx) mr = ctx->allocator();
    if (ctx && !detail::isLtiModel(sys) && (!arg2.isUnset() || sys.dims().rows() != sys.dims().cols())) {
        const ExternalFunc *fn = ctx->findExternal("signal.isstable");
        if (!fn) fn = ctx->findExternal("signal.filter_analysis.isstable");
        if (fn) {
            Value argBuf[3] = {sys, arg2, arg3};
            const keel::usize argc = !arg3.isUnset() ? 3u : (!arg2.isUnset() ? 2u : 1u);
            Value out[1];
            CallContext cc{ctx, nullptr};
            (*fn)(keel::ArrayRef<Value>(argBuf, argc), 1u, keel::MutArrayRef<Value>(out, 1u), cc);
            return keel::move(out[0]);
        }
    }
    validatePoleLike(sys);
    const Value p = polesOf(sys, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 ts = detail::ltiSampleTime(sys);
    const bool discrete = (ts > 0.0 || ts == -1.0);
    return Value::logicalScalar(stem::control::are_poles_stable(coerce::viewComplex(p, scratch), discrete), mr);
}

Value order(const Value &sys, keel::Allocator *mr)
{
    detail::requireLtiModel(sys, "order", /*acceptFrD=*/false);
    const Value &sd = detail::ltiStruct(sys);
    if (detail::isLtiKind(sys, "ss"))
        return Value::scalar(keel::as<keel::f64>(structs::field(sd, "A").dims().rows()), mr);
    const auto io = detail::ltiIoDims(sys);
    if (io.ny > 1u || io.nu > 1u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        return Value::scalar(keel::as<keel::f64>(detail::extractMimoSs(sys, "order", false, scratch.allocator()).n), mr);
    }
    if (detail::isLtiKind(sys, "tf")) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto [na, da] = detail::tfChannelNumDenPositive(sd, structs::field(sd, "num"), structs::field(sd, "den"), scratch.allocator());
        const keel::usize m = (na.size() > da.size()) ? na.size() : da.size();
        return Value::scalar((m == 0u) ? 0.0 : keel::as<keel::f64>(m - 1u), mr);
    }
    if (detail::isLtiKind(sys, "zpk")) {
        const keel::usize z = structs::field(sd, "z").numel();
        const keel::usize p = structs::field(sd, "p").numel();
        return Value::scalar(keel::as<keel::f64>((z > p) ? z : p), mr);
    }
    return Value::scalar(0.0, mr);
}

Value pole(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    validatePoleLike(sys);
    return polesOf(sys, mr);
}

void zero(const Value &sys, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opts);
    validateZeroLike(sys);
    keel::f64 gain = 0.0;
    Value zv = zerosOf(sys, mr, (outs.size() >= 2u) ? &gain : nullptr);
    if (outs.size() >= 1u) outs[0] = keel::move(zv);
    if (outs.size() >= 2u) outs[1] = Value::scalar(gain, mr);
}

void damp(const Value &sys, const Value &opt,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opt);
    validatePoleLike(sys);
    Value p = polesOf(sys, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewComplex(p, scratch);
    const keel::f64 ts = detail::ltiSampleTime(sys);
    const keel::usize n = pv.size();

    Value wn = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value zeta = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    keel::discard(stem::control::damp(pv, ts,
                              keel::MutArrayRef<keel::f64>(wn.dataMut<keel::f64>(), n),
                              keel::MutArrayRef<keel::f64>(zeta.dataMut<keel::f64>(), n)));
    if (outs.size() >= 1u) outs[0] = keel::move(wn);
    if (outs.size() >= 2u) outs[1] = keel::move(zeta);
    if (outs.size() >= 3u) outs[2] = keel::move(p);
}

void pzmap(const Value &sys, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, opts), 1u, 4u, "pzmap");
    validatePoleLike(sys);
    validateZeroLike(sys);
    if (outs.size() >= 1u) outs[0] = polesOf(sys, mr);
    if (outs.size() >= 2u) outs[1] = zerosOf(sys, mr);
}

Value isstatic(const Value &sys, const Value &opt, keel::Allocator *mr)
{
    keel::unused(opt);
    detail::requireLtiModel(sys, "order", /*acceptFrD=*/false);
    return Value::logicalScalar(order(sys, mr).toScalar() == 0.0, mr);
}

Value tzero(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, opts), 1u, 6u, "tzero");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value model = sys;
    if (!detail::isLtiModel(sys)) {
        if (opts.size() < 3u || opts[0].isUnset() || opts[1].isUnset() || opts[2].isUnset()) {
            throw Error("tzero: expected an LTI model or (A, B, C, D[, E]) matrices",
                        0, 0, "tzero", "", "numkit:tzero:inputType");
        }
        model = ss(sys, opts[0], opts[1], opts[2], Value::scalar(0.0, scratch.allocator()), {}, scratch.allocator());
    } else {
        detail::requireLtiModel(model, "tzero", /*acceptFrD=*/false);
        const auto io = detail::ltiIoDims(model);
        if (io.ny == 1u && io.nu == 1u && !detail::isLtiKind(model, "ss")) {
            return zerosOf(model, mr);
        }
    }
    const auto m = detail::extractMimoSs(model, "tzero", false, scratch.allocator());
    if (m.n == 0u)
        return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    const auto aRef = keel::MatRef<keel::f64>(m.a.as_ref(), m.n, m.n);
    const auto bRef = (m.nu > 0u) ? keel::MatRef<keel::f64>(m.b.as_ref(), m.n, m.nu) : keel::MatRef<keel::f64>{};
    const auto cRef = (m.ny > 0u) ? keel::MatRef<keel::f64>(m.c.as_ref(), m.ny, m.n) : keel::MatRef<keel::f64>{};
    const auto dRef = (m.ny > 0u && m.nu > 0u) ? keel::MatRef<keel::f64>(m.d.as_ref(), m.ny, m.nu) : keel::MatRef<keel::f64>{};
    const auto zRes = stem::control::tzero_ss(aRef, bRef, cRef, dRef, scratch.allocator());
    if (!zRes.is_ok()) {
        throw Error("tzero: QZ transmission-zero computation failed",
                    0, 0, "tzero", "", "numkit:tzero:qz");
    }
    if (zRes->empty())
        return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    return detail::collapseRealIfZeroImag(fromCol(zRes->as_ref(), mr), mr);
}

} // namespace numkit::control

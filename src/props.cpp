// LTI model predicates and analytic properties.

#include "control_internal.hpp"

#include <keel/arena.h>
#include <keel/complex.h>
#include <stem/control.h>

#include <numkit/builtin/polyfun.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::control {

namespace {

keel::Array<keel::f64> charPoly(const Value &a, keel::Allocator *mr)
{
    const keel::usize n = a.dims().rows();
    if (n == 0u)
        return keel::Array<keel::f64>(1u, 1.0, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> coeff(n + 1u, 0.0, mr);
    (void)stem::control::char_poly(
        keel::MatRef<keel::f64>(a.viewDouble(scratch), n, n),
        coeff.as_mut_ref(),
        scratch.allocator());
    return coeff;
}

Value polesOf(const Value &sys, keel::Allocator *mr)
{
    const Value &d = detail::ltiStruct(sys);
    if (detail::isLtiKind(sys, "tf"))
        return numkit::builtin::roots(d.field("den"), mr);
    if (detail::isLtiKind(sys, "zpk"))
        return d.field("p");
    if (detail::isLtiKind(sys, "ss")) {
        const auto cp = charPoly(d.field("A"), mr);
        return numkit::builtin::roots(Value::fromRow(cp.as_ref(), mr), mr);
    }
    if ((sys.isNumeric() || sys.isComplex()) && !sys.isObject()
        && sys.dims().rows() == sys.dims().cols()) {
        const auto cp = charPoly(sys, mr);
        return numkit::builtin::roots(Value::fromRow(cp.as_ref(), mr), mr);
    }
    throw Error("expected an LTI model (tf/zpk/ss)", 0, 0, "lti", "", "numkit:lti:kind");
}

Value zerosOf(const Value &sys, keel::Allocator *mr)
{
    const Value &d = detail::ltiStruct(sys);
    if (detail::isLtiKind(sys, "tf"))
        return numkit::builtin::roots(d.field("num"), mr);
    if (detail::isLtiKind(sys, "zpk"))
        return d.field("z");
    if (detail::isLtiKind(sys, "ss")) {
        const Value &av = d.field("A");
        const Value &bv = d.field("B");
        const Value &cv = d.field("C");
        const Value &dv = d.field("D");
        if (bv.dims().cols() != 1u || cv.dims().rows() != 1u) {
            throw Error("zero(sys): MIMO state-space transmission zeros require a generalised eigenvalue solver; not yet implemented in this build.",
                        0, 0, "zero", "", "numkit:zero:miso");
        }
        auto [num, den] = ss2tf<2>(av, bv, cv, dv, Value(), mr);
        return numkit::builtin::roots(num, mr);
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
        if (d.field("B").dims().cols() != 1u || d.field("C").dims().rows() != 1u) {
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
    const Value &d = detail::ltiStruct(sys);
    if (detail::isLtiKind(sys, "tf")) {
        const Value &num = d.field("num");
        return Value::logicalScalar(!(num.isCell() && num.numel() > 1u), mr);
    }
    if (detail::isLtiKind(sys, "zpk") || detail::isLtiKind(sys, "frd"))
        return Value::logicalScalar(true, mr);
    if (detail::isLtiKind(sys, "ss")) {
        return Value::logicalScalar(
            d.field("B").dims().cols() == 1u && d.field("C").dims().rows() == 1u, mr);
    }
    return Value::logicalScalar(false, mr);
}

Value isproper(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    detail::requireLtiModel(sys, "isproper", /*acceptFrD=*/true);
    const Value &d = detail::ltiStruct(sys);
    if (detail::isLtiKind(sys, "tf"))
        return Value::logicalScalar(d.field("num").numel() <= d.field("den").numel(), mr);
    if (detail::isLtiKind(sys, "zpk"))
        return Value::logicalScalar(d.field("z").numel() <= d.field("p").numel(), mr);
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
    const bool discrete = (detail::ltiSampleTime(sys) > 0.0);
    return Value::logicalScalar(stem::control::are_poles_stable(p.viewComplex(scratch), discrete), mr);
}

Value order(const Value &sys, keel::Allocator *mr)
{
    detail::requireLtiModel(sys, "order", /*acceptFrD=*/false);
    const Value &sd = detail::ltiStruct(sys);
    if (detail::isLtiKind(sys, "tf")) {
        const keel::usize n = sd.field("num").numel();
        const keel::usize d = sd.field("den").numel();
        const keel::usize m = (n > d) ? n : d;
        return Value::scalar((m == 0u) ? 0.0 : keel::as<keel::f64>(m - 1u), mr);
    }
    if (detail::isLtiKind(sys, "zpk")) {
        const keel::usize z = sd.field("z").numel();
        const keel::usize p = sd.field("p").numel();
        return Value::scalar(keel::as<keel::f64>((z > p) ? z : p), mr);
    }
    if (detail::isLtiKind(sys, "ss"))
        return Value::scalar(keel::as<keel::f64>(sd.field("A").dims().rows()), mr);
    return Value::scalar(0.0, mr);
}

Value pole(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    validatePoleLike(sys);
    return polesOf(sys, mr);
}

Value zero(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    validateZeroLike(sys);
    return zerosOf(sys, mr);
}

void damp(const Value &sys, const Value &opt,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opt;
    validatePoleLike(sys);
    Value p = polesOf(sys, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = p.viewComplex(scratch);
    const keel::f64 ts = detail::ltiSampleTime(sys);
    const keel::usize n = pv.size();

    Value wn = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value zeta = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    (void)stem::control::damp(pv, ts,
                              keel::MutArrayRef<keel::f64>(wn.doubleDataMut(), n),
                              keel::MutArrayRef<keel::f64>(zeta.doubleDataMut(), n));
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
    (void)opt;
    detail::requireLtiModel(sys, "order", /*acceptFrD=*/false);
    return Value::logicalScalar(order(sys, mr).toScalar() == 0.0, mr);
}

Value tzero(const Value &sys, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(detail::countTotalArgs(sys, opts), 1u, 6u, "tzero");
    detail::requireLtiModel(sys, "issiso", /*acceptFrD=*/true);
    if (issiso(sys, mr).toScalar() == 0.0)
        throw Error("tzero: only SISO systems supported in this build (MIMO transmission zeros need a generalized eigenproblem)",
                    0, 0, "tzero", "", "numkit:tzero:miso");
    return zerosOf(sys, mr);
}

} // namespace numkit::control

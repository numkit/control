// LTI data extractors, ord2, ss2ss, and modred.

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <stem/control.h>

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

Value padToLen(const Value &row, keel::usize targetLen, keel::Allocator *mr)
{
    const keel::usize n = row.numel();
    if (n >= targetLen) {
        if (row.isComplex()) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            return Value::fromRow(row.viewComplex(scratch), mr);
        }
        Value r = Value::forDimsUninit(Dims(1u, n), ValueType::DOUBLE, mr);
        row.copyAsDouble(r.doubleDataMut());
        return r;
    }
    Value out = Value::matrix(1u, targetLen, ValueType::DOUBLE, mr);
    row.copyAsDouble(out.doubleDataMut() + (targetLen - n));
    return out;
}

Value wrapCell(const Value &v, keel::Allocator *mr)
{
    Value c = Value::cell(1u, 1u, mr);
    c.cellAt(0u) = v;
    return c;
}

Value colVec(const Value &v, keel::Allocator *mr)
{
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        return Value::fromCol(v.viewComplex(scratch), mr);
    }
    Value r = Value::forDimsUninit(Dims(n, 1u), ValueType::DOUBLE, mr);
    v.copyAsDouble(r.doubleDataMut());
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
    tcOut = numkit::toDoubleMatrixWithStringCodes(t, mr);
    const Value &s = detail::ltiStruct(sys);
    const Value &av = s.field("A");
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

    Value num, den;
    if (k == "tf") {
        num = s.field("num");
        den = s.field("den");
        if (num.isCell() && den.isCell()) {
            const keel::usize ny = num.dims().rows();
            const keel::usize nu = num.dims().cols();
            if (ny * nu == 1u && asVector) {
                num = num.cellAt(0u);
                den = den.cellAt(0u);
            } else {
                Value numOut = Value::cell(ny, nu, mr);
                Value denOut = Value::cellFromGrid(ny, nu, mr, [&](keel::usize r, keel::usize c) {
                    const keel::usize idx = c * ny + r;
                    const Value &ni = num.cellAt(idx);
                    const Value &di = den.cellAt(idx);
                    const keel::usize L = keel::max(ni.numel(), di.numel());
                    numOut.cellAt(idx) = padToLen(ni, L, mr);
                    return padToLen(di, L, mr);
                });
                if (outs.size() >= 1u) outs[0] = keel::move(numOut);
                if (outs.size() >= 2u) outs[1] = keel::move(denOut);
                return;
            }
        }
    } else if (k == "zpk") {
        keel::tie(num, den) = zp2tf<2>(s.field("z"), s.field("p"), s.field("k"), mr);
    } else {
        const Value &av = s.field("A");
        const Value &bv = s.field("B");
        const Value &cv = s.field("C");
        const Value &dv = s.field("D");
        const keel::usize ny = (cv.dims().rows() == 0u) ? 1u : cv.dims().rows();
        const keel::usize nu = (bv.dims().cols() == 0u) ? 1u : bv.dims().cols();
        if (ny > 1u || nu > 1u) {
            const keel::usize n = av.dims().rows();
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            Value numOut = Value::cell(ny, nu, mr);
            Value denOut = Value::cellFromGrid(ny, nu, mr, [&](keel::usize iy, keel::usize iu) {
                Value crow = (n > 0u) ? cv.indexRows(&iy, 1u, scratch.allocator())
                                      : Value::matrix(1u, 0u, ValueType::DOUBLE, scratch.allocator());
                Value drow = Value::matrix(1u, nu, ValueType::DOUBLE, scratch.allocator());
                if (dv.dims().rows() == ny && dv.dims().cols() == nu) {
                    drow = dv.indexRows(&iy, 1u, scratch.allocator());
                } else if (dv.numel() > 0u) {
                    keel::fill_n(drow.doubleDataMut(), nu, dv.toScalar());
                }
                auto [nij, dij] = ss2tf<2>(av, bv, crow, drow,
                                           Value::scalar(keel::as<keel::f64>(iu + 1u), scratch.allocator()),
                                           mr);
                const keel::usize L = keel::max(nij.numel(), dij.numel());
                numOut.cellAt(iu * ny + iy) = padToLen(nij, L, mr);
                return padToLen(dij, L, mr);
            });
            if (outs.size() >= 1u) outs[0] = keel::move(numOut);
            if (outs.size() >= 2u) outs[1] = keel::move(denOut);
            return;
        }
        keel::tie(num, den) = ss2tf<2>(av, bv, cv, dv, Value(), mr);
    }

    const keel::usize L = keel::max(num.numel(), den.numel());
    Value np = padToLen(num, L, mr);
    Value dp = padToLen(den, L, mr);
    if (outs.size() >= 1u) outs[0] = asVector ? keel::move(np) : wrapCell(np, mr);
    if (outs.size() >= 2u) outs[1] = asVector ? keel::move(dp) : wrapCell(dp, mr);
}

void zpkdata(const Value &sys, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    validateZpkdata(sys);
    const bool asVector = parseWantVector(opts);
    const Value &s = detail::ltiStruct(sys);
    const keel::StringRef kind = detail::ltiKindOf(sys);
    Value z, p, k;
    if (kind == "zpk") {
        z = colVec(s.field("z"), mr);
        p = colVec(s.field("p"), mr);
        k = Value::scalar(s.field("k").toScalar(), mr);
    } else if (kind == "tf") {
        auto [z0, p0, k0] = tf2zp<3>(s.field("num"), s.field("den"), mr);
        z = colVec(z0, mr);
        p = colVec(p0, mr);
        k = Value::scalar(k0.toScalar(), mr);
    } else {
        auto [n, d] = ss2tf<2>(s.field("A"), s.field("B"), s.field("C"), s.field("D"), Value(), mr);
        auto [z0, p0, k0] = tf2zp<3>(n, d, mr);
        z = colVec(z0, mr);
        p = colVec(p0, mr);
        k = Value::scalar(k0.toScalar(), mr);
    }
    if (outs.size() >= 1u) outs[0] = asVector ? keel::move(z) : wrapCell(z, mr);
    if (outs.size() >= 2u) outs[1] = asVector ? keel::move(p) : wrapCell(p, mr);
    if (outs.size() >= 3u) outs[2] = keel::move(k);
}

void ssdata(const Value &sys, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opts;
    validateSsdata(sys);
    const Value &s = detail::ltiStruct(sys);
    const keel::StringRef kind = detail::ltiKindOf(sys);
    Value a, b, c, d;
    if (kind == "ss") {
        a = s.field("A");
        b = s.field("B");
        c = s.field("C");
        d = s.field("D");
    } else if (kind == "tf") {
        keel::tie(a, b, c, d) = tf2ss<4>(s.field("num"), s.field("den"), mr);
    } else {
        auto [n, den] = zp2tf<2>(s.field("z"), s.field("p"), s.field("k"), mr);
        keel::tie(a, b, c, d) = tf2ss<4>(n, den, mr);
    }
    if (outs.size() >= 1u) outs[0] = keel::move(a);
    if (outs.size() >= 2u) outs[1] = keel::move(b);
    if (outs.size() >= 3u) outs[2] = keel::move(c);
    if (outs.size() >= 4u) outs[3] = keel::move(d);
}

void frdata(const Value &sys, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opts;
    if (detail::ltiKindOf(sys) != "frd")
        throw Error("frdata: input must be an frd model", 0, 0, "frdata", "", "numkit:frdata:kind");
    const Value &s = detail::ltiStruct(sys);
    if (outs.size() >= 1u) outs[0] = colVec(s.field("resp"), mr);
    if (outs.size() >= 2u) outs[1] = colVec(s.field("freq"), mr);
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
            den.doubleDataMut()[0] = 1.0;
            den.doubleDataMut()[1] = 2.0 * z * wn;
            den.doubleDataMut()[2] = wn * wn;
            outs[1] = keel::move(den);
        }
        return;
    }
    Value a = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
    a.doubleDataMut()[0] = 0.0;
    a.doubleDataMut()[1] = -wn * wn;
    a.doubleDataMut()[2] = 1.0;
    a.doubleDataMut()[3] = -2.0 * z * wn;
    Value b = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
    b.doubleDataMut()[0] = 0.0;
    b.doubleDataMut()[1] = 1.0;
    Value c = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    c.doubleDataMut()[0] = 1.0;
    c.doubleDataMut()[1] = 0.0;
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
    const Value &av = s.field("A");
    const Value &bv = s.field("B");
    const Value &cv = s.field("C");
    const Value &dv = s.field("D");
    const keel::usize n = av.dims().rows();
    const keel::usize m = bv.dims().cols();
    const keel::usize p = cv.dims().rows();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (tc.isComplex() || av.isComplex() || bv.isComplex() || cv.isComplex()) {
        Value aNew = Value::matrix(n, n, ValueType::COMPLEX, mr);
        Value bNew = Value::matrix(n, m, ValueType::COMPLEX, mr);
        Value cNew = Value::matrix(p, n, ValueType::COMPLEX, mr);
        if (!stem::control::ss_similarity_transform(
                keel::MatRef<keel::c64>(av.viewComplex(scratch), n, n),
                keel::MatRef<keel::c64>(bv.viewComplex(scratch), n, m),
                keel::MatRef<keel::c64>(cv.viewComplex(scratch), p, n),
                keel::MatRef<keel::c64>(tc.viewComplex(scratch), n, n),
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(aNew.complexDataMut(), n * n), n, n),
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(bNew.complexDataMut(), n * m), n, m),
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(cNew.complexDataMut(), p * n), p, n),
                scratch.allocator()).is_ok()) {
            throw Error("ss2ss: T is singular", 0, 0, "ss2ss", "", "numkit:ss2ss:singular");
        }
        Value out = detail::taggedLtiStruct("ss", s.field("Ts").toScalar(), mr);
        out.field("A") = keel::move(aNew);
        out.field("B") = keel::move(bNew);
        out.field("C") = keel::move(cNew);
        out.field("D") = dv;
        return detail::wrapLtiObject("ss", keel::move(out), mr);
    }

    Value aNew = Value::matrix(n, n, ValueType::DOUBLE, mr);
    Value bNew = Value::matrix(n, m, ValueType::DOUBLE, mr);
    Value cNew = Value::matrix(p, n, ValueType::DOUBLE, mr);
    if (!stem::control::ss_similarity_transform(
            keel::MatRef<keel::f64>(av.viewDouble(scratch), n, n),
            keel::MatRef<keel::f64>(bv.viewDouble(scratch), n, m),
            keel::MatRef<keel::f64>(cv.viewDouble(scratch), p, n),
            keel::MatRef<keel::f64>(tc.viewDouble(scratch), n, n),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(aNew.doubleDataMut(), n * n), n, n),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bNew.doubleDataMut(), n * m), n, m),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(cNew.doubleDataMut(), p * n), p, n),
            scratch.allocator()).is_ok()) {
        throw Error("ss2ss: T is singular", 0, 0, "ss2ss", "", "numkit:ss2ss:singular");
    }
    Value out = detail::taggedLtiStruct("ss", s.field("Ts").toScalar(), mr);
    out.field("A") = keel::move(aNew);
    out.field("B") = keel::move(bNew);
    out.field("C") = keel::move(cNew);
    out.field("D") = dv;
    return detail::wrapLtiObject("ss", keel::move(out), mr);
}

Value modred(const Value &sys, const Value &elim, const Value &method, keel::Allocator *mr)
{
    (void)method;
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
    const auto aRef = (n > 0u) ? keel::MatRef<keel::f64>(av.viewDouble(scratch), n, n) : keel::MatRef<keel::f64>{};
    const auto bRef = (n > 0u && nu > 0u) ? keel::MatRef<keel::f64>(bv.viewDouble(scratch), n, nu) : keel::MatRef<keel::f64>{};
    const auto cRef = (ny > 0u && n > 0u) ? keel::MatRef<keel::f64>(cv.viewDouble(scratch), ny, n) : keel::MatRef<keel::f64>{};
    keel::MatRef<keel::f64> dRef{};
    if (dv.numel() == ny * nu && ny > 0u && nu > 0u)
        dRef = keel::MatRef<keel::f64>(dv.viewDouble(scratch), ny, nu);
    else if (dv.numel() >= 1u)
        dRef = keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(dv.viewDouble(scratch).data(), 1u), 1u, 1u);

    const auto elimVec = elim.isEmpty() ? keel::ArrayRef<keel::f64>{} : elim.viewDouble(scratch);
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

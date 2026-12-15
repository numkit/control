// BuiltinClass definitions for LTI models (tf, ss, zpk, frd).

#include "control_internal.hpp"

#include <keel/algo.h>
#include <keel/utf8.h>
#include <keel/vmath.h>
#include <stem/control.h>

#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::control::detail {

namespace {

const Value *ltiDataPtr(const Value &v) noexcept
{
    return isLtiModel(v) ? &ltiStruct(v) : nullptr;
}

struct LtiPoly
{
    keel::Array<keel::f64> num;
    keel::Array<keel::f64> den;
    keel::f64 ts = 0.0;
};

bool isSisoTf(const Value &v)
{
    const Value *d = ltiDataPtr(v);
    return d && numkit::structs::hasField(*d, "kind") && numkit::structs::field(*d, "kind").toString() == "tf"
           && numkit::structs::hasField(*d, "num") && numkit::structs::hasField(*d, "den")
           && !numkit::structs::field(*d, "num").isCell() && !numkit::structs::field(*d, "den").isCell();
}

bool isSisoSs(const Value &v)
{
    const Value *d = ltiDataPtr(v);
    if (!d || !numkit::structs::hasField(*d, "kind") || numkit::structs::field(*d, "kind").toString() != "ss"
        || !numkit::structs::hasField(*d, "A") || !numkit::structs::hasField(*d, "B") || !numkit::structs::hasField(*d, "C") || !numkit::structs::hasField(*d, "D")) {
        return false;
    }
    const Value &bv = numkit::structs::field(*d, "B");
    const Value &cv = numkit::structs::field(*d, "C");
    const Value &dv = numkit::structs::field(*d, "D");
    return bv.isNumeric() && cv.isNumeric() && dv.isNumeric()
           && !bv.isComplex() && !cv.isComplex() && !dv.isComplex()
           && cv.dims().rows() == 1u && bv.dims().cols() == 1u
           && dv.dims().rows() == 1u && dv.dims().cols() == 1u;
}

bool isSisoZpk(const Value &v)
{
    const Value *d = ltiDataPtr(v);
    return d && numkit::structs::hasField(*d, "kind") && numkit::structs::field(*d, "kind").toString() == "zpk"
           && numkit::structs::hasField(*d, "z") && numkit::structs::hasField(*d, "p") && numkit::structs::hasField(*d, "k")
           && !numkit::structs::field(*d, "z").isCell() && !numkit::structs::field(*d, "p").isCell()
           && numkit::structs::field(*d, "k").numel() <= 1u;
}

bool toLtiPoly(const Value &v, LtiPoly &out, keel::Allocator *mr)
{
    if (isSisoTf(v)) {
        const Value &d = *ltiDataPtr(v);
        const Value &nv = numkit::structs::field(d, "num");
        const Value &dv = numkit::structs::field(d, "den");
        if (!nv.isNumeric() || !dv.isNumeric() || nv.isComplex() || dv.isComplex())
            return false;
        keel::tie(out.num, out.den) = tfChannelNumDenPositive(d, nv, dv, mr);
        out.ts = numkit::structs::hasField(d, "Ts") ? numkit::structs::field(d, "Ts").toScalar() : 0.0;
        return true;
    }
    if (isSisoZpk(v)) {
        const Value &d = *ltiDataPtr(v);
        auto [numV, denV] = zp2tf<2>(numkit::structs::field(d, "z"), numkit::structs::field(d, "p"), numkit::structs::field(d, "k"), mr);
        out.num = numkit::coerce::toDoubleArray(numV, mr);
        out.den = numkit::coerce::toDoubleArray(denV, mr);
        out.ts = numkit::structs::hasField(d, "Ts") ? numkit::structs::field(d, "Ts").toScalar() : 0.0;
        return true;
    }
    if (isSisoSs(v)) {
        const Value &d = *ltiDataPtr(v);
        const Value &av = numkit::structs::field(d, "A");
        const Value &bv = numkit::structs::field(d, "B");
        const Value &cv = numkit::structs::field(d, "C");
        const Value &dv = numkit::structs::field(d, "D");
        if (!av.isNumeric() || av.isComplex() || av.dims().rows() != av.dims().cols())
            return false;
        const keel::usize n = av.dims().rows();
        if (dv.numel() != 1u || av.numel() != n * n || bv.numel() != n || cv.numel() != n)
            return false;
        const keel::f64 dVal = dv.toScalar();
        out.ts = numkit::structs::hasField(d, "Ts") ? numkit::structs::field(d, "Ts").toScalar() : 0.0;
        if (n == 0u) {
            out.num = {dVal};
            out.den = {1.0};
            return true;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto res = stem::control::ss2tf(
            keel::MatRef<keel::f64>(numkit::coerce::viewDouble(av, scratch), n, n),
            keel::MatRef<keel::f64>(numkit::coerce::viewDouble(bv, scratch), n, 1u),
            numkit::coerce::viewDouble(cv, scratch),
            dVal, 0u, mr);
        if (!res.is_ok()) return false;
        out.num = res->num.clone();
        out.den = res->den.clone();
        return true;
    }
    if (v.isScalar() && v.isNumeric() && !v.isComplex()) {
        out.num = {v.toScalar()};
        out.den = {1.0};
        out.ts = -1.0;
        return true;
    }
    return false;
}

Value buildTfObject(keel::ArrayRef<keel::f64> num, keel::ArrayRef<keel::f64> den,
                    keel::f64 ts, keel::Allocator *mr)
{
    const auto ns = stem::control::poly_strip_leading(num);
    const auto ds = stem::control::poly_strip_leading(den);
    const keel::usize len = keel::max(ns.size(), ds.size());
    Value nv = Value::matrix(1u, len, ValueType::DOUBLE, mr);
    Value dv = Value::matrix(1u, len, ValueType::DOUBLE, mr);
    if (!ns.empty()) keel::copy_n(ns.data(), ns.size(), nv.dataMut<keel::f64>() + (len - ns.size()));
    if (!ds.empty()) keel::copy_n(ds.data(), ds.size(), dv.dataMut<keel::f64>() + (len - ds.size()));
    Value s = taggedLtiStruct("tf", ts, mr);
    numkit::structs::fieldMut(s, "num") = keel::move(nv);
    numkit::structs::fieldMut(s, "den") = keel::move(dv);
    return wrapLtiObject("tf", keel::move(s), mr);
}

Value evalLtiBinaryOp(char op, const Value &a, const Value &b, keel::Allocator *mr)
{
    const auto ioA = isLtiModel(a) ? ltiIoDims(a) : LtiIoDims{a.dims().rows(), a.dims().cols()};
    const auto ioB = isLtiModel(b) ? ltiIoDims(b) : LtiIoDims{b.dims().rows(), b.dims().cols()};
    if (op != '^' && (isLtiModel(a) || isLtiModel(b))
        && (ioA.ny > 1u || ioA.nu > 1u || ioB.ny > 1u || ioB.nu > 1u)) {
        if (op == '+') return parallel(a, b, {}, mr);
        if (op == '-') return parallel(a, evalLtiBinaryOp('*', Value::scalar(-1.0, mr), b, mr), {}, mr);
        if (op == '*') return series(b, a, {}, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    LtiPoly pa, pb;
    if (!toLtiPoly(a, pa, sa))
        throw numkit::Error(keel::format("Undefined operator '{}' for LTI model", op).c_str());
    const bool aIsLti = (isSisoTf(a) || isSisoSs(a) || isSisoZpk(a));
    const bool bIsLti = (isSisoTf(b) || isSisoSs(b) || isSisoZpk(b));
    if (op == '^') {
        if (!aIsLti || !b.isScalar() || !b.isNumeric() || b.isComplex())
            throw numkit::Error("Undefined operator '^' for LTI model");
        const keel::f64 expVal = b.toScalar();
        const keel::i32 k = keel::as<keel::i32>(expVal);
        if (keel::as<keel::f64>(k) != expVal)
            throw numkit::Error("LTI power exponent must be an integer");
        const auto pw = stem::control::poly_pow_rational(pa.num.as_ref(), pa.den.as_ref(), k, sa);
        if (!pw.is_ok()) throw numkit::Error("Undefined operator '^' for LTI model");
        return buildTfObject(pw->num.as_ref(), pw->den.as_ref(), pa.ts, mr);
    }
    if (!toLtiPoly(b, pb, sa))
        throw numkit::Error(keel::format("Undefined operator '{}' for LTI model", op).c_str());
    const keel::f64 ts = aIsLti ? pa.ts : (bIsLti ? pb.ts : 0.0);
    if (op == '+' || op == '-') {
        const keel::f64 sgn = (op == '+') ? 1.0 : -1.0;
        if (pa.den == pb.den) {
            const auto sum = stem::control::poly_add_scaled(pa.num.as_ref(), pb.num.as_ref(), sgn, sa);
            return buildTfObject(sum->as_ref(), pa.den.as_ref(), ts, mr);
        }
        const auto t1 = stem::control::poly_mul(pa.num.as_ref(), pb.den.as_ref(), sa);
        const auto t2 = stem::control::poly_mul(pb.num.as_ref(), pa.den.as_ref(), sa);
        const auto num = stem::control::poly_add_scaled(t1->as_ref(), t2->as_ref(), sgn, sa);
        const auto den = stem::control::poly_mul(pa.den.as_ref(), pb.den.as_ref(), sa);
        return buildTfObject(num->as_ref(), den->as_ref(), ts, mr);
    }
    if (op == '*') {
        const auto num = stem::control::poly_mul(pa.num.as_ref(), pb.num.as_ref(), sa);
        const auto den = stem::control::poly_mul(pa.den.as_ref(), pb.den.as_ref(), sa);
        return buildTfObject(num->as_ref(), den->as_ref(), ts, mr);
    }
    if (op == '/') {
        const auto num = stem::control::poly_mul(pa.num.as_ref(), pb.den.as_ref(), sa);
        const auto den = stem::control::poly_mul(pa.den.as_ref(), pb.num.as_ref(), sa);
        return buildTfObject(num->as_ref(), den->as_ref(), ts, mr);
    }
    throw numkit::Error(keel::format("Undefined operator '{}' for LTI model", op).c_str());
}

Value wrapIndexedTf(const Value &srcData, Value subNum, Value subDen, keel::Allocator *mr)
{
    Value out = numkit::structs::create(mr);
    numkit::structs::fieldMut(out, "kind") = Value::fromString("tf", mr);
    if (numkit::structs::hasField(srcData, "Ts"))
        numkit::structs::fieldMut(out, "Ts") = numkit::structs::field(srcData, "Ts");
    if (numkit::structs::hasField(srcData, "variable"))
        numkit::structs::fieldMut(out, "variable") = numkit::structs::field(srcData, "variable");
    if (subNum.isCell() && subNum.numel() == 1u) {
        numkit::structs::fieldMut(out, "num") = numkit::cells::at(subNum, 0u);
        numkit::structs::fieldMut(out, "den") = numkit::cells::at(subDen, 0u);
    } else {
        numkit::structs::fieldMut(out, "num") = keel::move(subNum);
        numkit::structs::fieldMut(out, "den") = keel::move(subDen);
    }
    return wrapLtiObject("tf", keel::move(out), mr);
}

Value indexSs2D(const Value &srcData,
                const keel::usize *rowIds, keel::usize rowCount,
                const keel::usize *colIds, keel::usize colCount,
                keel::Allocator *mr)
{
    const Value &av = numkit::structs::field(srcData, "A");
    const Value &bv = numkit::structs::field(srcData, "B");
    const Value &cv = numkit::structs::field(srcData, "C");
    const Value &dv = numkit::structs::field(srcData, "D");
    Value out = numkit::structs::create(mr);
    numkit::structs::fieldMut(out, "kind") = Value::fromString("ss", mr);
    numkit::structs::fieldMut(out, "A") = av;
    numkit::structs::fieldMut(out, "B") = indexCols(bv, colIds, colCount, mr);
    numkit::structs::fieldMut(out, "C") = indexRows(cv, rowIds, rowCount, mr);
    numkit::structs::fieldMut(out, "D") = indexGet2D(dv, rowIds, rowCount, colIds, colCount, mr);
    if (numkit::structs::hasField(srcData, "Ts"))
        numkit::structs::fieldMut(out, "Ts") = numkit::structs::field(srcData, "Ts");
    return wrapLtiObject("ss", keel::move(out), mr);
}

BuiltinClass makeCommonLtiClass(const char *clsName, BuiltinFn ctorFn)
{
    BuiltinClass cls;
    cls.name = keel::String::from(clsName);
    cls.isHandle = false;

    cls.construct = [ctorFn](keel::ArrayRef<Value> args, CallContext &ctx) -> Value {
        Value out[1];
        ctorFn(args, 1u, keel::MutArrayRef<Value>(out, 1u), ctx);
        return keel::move(out[0]);
    };

    cls.propGet = [clsName](const Value &self, keel::StringRef name, Value &out, CallContext &) -> bool {
        const Value *d = ltiDataPtr(self);
        if (!d)
            return false;
        if (numkit::structs::hasField(*d, name)) {
            out = numkit::structs::field(*d, name);
            return true;
        }
        if (keel::StringRef(clsName) == "frd") {
            if (name == "ResponseData" && numkit::structs::hasField(*d, "resp")) { out = numkit::structs::field(*d, "resp"); return true; }
            if (name == "Frequency" && numkit::structs::hasField(*d, "freq")) { out = numkit::structs::field(*d, "freq"); return true; }
        }
        if (keel::StringRef(clsName) == "ss" && name.size() == 1u) {
            const char up = keel::to_ascii_upper(name[0]);
            char upBuf[2] = {up, '\0'};
            const keel::StringRef upField(upBuf, 1u);
            if ((up == 'A' || up == 'B' || up == 'C' || up == 'D') && numkit::structs::hasField(*d, upField)) {
                out = numkit::structs::field(*d, upField);
                return true;
            }
        }
        return false;
    };

    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &) -> bool {
        Value *d = ltiDataMutPtr(self);
        if (!d)
            return false;
        numkit::structs::fieldMut(*d, name) = val;
        return true;
    };

    cls.dispText = [clsName](const Value &self) -> keel::String {
        const auto io = ltiIoDims(self);
        const Value *d = ltiDataPtr(self);
        const keel::f64 ts = (d && numkit::structs::hasField(*d, "Ts")) ? numkit::structs::field(*d, "Ts").toScalar() : 0.0;
        if (ts == 0.0)
            return keel::format("  {}x{} continuous-time {} model", io.ny, io.nu, clsName);
        return keel::format("  {}x{} discrete-time {} model (Ts = {})", io.ny, io.nu, clsName, ts);
    };

    cls.methods.put(keel::String::from("__end"),
                    [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                       keel::MutArrayRef<Value> outs, CallContext &ctx) {
        keel::Allocator *mr = ctx.engine->allocator();
        const auto io = ltiIoDims(self);
        const keel::usize ny = io.ny, nu = io.nu;
        const keel::i32 dim = args.size() >= 1u ? keel::as<keel::i32>(args[0].toScalar()) : 0;
        const keel::i32 ndims = args.size() >= 2u ? keel::as<keel::i32>(args[1].toScalar()) : 1;
        keel::usize sz = 1u;
        if (ndims <= 1) sz = ny * nu;
        else if (dim == 0) sz = ny;
        else if (dim == 1) sz = nu;
        outs[0] = Value::scalar(keel::as<keel::f64>(sz), mr);
    });

    cls.methods.put(keel::String::from("size"),
                    [](Value &self, keel::ArrayRef<Value> rest, keel::usize nargout,
                       keel::MutArrayRef<Value> outs, CallContext &ctx) {
        keel::Allocator *mr = ctx.engine->allocator();
        const auto io = ltiIoDims(self);
        const keel::usize ny = io.ny, nu = io.nu;
        if (!rest.empty()) {
            const keel::i32 dim = argcheck::dimArg(rest[0], "size");
            const keel::usize d = (dim == 1) ? ny : (dim == 2 ? nu : 1u);
            outs[0] = Value::scalar(keel::as<keel::f64>(d), mr);
            return;
        }
        const keel::usize ioDims[2] = {ny, nu};
        if (nargout > 1u) {
            fillDimsOutputs(keel::ArrayRef<keel::usize>(ioDims, 2u), nargout, outs, mr);
            return;
        }
        Value out = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        out.dataMut<keel::f64>()[0] = keel::as<keel::f64>(ny);
        out.dataMut<keel::f64>()[1] = keel::as<keel::f64>(nu);
        outs[0] = keel::move(out);
    });

    auto prependSelf = [](const Value &self, keel::ArrayRef<Value> rest) {
        keel::Array<Value> all;
        all.reserve(1u + rest.size());
        all.push_back(self);
        all.append(rest);
        return all;
    };

    cls.methods.put(keel::String::from("impulse"),
                    [prependSelf](Value &self, keel::ArrayRef<Value> rest, keel::usize nargout,
                                  keel::MutArrayRef<Value> outs, CallContext &ctx) {
        auto all = prependSelf(self, rest);
        sys::bindMultiOpts<"impulse", 0u, 2u, 3u, &impulse>(all.as_ref(), nargout, outs, ctx);
    });

    cls.methods.put(keel::String::from("isstable"),
                    [prependSelf](Value &self, keel::ArrayRef<Value> rest, keel::usize nargout,
                                  keel::MutArrayRef<Value> outs, CallContext &ctx) {
        auto all = prependSelf(self, rest);
        sys::bind<"isstable", &isstable, 1u>(all.as_ref(), nargout, outs, ctx);
    });

    auto makeBinOp = [](char op) {
        return [op](Value &, keel::ArrayRef<Value> args, keel::usize,
                    keel::MutArrayRef<Value> outs, CallContext &ctx) {
            outs[0] = evalLtiBinaryOp(op, args[0], args[1], ctx.engine->allocator());
        };
    };
    cls.ops.put(keel::String::from("plus"),     makeBinOp('+'));
    cls.ops.put(keel::String::from("minus"),    makeBinOp('-'));
    cls.ops.put(keel::String::from("mtimes"),   makeBinOp('*'));
    cls.ops.put(keel::String::from("times"),    makeBinOp('*'));
    cls.ops.put(keel::String::from("mrdivide"), makeBinOp('/'));
    cls.ops.put(keel::String::from("rdivide"),  makeBinOp('/'));
    cls.ops.put(keel::String::from("mpower"),   makeBinOp('^'));
    cls.ops.put(keel::String::from("power"),    makeBinOp('^'));

    cls.ops.put(keel::String::from("uminus"),
                [](Value &self, keel::ArrayRef<Value>, keel::usize,
                   keel::MutArrayRef<Value> outs, CallContext &ctx) {
        keel::Allocator *mr = ctx.engine->allocator();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        LtiPoly p;
        if (!toLtiPoly(self, p, scratch.allocator()))
            throw numkit::Error("Undefined unary '-' for LTI model");
        const auto neg = stem::control::poly_add_scaled({}, p.num.as_ref(), -1.0, scratch.allocator());
        outs[0] = buildTfObject(neg.is_ok() ? neg->as_ref() : p.num.as_ref(), p.den.as_ref(), p.ts, mr);
    });

    cls.ops.put(keel::String::from("uplus"),
                [](Value &self, keel::ArrayRef<Value>, keel::usize,
                   keel::MutArrayRef<Value> outs, CallContext &) {
        outs[0] = self;
    });

    return cls;
}

} // namespace

BuiltinClass makeTfBuiltinClass()
{
    BuiltinClass cls = makeCommonLtiClass("tf", &sys::bind<"tf", &tf, 0u>);
    cls.subsref = [](Value &self, keel::ArrayRef<Value> idxArgs, keel::usize,
                     keel::MutArrayRef<Value> outs, CallContext &ctx) {
        keel::Allocator *mr = ctx.engine->allocator();
        const Value *d = ltiDataPtr(self);
        if (!d || !numkit::structs::hasField(*d, "num") || !numkit::structs::hasField(*d, "den"))
            throw numkit::Error("tf: invalid model state");
        const Value &num = numkit::structs::field(*d, "num");
        const Value &den = numkit::structs::field(*d, "den");
        if (!num.isCell() || !den.isCell()) {
            if (idxArgs.size() == 1u) {
                auto ids = resolveIndices(idxArgs[0], 1u);
                if (ids.size() == 1u && ids[0] == 0u) {
                    outs[0] = self;
                    return;
                }
            } else if (idxArgs.size() == 2u) {
                auto rids = resolveIndices(idxArgs[0], 1u);
                auto cids = resolveIndices(idxArgs[1], 1u);
                if (rids.size() == 1u && cids.size() == 1u && rids[0] == 0u && cids[0] == 0u) {
                    outs[0] = self;
                    return;
                }
            }
            throw numkit::Error("Index exceeds array dimensions");
        }
        if (idxArgs.size() == 1u) {
            auto ids = resolveIndices(idxArgs[0], num.numel());
            Value subNum = indexGet(num, ids.data(), ids.size(), mr);
            Value subDen = indexGet(den, ids.data(), ids.size(), mr);
            outs[0] = wrapIndexedTf(*d, keel::move(subNum), keel::move(subDen), mr);
            return;
        }
        if (idxArgs.size() == 2u) {
            auto rids = resolveIndices(idxArgs[0], num.dims().rows());
            auto cids = resolveIndices(idxArgs[1], num.dims().cols());
            Value subNum = indexGet2D(num, rids.data(), rids.size(), cids.data(), cids.size(), mr);
            Value subDen = indexGet2D(den, rids.data(), rids.size(), cids.data(), cids.size(), mr);
            outs[0] = wrapIndexedTf(*d, keel::move(subNum), keel::move(subDen), mr);
            return;
        }
        throw numkit::Error("tf: expected 1 or 2 subscripts");
    };
    return cls;
}

BuiltinClass makeSsBuiltinClass()
{
    BuiltinClass cls = makeCommonLtiClass("ss", &sys::bind<"ss", &ss, 0u>);
    cls.subsref = [](Value &self, keel::ArrayRef<Value> idxArgs, keel::usize,
                     keel::MutArrayRef<Value> outs, CallContext &ctx) {
        keel::Allocator *mr = ctx.engine->allocator();
        const Value *d = ltiDataPtr(self);
        if (!d || !numkit::structs::hasField(*d, "A") || !numkit::structs::hasField(*d, "B") || !numkit::structs::hasField(*d, "C") || !numkit::structs::hasField(*d, "D"))
            throw numkit::Error("ss: invalid model state");
        const Value &dv = numkit::structs::field(*d, "D");
        const keel::usize ny = dv.dims().rows();
        const keel::usize nu = dv.dims().cols();
        if (idxArgs.size() == 1u) {
            if (ny == 1u) {
                auto cols = resolveIndices(idxArgs[0], nu);
                const keel::usize r0 = 0u;
                outs[0] = indexSs2D(*d, &r0, 1u, cols.data(), cols.size(), mr);
                return;
            }
            if (nu == 1u) {
                auto rows = resolveIndices(idxArgs[0], ny);
                const keel::usize c0 = 0u;
                outs[0] = indexSs2D(*d, rows.data(), rows.size(), &c0, 1u, mr);
                return;
            }
            auto lin = resolveIndices(idxArgs[0], ny * nu);
            if (lin.size() == 1u) {
                const keel::usize r = lin[0] % ny;
                const keel::usize c = lin[0] / ny;
                outs[0] = indexSs2D(*d, &r, 1u, &c, 1u, mr);
                return;
            }
            throw numkit::Error("ss: multi-element linear indexing on MIMO ss requires 2D subscripts");
        }
        if (idxArgs.size() == 2u) {
            auto rids = resolveIndices(idxArgs[0], ny);
            auto cids = resolveIndices(idxArgs[1], nu);
            outs[0] = indexSs2D(*d, rids.data(), rids.size(), cids.data(), cids.size(), mr);
            return;
        }
        throw numkit::Error("ss: expected 1 or 2 subscripts");
    };
    return cls;
}

BuiltinClass makeZpkBuiltinClass()
{
    return makeCommonLtiClass("zpk", &sys::bind<"zpk", &zpk, 0u>);
}

BuiltinClass makeFrdBuiltinClass()
{
    return makeCommonLtiClass("frd", &sys::bind<"frd", &frd, 0u>);
}

} // namespace numkit::control::detail

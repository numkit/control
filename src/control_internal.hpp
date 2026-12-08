// PRIVATE internal declarations and helpers for modules/control.
// Never part of the public <numkit/control.hpp> API.
#pragma once

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <stem/poly.h>

#include <numkit/control.hpp>
#include <numkit/sys/coercions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit {
struct BuiltinClass;
} // namespace numkit

namespace numkit::control::detail {

struct LtiPayload final : public NativePayload
{
    Value data;

    explicit LtiPayload(Value d) : data(keel::move(d)) {}

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        keel::Allocator *a = alloc ? alloc : keel::default_allocator();
        return keel::make_arc_in<LtiPayload>(a, data);
    }
};

inline bool isLtiClassName(keel::StringRef cls) noexcept
{
    return cls == "tf" || cls == "ss" || cls == "zpk" || cls == "frd";
}

inline Value wrapLtiObject(keel::StringRef clsName, Value structData, keel::Allocator *mr = nullptr)
{
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    auto state = keel::make_arc_in<ObjectState>(a, a);
    state->native = keel::make_arc_in<LtiPayload>(a, keel::move(structData));
    return Value::object(clsName, keel::move(state), /*isHandle=*/false, a);
}

inline bool isLtiModel(const Value &v) noexcept
{
    if (v.isObject() && v.objectCount() == 1u && isLtiClassName(v.objectClassNameRef())) {
        const ObjectState *st = v.objectStateConst();
        return st && st->native;
    }
    return v.isStruct() && !v.isStructArray() && v.numel() == 1u && v.hasField("kind");
}

inline const Value &ltiStruct(const Value &v) noexcept
{
    if (v.isObject() && v.objectCount() == 1u && isLtiClassName(v.objectClassNameRef())) {
        const ObjectState *st = v.objectStateConst();
        if (st && st->native)
            return static_cast<const LtiPayload *>(st->native.get())->data;
    }
    return v;
}

inline Value *ltiDataMutPtr(Value &v)
{
    if (v.isObject() && v.objectCount() == 1u && isLtiClassName(v.objectClassNameRef())) {
        ObjectState *st = v.objectStateMut();
        if (st && st->native)
            return &static_cast<LtiPayload *>(st->native.get())->data;
        return nullptr;
    }
    return nullptr;
}

inline keel::f64 ltiSampleTime(const Value &v, keel::f64 defaultTs = 0.0)
{
    if (!isLtiModel(v))
        return defaultTs;
    const Value &d = ltiStruct(v);
    if (d.hasField("Ts"))
        return d.field("Ts").toScalar();
    return 0.0;
}

inline keel::StringRef ltiKindOf(const Value &v) noexcept
{
    if (!isLtiModel(v))
        return keel::StringRef{};
    const Value &d = ltiStruct(v);
    if (!d.hasField("kind"))
        return keel::StringRef{};
    const Value &kf = d.field("kind");
    if (!kf.isText())
        return keel::StringRef{};
    return kf.asStringRef();
}

inline bool isLtiKind(const Value &v, keel::StringRef want)
{
    return ltiKindOf(v) == want;
}

inline Value taggedLtiStruct(const char *kind, keel::f64 ts, keel::Allocator *mr)
{
    Value s = Value::structure(mr);
    s.field("kind") = Value::fromString(kind, mr);
    s.field("Ts") = Value::scalar(ts, mr);
    return s;
}

inline Value defaultDemoSys(keel::Allocator *mr)
{
    static constexpr keel::f64 kDen[3] = {1.0, 1.0, 1.0};
    return tf(Value::scalar(1.0, mr), Value::fromRow(keel::ArrayRef<keel::f64>(kDen, 3u), mr),
              Value::scalar(0.0, mr), {}, mr);
}

inline void requireCoercibleMatrix(const Value &v, keel::StringRef fn,
                                   keel::StringRef argName, keel::i32 argNum)
{
    argcheck::require(v, fn, argName, argNum, argcheck::kNumericLogicalChar);
}

inline void requireNonIntegerMatrix(const Value &v, keel::StringRef fn,
                                    keel::StringRef argName, keel::i32 argNum)
{
    if (!isIntegerType(v.type()))
        return;
    throw Error(keel::format("{}: input {} ({}) must not be an "
                             "integer matrix — integer matrix products are "
                             "unsupported; convert with double() (got a {} {} array).",
                             fn, argNum, argName, v.shapeString(), mtypeName(v.type())),
                0, 0, fn, "",
                keel::format("numkit:{}:integerUnsupported", fn));
}

inline void requireLtiModel(const Value &sys, keel::StringRef fn,
                            bool acceptFrD = false)
{
    const keel::StringRef k = ltiKindOf(sys);
    if (k == "tf" || k == "zpk" || k == "ss" || (acceptFrD && k == "frd"))
        return;
    keel::String msg = keel::format("{}: input 1 (sys) must be an LTI model struct (tf/zpk/ss", fn);
    if (acceptFrD) msg.append("/frd");
    msg.append(") — built by tf/zpk/ss");
    if (acceptFrD) msg.append("/frd");
    msg.append(" (got ");
    if (sys.isStruct()) {
        msg.append("an untagged struct");
    } else {
        keel::format_into(msg, "a {}", mtypeName(sys.type()));
    }
    msg.append(" array).");
    throw Error(msg.as_ref(), 0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
}

namespace count_detail {

template <typename... Fixed>
inline keel::usize countFixed(const Fixed &... fixed) noexcept
{
    const Value *arr[] = {&fixed...};
    for (keel::usize i = sizeof...(Fixed); i-- > 0u;) {
        if (!arr[i]->isUnset()) return i + 1u;
    }
    return 0u;
}

} // namespace count_detail

inline keel::usize countTotalArgs(const Value &a0, keel::ArrayRef<Value> opts) noexcept
{
    return opts.empty() ? count_detail::countFixed(a0) : 1u + opts.size();
}

inline keel::usize countTotalArgs(const Value &a0, const Value &a1,
                                  keel::ArrayRef<Value> opts) noexcept
{
    return opts.empty() ? count_detail::countFixed(a0, a1) : 2u + opts.size();
}

inline keel::usize countTotalArgs(const Value &a0, const Value &a1, const Value &a2,
                                  keel::ArrayRef<Value> opts) noexcept
{
    return opts.empty() ? count_detail::countFixed(a0, a1, a2) : 3u + opts.size();
}

inline keel::usize countTotalArgs(const Value &a0, const Value &a1, const Value &a2,
                                  const Value &a3, keel::ArrayRef<Value> opts) noexcept
{
    return opts.empty() ? count_detail::countFixed(a0, a1, a2, a3) : 4u + opts.size();
}

struct SisoSsData
{
    keel::usize n = 0u;
    keel::Array<keel::f64> a;
    keel::Array<keel::f64> b;
    keel::Array<keel::f64> c;
    keel::f64 d = 0.0;
    keel::f64 ts = 0.0;
};

inline SisoSsData extractSisoSs(const Value &sys, const char *fn, keel::Allocator *mr)
{
    if (!isLtiModel(sys)) {
        throw Error(keel::format("{}: input 1 (sys) must be an LTI model (tf/zpk/ss)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:kind", fn));
    }
    const Value &d = ltiStruct(sys);
    const keel::StringRef k = ltiKindOf(sys);
    Value av, bv, cv, dv;
    if (k == "ss") {
        av = d.field("A");
        bv = d.field("B");
        cv = d.field("C");
        dv = d.field("D");
    } else if (k == "tf") {
        auto [aOut, bOut, cOut, dOut] = tf2ss<4>(d.field("num"), d.field("den"), mr);
        av = keel::move(aOut);
        bv = keel::move(bOut);
        cv = keel::move(cOut);
        dv = keel::move(dOut);
    } else if (k == "zpk") {
        auto [num, den] = zp2tf<2>(d.field("z"), d.field("p"), d.field("k"), mr);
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
    out.a = av.toDoubleArray(mr);
    out.b = bv.toDoubleArray(mr);
    out.c = cv.toDoubleArray(mr);
    out.d = (dv.numel() == 0u) ? 0.0 : dv.toScalar();
    return out;
}

inline keel::Pair<keel::Array<keel::f64>, keel::Array<keel::f64>>
extractOpenLoopNumDen(const Value &sys, const char *fn, keel::Allocator *mr)
{
    if (isLtiModel(sys)) {
        const Value &d = ltiStruct(sys);
        const keel::StringRef k = ltiKindOf(sys);
        if (k == "tf")
            return {d.field("num").toDoubleArray(mr), d.field("den").toDoubleArray(mr)};
        if (k == "zpk") {
            auto [num, den] = zp2tf<2>(d.field("z"), d.field("p"), d.field("k"), mr);
            return {num.toDoubleArray(mr), den.toDoubleArray(mr)};
        }
        if (k == "ss") {
            auto [num, den] = ss2tf<2>(d.field("A"), d.field("B"),
                                       d.field("C"), d.field("D"), Value(), mr);
            return {num.toDoubleArray(mr), den.toDoubleArray(mr)};
        }
    }
    throw Error(keel::format("{}: expected an LTI model (tf/zpk/ss)", fn),
                0, 0, fn, "", keel::format("numkit:{}:kind", fn));
}

inline Value polyRoots(const Value &p, keel::Allocator *mr)
{
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty())
        throw Error("roots: argument must be a vector", 0, 0, "roots", "", "numkit:roots:notVector");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool isCplx = (p.type() == ValueType::COMPLEX);
    auto rsRes = isCplx
        ? stem::poly::roots(keel::ArrayRef<keel::c64>(p.complexData(), p.numel()), scratch.allocator())
        : stem::poly::roots(p.viewDouble(scratch), scratch.allocator());
    if (!rsRes.is_ok())
        throw Error("roots: input must not contain NaN or Inf", 0, 0, "roots", "", "numkit:roots:nonFinite");
    const keel::usize k = rsRes->size();
    if (!isCplx && !stem::poly::has_significant_imag(rsRes->as_ref())) {
        Value out = Value::matrixUninit(k, 1u, ValueType::DOUBLE, mr);
        if (k > 0u) keel::vmath::real(rsRes->data(), out.doubleDataMut(), k);
        return out;
    }
    return Value::fromCol(rsRes->as_ref(), mr);
}

inline Value polyFromRoots(const Value &r, keel::Allocator *mr)
{
    if (r.isEmpty()) return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::fromRow(stem::poly::from_roots(r.viewComplex(scratch), scratch.allocator()).as_ref(), mr);
}

BuiltinClass makeTfBuiltinClass();
BuiltinClass makeSsBuiltinClass();
BuiltinClass makeZpkBuiltinClass();
BuiltinClass makeFrdBuiltinClass();

} // namespace numkit::control::detail

// PRIVATE internal declarations and helpers for modules/control.
// Never part of the public <numkit/control.hpp> API.
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <numkit/control.hpp>
#include <numkit/ops/coercions.hpp>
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

inline bool isLtiObject(const Value &v) noexcept
{
    return v.isObject() && v.objectCount() == 1u
           && isLtiClassName(v.objectClassNameRef());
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

inline keel::String ltiKindOf(const Value &v)
{
    if (!isLtiModel(v))
        return keel::String{};
    const Value &d = ltiStruct(v);
    if (!d.hasField("kind"))
        return keel::String{};
    const Value &kf = d.field("kind");
    if (!kf.isChar() && !kf.isString())
        return keel::String{};
    return kf.toString();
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
    Value num = Value::scalar(1.0, mr);
    Value den = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
    den.doubleDataMut()[0] = 1.0;
    den.doubleDataMut()[1] = 1.0;
    den.doubleDataMut()[2] = 1.0;
    return tf(num, den, Value::scalar(0.0, mr), {}, mr);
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
    const keel::String k = ltiKindOf(sys);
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

inline keel::usize countTotalArgs(const Value &a0, keel::ArrayRef<Value> opts) noexcept
{
    if (!opts.empty()) return 1u + opts.size();
    return a0.isUnset() ? 0u : 1u;
}

inline keel::usize countTotalArgs(const Value &a0, const Value &a1,
                                  keel::ArrayRef<Value> opts) noexcept
{
    if (!opts.empty()) return 2u + opts.size();
    if (!a1.isUnset()) return 2u;
    return a0.isUnset() ? 0u : 1u;
}

inline keel::usize countTotalArgs(const Value &a0, const Value &a1, const Value &a2,
                                  keel::ArrayRef<Value> opts) noexcept
{
    if (!opts.empty()) return 3u + opts.size();
    if (!a2.isUnset()) return 3u;
    if (!a1.isUnset()) return 2u;
    return a0.isUnset() ? 0u : 1u;
}

inline keel::usize countTotalArgs(const Value &a0, const Value &a1, const Value &a2,
                                  const Value &a3, keel::ArrayRef<Value> opts) noexcept
{
    if (!opts.empty()) return 4u + opts.size();
    if (!a3.isUnset()) return 4u;
    if (!a2.isUnset()) return 3u;
    if (!a1.isUnset()) return 2u;
    return a0.isUnset() ? 0u : 1u;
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
    const keel::String k = ltiKindOf(sys);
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
        const keel::String k = ltiKindOf(sys);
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

BuiltinClass makeTfBuiltinClass();
BuiltinClass makeSsBuiltinClass();
BuiltinClass makeZpkBuiltinClass();
BuiltinClass makeFrdBuiltinClass();

} // namespace numkit::control::detail

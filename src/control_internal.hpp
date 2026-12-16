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
#include <numkit/value/coercions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>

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
    return objects::create(clsName, keel::move(state), /*isHandle=*/false, a);
}

inline bool isLtiModel(const Value &v) noexcept
{
    if (v.isObject() && objects::count(v) == 1u && isLtiClassName(objects::classNameRef(v))) {
        const ObjectState *st = objects::stateConst(v);
        return st && st->native;
    }
    return v.isStruct() && !structs::isArray(v) && v.numel() == 1u && structs::hasField(v, "kind");
}

inline const Value &ltiStruct(const Value &v) noexcept
{
    if (v.isObject() && objects::count(v) == 1u && isLtiClassName(objects::classNameRef(v))) {
        const ObjectState *st = objects::stateConst(v);
        if (st && st->native)
            return static_cast<const LtiPayload *>(st->native.get())->data;
    }
    return v;
}

inline Value *ltiDataMutPtr(Value &v)
{
    if (v.isObject() && objects::count(v) == 1u && isLtiClassName(objects::classNameRef(v))) {
        ObjectState *st = objects::stateMut(v);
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
    if (structs::hasField(d, "Ts"))
        return structs::field(d, "Ts").toScalar();
    return 0.0;
}

inline keel::StringRef ltiKindOf(const Value &v) noexcept
{
    if (!isLtiModel(v))
        return keel::StringRef{};
    const Value &d = ltiStruct(v);
    if (!structs::hasField(d, "kind"))
        return keel::StringRef{};
    const Value &kf = structs::field(d, "kind");
    if (!kf.isText())
        return keel::StringRef{};
    return kf.asStringRef();
}

inline bool isLtiKind(const Value &v, keel::StringRef want)
{
    return ltiKindOf(v) == want;
}

inline Value taggedLtiStruct(keel::StringRef kind, keel::f64 ts, keel::Allocator *mr)
{
    Value s = structs::create(mr);
    structs::fieldMut(s, "kind") = Value::fromString(kind, mr);
    structs::fieldMut(s, "Ts") = Value::scalar(ts, mr);
    return s;
}

inline Value defaultDemoSys(keel::Allocator *mr)
{
    static constexpr keel::f64 kDen[3] = {1.0, 1.0, 1.0};
    return tf(Value::scalar(1.0, mr), fromRow(keel::ArrayRef<keel::f64>(kDen, 3u), mr),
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
                             fn, argNum, argName, v.dims().toString(), mtypeName(v.type())),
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

struct LtiIoDims
{
    keel::usize ny = 1u;
    keel::usize nu = 1u;
};

struct MimoSsValues
{
    keel::usize n = 0u;
    keel::usize ny = 1u;
    keel::usize nu = 1u;
    keel::f64 ts = 0.0;
    keel::Array<keel::f64> a;
    keel::Array<keel::f64> b;
    keel::Array<keel::f64> c;
    keel::Array<keel::f64> d;
};

bool isDelayVarTf(const Value &tfStruct) noexcept;
keel::f64 validateSampleTime(const Value &tsVal, keel::StringRef fn, keel::f64 fallback = 0.0);
void validateNonZeroDen(keel::ArrayRef<keel::f64> den, keel::StringRef fn);
LtiIoDims ltiIoDims(const Value &sys);
keel::Pair<keel::Array<keel::f64>, keel::Array<keel::f64>>
tfChannelNumDenPositive(const Value &tfStruct, const Value &numElem,
                        const Value &denElem, keel::Allocator *mr);
SisoSsData extractSisoSs(const Value &sys, keel::StringRef fn, keel::Allocator *mr);
MimoSsValues extractMimoSs(const Value &sys, keel::StringRef fn, bool allowNumeric, keel::Allocator *mr);
keel::Pair<keel::Array<keel::f64>, keel::Array<keel::f64>>
extractOpenLoopNumDen(const Value &sys, keel::StringRef fn, keel::Allocator *mr);
Value collapseRealIfZeroImag(const Value &v, keel::Allocator *mr);
Value polyRoots(const Value &p, keel::Allocator *mr);
Value polyFromRoots(const Value &r, keel::Allocator *mr);

BuiltinClass makeTfBuiltinClass();
BuiltinClass makeSsBuiltinClass();
BuiltinClass makeZpkBuiltinClass();
BuiltinClass makeFrdBuiltinClass();

} // namespace numkit::control::detail

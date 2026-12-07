// src/c_api.cpp
//
// Self-contained C-ABI implementation for `numkit/control`.
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/control.hpp>
#include <numkit/control/c_api.h>
#include <numkit/ops/rng_context.hpp>
#include <numkit/sys/lite_context.hpp>
#include <numkit/value/c_api_bridge.hpp>

struct numkit_control_ctx_s {
    numkit::ops::RngContext rng;
    numkit::sys::LitePluginContext ctx;

    numkit_control_ctx_s() : ctx(&rng)
    {
        numkit::control::install(ctx);
    }
};

namespace {

constexpr const char *kToolboxNs = "control";

template <typename InvokeFn>
int runDispatch(const numkit_val *const *args,
                keel::usize nargs,
                keel::usize nargout,
                numkit_val **outs,
                numkit_error *err,
                InvokeFn &&doInvoke) noexcept
{
    return numkit::c_abi::runDispatch(args, nargs, nargout, outs, err,
                                      "Unknown C++ exception in numkit_control",
                                      keel::forward<InvokeFn>(doInvoke));
}

} // namespace

extern "C" {

numkit_control_ctx *numkit_control_ctx_create(numkit_error *err)
{
    numkit::c_abi::clearError(err);
    try {
        return new numkit_control_ctx_s();
    } catch (const std::exception &ex) {
        numkit::c_abi::setError(err, 1, ex.what());
        return nullptr;
    } catch (...) {
        numkit::c_abi::setError(err, 1, "Unknown C++ exception in numkit_control_ctx_create");
        return nullptr;
    }
}

void numkit_control_ctx_destroy(numkit_control_ctx *ctx)
{
    delete ctx;
}

void numkit_control_seed_rng(numkit_control_ctx *ctx, keel::u64 seed)
{
    if (ctx) ctx->rng.seed(seed);
}

int numkit_control_has_function(const numkit_control_ctx *ctx, const char *name)
{
    if (!ctx || !name || !*name) return 0;
    try {
        return ctx->ctx.hasFunction(kToolboxNs, name) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int numkit_control_register_fn(numkit_control_ctx *ctx,
                               const char *name,
                               numkit_host_fn fn,
                               void *user_data,
                               numkit_error *err)
{
    numkit::c_abi::clearError(err);
    if (!ctx || !name || !*name || !fn) {
        numkit::c_abi::setError(err, 1, "Invalid arguments to numkit_control_register_fn");
        return 1;
    }
    try {
        ctx->ctx.registerHostCallback(
            kToolboxNs,
            name,
            &numkit::c_abi::hostCallbackTrampoline<numkit::CallContext>,
            reinterpret_cast<numkit::OpaqueFnPtr>(fn),
            user_data);
        return 0;
    } catch (const std::exception &ex) {
        numkit::c_abi::setError(err, 1, ex.what());
        return 1;
    } catch (...) {
        numkit::c_abi::setError(err, 1, "Unknown C++ exception in numkit_control_register_fn");
        return 1;
    }
}

const numkit_fn *numkit_control_resolve(const numkit_control_ctx *ctx, const char *name)
{
    if (!ctx || !name || !*name) return nullptr;
    try {
        const numkit::ExternalFunc *fn = ctx->ctx.resolve(kToolboxNs, name);
        return reinterpret_cast<const numkit_fn *>(fn);
    } catch (...) {
        return nullptr;
    }
}

int numkit_control_invoke(numkit_control_ctx *ctx,
                          const numkit_fn *fn,
                          const numkit_val *const *args,
                          keel::usize nargs,
                          keel::usize nargout,
                          numkit_val **outs,
                          numkit_error *err)
{
    if (!ctx || !fn) {
        numkit::c_abi::setError(err, 1, "Null context or pre-resolved function pointer");
        return 1;
    }
    const auto *extFn = reinterpret_cast<const numkit::ExternalFunc *>(fn);
    return runDispatch(args, nargs, nargout, outs, err,
                       [&](keel::ArrayRef<numkit::Value> inSpan,
                           keel::usize nOut,
                           keel::MutArrayRef<numkit::Value> outSpan) {
                           ctx->ctx.invokeResolved(extFn, inSpan, nOut, outSpan);
                       });
}

int numkit_control_call(numkit_control_ctx *ctx,
                        const char *name,
                        const numkit_val *const *args,
                        keel::usize nargs,
                        keel::usize nargout,
                        numkit_val **outs,
                        numkit_error *err)
{
    if (!ctx || !name || !*name) {
        numkit::c_abi::setError(err, 1, "Null context or empty function name");
        return 1;
    }
    return runDispatch(args, nargs, nargout, outs, err,
                       [&](keel::ArrayRef<numkit::Value> inSpan,
                           keel::usize nOut,
                           keel::MutArrayRef<numkit::Value> outSpan) {
                           ctx->ctx.invoke(kToolboxNs, name, inSpan, nOut, outSpan);
                       });
}

keel::usize numkit_control_format(const numkit_control_ctx *ctx,
                                  const numkit_val *v,
                                  char *buf,
                                  keel::usize buf_cap)
{
    if (!ctx || !v) {
        if (buf && buf_cap > 0u) buf[0] = '\0';
        return 0u;
    }
    try {
        keel::String s = ctx->ctx.formatValue(numkit::c_abi::unboxValue(v));
        if (!buf || buf_cap == 0u) return s.size();
        const keel::usize n = keel::min(s.size(), buf_cap - 1u);
        if (n > 0u) keel::mem_copy(buf, s.data(), n);
        buf[n] = '\0';
        return s.size();
    } catch (...) {
        if (buf && buf_cap > 0u) buf[0] = '\0';
        return 0u;
    }
}

} // extern "C"

// Registration table and dynamic plugin entry point for numkit_control.

#include "control_internal.hpp"

#include <keel/ref.h>

#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::control {

namespace {

using sys::entry;
using sys::entryMulti;
using sys::entryMultiOpts;

constexpr BuiltinEntry kControlBuiltins[] = {
    entry<"tf",   &tf,   0u>(),
    entry<"zpk",  &zpk,  0u>(),
    entry<"ss",   &ss,   0u>(),
    entry<"filt", &filt, 0u>(),
    entry<"frd",  &frd,  0u>(),

    entryMultiOpts<"tfdata",  1u, 1u, 3u, &tfdata>(),
    entryMultiOpts<"zpkdata", 1u, 1u, 4u, &zpkdata>(),
    entryMultiOpts<"ssdata",  1u, 1u, 5u, &ssdata>(),
    entryMultiOpts<"frdata",  1u, 1u, 3u, &frdata>(),
    entryMulti<"ord2", 2u, 2u, 4u, &ord2>(),

    entry<"ss2ss",   &ss2ss,   2u>(),
    entry<"minreal", &minreal, 1u>(),
    entry<"modred",  &modred,  2u>(),
    entryMulti<"tf2ss", 2u, 2u, 4u, &tf2ss>(),
    entryMulti<"ss2tf", 4u, 5u, 2u, &ss2tf>(),
    entryMulti<"tf2zp", 2u, 2u, 3u, &tf2zp>(),
    entryMulti<"zp2tf", 3u, 3u, 2u, &zp2tf>(),

    entry<"isct",     &isct>(),
    entry<"isdt",     &isdt>(),
    entry<"issiso",   &issiso>(),
    entry<"isproper", &isproper, 1u>(),
    entry<"isstable", &isstable, 1u>(),
    entry<"order",    &order>(),
    entry<"pole",     &pole, 1u>(),
    entryMultiOpts<"zero", 1u, 1u, 2u, &zero>(),
    entryMulti<"damp", 1u, 2u, 3u, &damp>(),
    entryMultiOpts<"pzmap", 1u, 1u, 2u, &pzmap>(),
    entry<"isstatic", &isstatic, 1u>(),
    entry<"tzero",    &tzero,    1u>(),

    entry<"series",   &series,   2u>(),
    entry<"parallel", &parallel, 2u>(),
    entry<"feedback", &feedback, 2u>(),

    entryMultiOpts<"step",        0u, 2u, 3u, &step>(),
    entryMultiOpts<"impulse",     0u, 2u, 3u, &impulse>(),
    entryMultiOpts<"impulse_lti", 0u, 2u, 3u, &impulse>(),
    entryMultiOpts<"initial",     2u, 3u, 3u, &initial>(),
    entryMultiOpts<"lsim",        2u, 4u, 3u, &lsim>(),

    entry<"evalfr",   &evalfr>(),
    entryMultiOpts<"freqresp", 1u, 2u, 2u, &freqresp>(),
    entryMultiOpts<"bode",    0u, 2u, 3u, &bode>(),
    entryMultiOpts<"nyquist", 0u, 2u, 3u, &nyquist>(),
    entryMultiOpts<"rlocus",  0u, 2u, 2u, &rlocus>(),

    entry<"dcgain",    &dcgain,    1u>(),
    entryMultiOpts<"margin", 0u, 1u, 4u, &margin>(),
    entry<"stepinfo",  &stepinfo,  1u>(),
    entryMulti<"hinfnorm", 1u, 3u, 2u, &hinfnorm>(),
    entry<"allmargin", &allmargin, 1u>(),

    entryMulti<"c2d", 2u, 3u, 2u, &c2d>(),
    entry<"d2c", &d2c, 1u>(),

    entry<"ctrb", &ctrb, 1u>(),
    entry<"obsv", &obsv, 1u>(),
    entry<"gram", &gram>(),
    entryMultiOpts<"covar", 2u, 2u, 2u, &covar>(),
    entry<"acker", &acker>(),
    entryMulti<"place", 3u, 3u, 2u, &place>(),

    entry<"lyap",  &lyap,  2u>(),
    entry<"dlyap", &dlyap, 2u>(),

    entryMultiOpts<"care", 3u, 4u, 3u, &care>(),
    entryMultiOpts<"dare", 3u, 4u, 3u, &dare>(),
    entryMulti<"lqr",  3u, 5u, 3u, &lqr>(),
    entryMulti<"dlqr", 3u, 5u, 3u, &dlqr>(),
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerClass(detail::makeTfBuiltinClass());
    ctx.registerClass(detail::makeSsBuiltinClass());
    ctx.registerClass(detail::makeZpkBuiltinClass());
    ctx.registerClass(detail::makeFrdBuiltinClass());
    ctx.registerFunctions("control", keel::ArrayRef<BuiltinEntry>(kControlBuiltins));
}

} // namespace numkit::control

#if !defined(NUMKIT_STATIC_PLUGIN)
extern "C" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::control::install(ctx);
    return true;
}
#endif

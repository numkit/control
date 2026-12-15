/// @file control.hpp
/// @defgroup group_control Control System Toolbox
/// @brief LTI models (`tf`, `zpk`, `ss`, `filt`, `frd`), conversions, interconnections, responses, analysis, discretization, and state-space design.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_CONTROL_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_PLUGIN_BUILD)
#      define NUMKIT_CONTROL_API __declspec(dllexport)
#    elif defined(NUMKIT_CONTROL_STATIC)
#      define NUMKIT_CONTROL_API
#    else
#      define NUMKIT_CONTROL_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_CONTROL_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_CONTROL_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::control {

/// @addtogroup group_control
/// @{

/// @brief Register all `control.*` builtins and LTI classes into a plugin context.
/// @param ctx  Target plugin context receiving the `control` entries and LTI types.
NUMKIT_CONTROL_API void install(PluginContext &ctx);

// ── LTI Model Constructors & Data Extractors ─────────────────────────────────

/// @brief Create a transfer-function LTI model (`tf(num, den[, Ts])` or `tf('s')`).
/// @param num   Numerator polynomial/cell, variable string, or existing LTI model.
/// @param den   Denominator polynomial/cell (or sample time when \p num is a variable name).
/// @param ts    Sample time (`0` continuous, `>0` discrete, `-1` unspecified discrete).
/// @param opts  Additional trailing options or property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `tf` model object.
[[nodiscard]] NUMKIT_CONTROL_API Value tf(const Value &num = Value(), const Value &den = Value(), const Value &ts = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Create a zero-pole-gain LTI model (`zpk(z, p, k[, Ts])` or `zpk('s')`).
/// @param z     Zeros vector, variable string, gain scalar, or existing LTI model.
/// @param p     Poles vector (or sample time when \p z is a variable name).
/// @param k     Scalar gain.
/// @param ts    Sample time (`0` continuous, `>0` discrete, `-1` unspecified discrete).
/// @param opts  Additional trailing options or property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `zpk` model object.
[[nodiscard]] NUMKIT_CONTROL_API Value zpk(const Value &z = Value(), const Value &p = Value(), const Value &k = Value(), const Value &ts = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Create a state-space LTI model (`ss(A, B, C, D[, Ts])`).
/// @param a     State matrix (`n x n`), static gain matrix, or existing LTI model.
/// @param b     Input matrix (`n x m`).
/// @param c     Output matrix (`p x n`).
/// @param d     Feedthrough matrix (`p x m`).
/// @param ts    Sample time (`0` continuous, `>0` discrete, `-1` unspecified discrete).
/// @param opts  Additional trailing options or property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `ss` model object.
[[nodiscard]] NUMKIT_CONTROL_API Value ss(const Value &a = Value(), const Value &b = Value(), const Value &c = Value(), const Value &d = Value(), const Value &ts = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Create a discrete transfer-function model in `z^-1` (`filt(num, den[, Ts])`).
/// @param num   Numerator polynomial/cell in ascending powers of `z^-1`.
/// @param den   Denominator polynomial/cell in ascending powers of `z^-1`.
/// @param ts    Sample time (`-1` unspecified discrete by default).
/// @param opts  Additional trailing options or property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `tf` model object with variable `"z^-1"`.
[[nodiscard]] NUMKIT_CONTROL_API Value filt(const Value &num = Value(), const Value &den = Value(), const Value &ts = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Create a frequency-response data LTI model (`frd(response, frequency[, Ts])`).
/// @param response   Frequency-response samples vector.
/// @param frequency  Frequency vector in rad/s.
/// @param ts         Sample time (`0` continuous, `>0` discrete).
/// @param opts       Additional trailing options or property pairs.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           `frd` model object.
[[nodiscard]] NUMKIT_CONTROL_API Value frd(const Value &response = Value(), const Value &frequency = Value(), const Value &ts = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Extract numerator and denominator from an LTI model (`[num, den] = tfdata(sys[, 'v'])`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional `'v'` flag and trailing options.
/// @param outs  Output slice `[num[, den[, Ts]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void tfdata(const Value &sys, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional `'v'` flag and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Numerator output `num`.
[[nodiscard]] inline Value tfdata(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; tfdata(sys, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref tfdata returning `[num, den]` or `[num, den, Ts]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional `'v'` flag and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[num, den]` or `[num, den, Ts]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> tfdata(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; tfdata(sys, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Extract zeros, poles, and gain from an LTI model (`[z, p, k] = zpkdata(sys[, 'v'])`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional `'v'` flag and trailing options.
/// @param outs  Output slice `[z[, p[, k]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void zpkdata(const Value &sys, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional `'v'` flag and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Zeros output `z`.
[[nodiscard]] inline Value zpkdata(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; zpkdata(sys, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref zpkdata returning `[z, p]`, `[z, p, k]`, or `[z, p, k, Ts]`.
/// @tparam N    Output arity in `[2, 4]`.
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional `'v'` flag and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple of zeros, poles, gain, and optional sample time.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> zpkdata(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; zpkdata(sys, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Extract state-space matrices from an LTI model (`[A, B, C, D] = ssdata(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param outs  Output slice `[A[, B[, C[, D]]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void ssdata(const Value &sys, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      State matrix `A`.
[[nodiscard]] inline Value ssdata(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; ssdata(sys, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref ssdata returning `[A, B]`, `[A, B, C]`, `[A, B, C, D]`, or `[A, B, C, D, Ts]`.
/// @tparam N    Output arity in `[2, 5]`.
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple of state-space matrices and optional sample time.
template <keel::usize N> requires (N >= 2u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ssdata(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; ssdata(sys, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Extract response and frequency vectors from an `frd` model (`[resp, freq] = frdata(sys)`).
/// @param sys   `frd` model object.
/// @param opts  Optional `'v'` flag and trailing arguments.
/// @param outs  Output slice `[resp[, freq]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void frdata(const Value &sys, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   `frd` model object.
/// @param opts  Optional `'v'` flag and trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Response vector `resp`.
[[nodiscard]] inline Value frdata(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; frdata(sys, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref frdata returning `[resp, freq]` or `[resp, freq, Ts]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   `frd` model object.
/// @param opts  Optional `'v'` flag and trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[resp, freq]` or `[resp, freq, Ts]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> frdata(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; frdata(sys, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Second-order prototype system (`[num, den] = ord2(wn, z)` or `[A, B, C, D] = ord2(wn, z)`).
/// @param wn    Natural frequency (real scalar, rad/s).
/// @param z     Damping ratio (real scalar).
/// @param outs  Output slice (`<= 2`: `[num, den]`, `>= 3`: `[A, B, C, D]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void ord2(const Value &wn, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param wn  Natural frequency (real scalar, rad/s).
/// @param z   Damping ratio (real scalar).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Numerator scalar `num = 1`.
[[nodiscard]] inline Value ord2(const Value &wn, const Value &z, keel::Allocator *mr = nullptr) {
    Value out; ord2(wn, z, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref ord2 returning `[num, den]` (`N == 2`) or `[A, B, C, D]` (`N == 3, 4`).
/// @tparam N  Output arity in `[2, 4]`.
/// @param wn  Natural frequency (real scalar, rad/s).
/// @param z   Damping ratio (real scalar).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple of transfer-function or state-space matrices.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> ord2(const Value &wn, const Value &z, keel::Allocator *mr = nullptr) {
    Value buf[N]; ord2(wn, z, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief State-space similarity coordinate transformation (`ss2ss(sys, T)`).
/// @param sys   State-space model (`ss`).
/// @param t     Invertible `n x n` transformation matrix.
/// @param opts  Additional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Transformed `ss` model.
[[nodiscard]] NUMKIT_CONTROL_API Value ss2ss(const Value &sys, const Value &t, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Model order reduction by state elimination (`modred(sys, elim[, method])`).
/// @param sys     State-space or LTI model.
/// @param elim    1-based state indices to eliminate.
/// @param method  Reduction method name (`"matchdc"` or `"truncate"`).
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Reduced `ss` model.
[[nodiscard]] NUMKIT_CONTROL_API Value modred(const Value &sys, const Value &elim, const Value &method = Value(), keel::Allocator *mr = nullptr);

// ── Representation Conversions & Minimal Realization ─────────────────────────

/// @brief Cancel matching pole-zero pairs (`minreal(sys[, tol])`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param tol   Relative cancellation tolerance (`<= 0` selects `sqrt(eps)`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Reduced minimal LTI model.
[[nodiscard]] NUMKIT_CONTROL_API Value minreal(const Value &sys, const Value &tol = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert SISO transfer-function coefficients to controllable canonical state-space (`[A, B, C, D] = tf2ss(num, den)`).
/// @param num   Numerator polynomial vector.
/// @param den   Denominator polynomial vector.
/// @param outs  Output slice `[A[, B[, C[, D]]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void tf2ss(const Value &num, const Value &den, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param num  Numerator polynomial vector.
/// @param den  Denominator polynomial vector.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     State matrix `A`.
[[nodiscard]] inline Value tf2ss(const Value &num, const Value &den, keel::Allocator *mr = nullptr) {
    Value out; tf2ss(num, den, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref tf2ss returning `[A, B]`, `[A, B, C]`, or `[A, B, C, D]`.
/// @tparam N    Output arity in `[2, 4]`.
/// @param num   Numerator polynomial vector.
/// @param den   Denominator polynomial vector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple of canonical state-space matrices.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> tf2ss(const Value &num, const Value &den, keel::Allocator *mr = nullptr) {
    Value buf[N]; tf2ss(num, den, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Convert state-space matrices to transfer-function polynomials (`[num, den] = ss2tf(A, B, C, D[, iu])`).
/// @param a     State matrix (`n x n`).
/// @param b     Input matrix (`n x nin`).
/// @param c     Output row (`1 x n`).
/// @param d     Feedthrough matrix (`1 x nin`).
/// @param iu    Optional 1-based input index (default `1`).
/// @param outs  Output slice `[num[, den]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void ss2tf(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   State matrix (`n x n`).
/// @param b   Input matrix (`n x nin`).
/// @param c   Output row (`1 x n`).
/// @param d   Feedthrough matrix (`1 x nin`).
/// @param iu  Optional 1-based input index (default `1`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Numerator polynomial vector `num`.
[[nodiscard]] inline Value ss2tf(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu = Value(), keel::Allocator *mr = nullptr) {
    Value out; ss2tf(a, b, c, d, iu, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref ss2tf returning `[num, den]`.
/// @tparam N   Output arity (`2`).
/// @param a    State matrix (`n x n`).
/// @param b    Input matrix (`n x nin`).
/// @param c    Output row (`1 x n`).
/// @param d    Feedthrough matrix (`1 x nin`).
/// @param iu   Optional 1-based input index (default `1`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `[num, den]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> ss2tf(const Value &a, const Value &b, const Value &c, const Value &d, const Value &iu = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; ss2tf(a, b, c, d, iu, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Convert transfer-function coefficients to zero-pole-gain form (`[z, p, k] = tf2zp(num, den)`).
/// @param num   Numerator polynomial vector.
/// @param den   Denominator polynomial vector.
/// @param outs  Output slice `[z[, p[, k]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void tf2zp(const Value &num, const Value &den, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param num  Numerator polynomial vector.
/// @param den  Denominator polynomial vector.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Column vector of zeros `z`.
[[nodiscard]] inline Value tf2zp(const Value &num, const Value &den, keel::Allocator *mr = nullptr) {
    Value out; tf2zp(num, den, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref tf2zp returning `[z, p]` or `[z, p, k]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param num   Numerator polynomial vector.
/// @param den   Denominator polynomial vector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple of zeros, poles, and gain.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> tf2zp(const Value &num, const Value &den, keel::Allocator *mr = nullptr) {
    Value buf[N]; tf2zp(num, den, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Convert zero-pole-gain representation to transfer-function polynomials (`[num, den] = zp2tf(z, p, k)`).
/// @param z     Zeros vector.
/// @param p     Poles vector.
/// @param k     Scalar gain.
/// @param outs  Output slice `[num[, den]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void zp2tf(const Value &z, const Value &p, const Value &k, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param z   Zeros vector.
/// @param p   Poles vector.
/// @param k   Scalar gain.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Numerator polynomial row `num`.
[[nodiscard]] inline Value zp2tf(const Value &z, const Value &p, const Value &k, keel::Allocator *mr = nullptr) {
    Value out; zp2tf(z, p, k, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref zp2tf returning `[num, den]`.
/// @tparam N  Output arity (`2`).
/// @param z   Zeros vector.
/// @param p   Poles vector.
/// @param k   Scalar gain.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[num, den]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> zp2tf(const Value &z, const Value &p, const Value &k, keel::Allocator *mr = nullptr) {
    Value buf[N]; zp2tf(z, p, k, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Model Predicates & Analytic Properties ───────────────────────────────────

/// @brief Check whether an LTI model is continuous-time (`Ts == 0`).
/// @param sys  LTI model.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Logical scalar `true` when `Ts == 0`.
[[nodiscard]] NUMKIT_CONTROL_API Value isct(const Value &sys, keel::Allocator *mr = nullptr);

/// @brief Check whether an LTI model is discrete-time (`Ts > 0` or `Ts == -1`).
/// @param sys  LTI model.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Logical scalar `true` when discrete-time.
[[nodiscard]] NUMKIT_CONTROL_API Value isdt(const Value &sys, keel::Allocator *mr = nullptr);

/// @brief Check whether an LTI model is single-input single-output (`issiso(sys)`).
/// @param sys  LTI model (`tf`, `zpk`, `ss`, or `frd`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Logical scalar.
[[nodiscard]] NUMKIT_CONTROL_API Value issiso(const Value &sys, keel::Allocator *mr = nullptr);

/// @brief Check whether an LTI model is proper (`isproper(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, `ss`, or `frd`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical scalar.
[[nodiscard]] NUMKIT_CONTROL_API Value isproper(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Check whether an LTI model or polynomial denominator is stable (`isstable(sys)`).
/// @param sys   LTI model, square matrix, or filter vector.
/// @param arg2  Optional second argument for signal filter forwarding.
/// @param arg3  Optional third argument for signal filter forwarding.
/// @param ctx   Optional plugin context for signal-filter fallback (`nullptr` skips forwarding).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical scalar indicating stability.
[[nodiscard]] NUMKIT_CONTROL_API Value isstable(const Value &sys, const Value &arg2 = Value(), const Value &arg3 = Value(), PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Return the dynamic order of an LTI model (`order(sys)`).
/// @param sys  LTI model (`tf`, `zpk`, or `ss`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Scalar state/polynomial order.
[[nodiscard]] NUMKIT_CONTROL_API Value order(const Value &sys, keel::Allocator *mr = nullptr);

/// @brief Compute system poles (`pole(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, `ss`) or square matrix.
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of poles.
[[nodiscard]] NUMKIT_CONTROL_API Value pole(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute SISO transmission zeros and gain (`[z, gain] = zero(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param outs  Output slice `[z[, gain]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void zero(const Value &sys, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of zeros.
[[nodiscard]] inline Value zero(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; zero(sys, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref zero returning `[z, gain]`.
/// @tparam N    Output arity (`2`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[z, gain]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> zero(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; zero(sys, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Natural frequencies and damping ratios of system poles (`[wn, zeta, p] = damp(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, `ss`) or square matrix.
/// @param opt   Optional sample-time or unit option.
/// @param outs  Output slice `[wn[, zeta[, p]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void damp(const Value &sys, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys  LTI model (`tf`, `zpk`, `ss`) or square matrix.
/// @param opt  Optional sample-time or unit option.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Column vector of natural frequencies `wn`.
[[nodiscard]] inline Value damp(const Value &sys, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value out; damp(sys, opt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref damp returning `[wn, zeta]` or `[wn, zeta, p]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   LTI model (`tf`, `zpk`, `ss`) or square matrix.
/// @param opt   Optional sample-time or unit option.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple of natural frequencies, damping ratios, and poles.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> damp(const Value &sys, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; damp(sys, opt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Compute poles and zeros of an LTI model (`[p, z] = pzmap(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param outs  Output slice `[p[, z]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void pzmap(const Value &sys, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of poles `p`.
[[nodiscard]] inline Value pzmap(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; pzmap(sys, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref pzmap returning `[p, z]`.
/// @tparam N    Output arity (`2`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[p, z]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> pzmap(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; pzmap(sys, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Check whether an LTI model is a static gain (`isstatic(sys)`).
/// @param sys  LTI model (`tf`, `zpk`, or `ss`).
/// @param opt  Optional tolerance/mode argument.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Logical scalar `true` when `order(sys) == 0`.
[[nodiscard]] NUMKIT_CONTROL_API Value isstatic(const Value &sys, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Compute invariant/transmission zeros (`tzero(sys)`).
/// @param sys   SISO LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of transmission zeros.
[[nodiscard]] NUMKIT_CONTROL_API Value tzero(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Block-Diagram Interconnections ───────────────────────────────────────────

/// @brief Series cascade interconnection of two LTI blocks (`series(sys1, sys2)`).
/// @param sys1  First LTI model or scalar gain.
/// @param sys2  Second LTI model or scalar gain.
/// @param opts  Optional trailing connection indices/options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Cascaded `tf` model.
[[nodiscard]] NUMKIT_CONTROL_API Value series(const Value &sys1, const Value &sys2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Parallel sum interconnection of two LTI blocks (`parallel(sys1, sys2)`).
/// @param sys1  First LTI model or scalar gain.
/// @param sys2  Second LTI model or scalar gain.
/// @param opts  Optional trailing connection indices/options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Parallel `tf` model.
[[nodiscard]] NUMKIT_CONTROL_API Value parallel(const Value &sys1, const Value &sys2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Feedback interconnection of forward and feedback blocks (`feedback(G, H[, sign])`).
/// @param g     Forward-path LTI model or scalar gain.
/// @param h     Feedback-path LTI model or scalar gain.
/// @param sign  Feedback sign (`-1` for negative feedback by default, or `+1`).
/// @param opts  Optional trailing connection indices/options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Closed-loop `tf` model.
[[nodiscard]] NUMKIT_CONTROL_API Value feedback(const Value &g, const Value &h, const Value &sign = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Time-Domain Responses ────────────────────────────────────────────────────

/// @brief Unit-step response of an LTI model (`[y, t, x] = step(sys[, tFinal_or_t])`).
/// @param sys   LTI model (or numerator polynomial when \p tArg is denominator).
/// @param tArg  Final time, explicit time vector, denominator polynomial, or empty/unset.
/// @param opts  Optional time argument (in polynomial form) or trailing options.
/// @param outs  Output slice `[y[, t[, x]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void step(const Value &sys, const Value &tArg, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (or numerator polynomial when \p tArg is denominator).
/// @param tArg  Final time, explicit time vector, denominator polynomial, or empty/unset.
/// @param opts  Optional time argument or trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Output trajectory column vector `y`.
[[nodiscard]] inline Value step(const Value &sys = Value(), const Value &tArg = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; step(sys, tArg, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref step returning `[y, t]` or `[y, t, x]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   LTI model (or numerator polynomial when \p tArg is denominator).
/// @param tArg  Final time, explicit time vector, denominator polynomial, or empty/unset.
/// @param opts  Optional time argument or trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[y, t]` or `[y, t, x]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> step(const Value &sys = Value(), const Value &tArg = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; step(sys, tArg, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Unit-impulse response of an LTI model (`[y, t, x] = impulse(sys[, tFinal_or_t])`).
/// @param sys   LTI model (or numerator polynomial when \p tArg is denominator).
/// @param tArg  Final time, explicit time vector, denominator polynomial, or empty/unset.
/// @param opts  Optional time argument or trailing options.
/// @param outs  Output slice `[y[, t[, x]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void impulse(const Value &sys, const Value &tArg, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (or numerator polynomial when \p tArg is denominator).
/// @param tArg  Final time, explicit time vector, denominator polynomial, or empty/unset.
/// @param opts  Optional time argument or trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Output trajectory column vector `y`.
[[nodiscard]] inline Value impulse(const Value &sys = Value(), const Value &tArg = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; impulse(sys, tArg, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref impulse returning `[y, t]` or `[y, t, x]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   LTI model (or numerator polynomial when \p tArg is denominator).
/// @param tArg  Final time, explicit time vector, denominator polynomial, or empty/unset.
/// @param opts  Optional time argument or trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[y, t]` or `[y, t, x]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> impulse(const Value &sys = Value(), const Value &tArg = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; impulse(sys, tArg, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Initial-condition response of an LTI model (`[y, t, x] = initial(sys, x0[, tFinal_or_t])`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param x0    Initial state vector.
/// @param tArg  Final time, explicit time vector, or empty/unset.
/// @param opts  Optional trailing options.
/// @param outs  Output slice `[y[, t[, x]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void initial(const Value &sys, const Value &x0, const Value &tArg, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param x0    Initial state vector.
/// @param tArg  Final time, explicit time vector, or empty/unset.
/// @param opts  Optional trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Output trajectory column vector `y`.
[[nodiscard]] inline Value initial(const Value &sys, const Value &x0, const Value &tArg = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; initial(sys, x0, tArg, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref initial returning `[y, t]` or `[y, t, x]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param x0    Initial state vector.
/// @param tArg  Final time, explicit time vector, or empty/unset.
/// @param opts  Optional trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[y, t]` or `[y, t, x]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> initial(const Value &sys, const Value &x0, const Value &tArg = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; initial(sys, x0, tArg, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Linear time simulation with arbitrary input (`[y, t, x] = lsim(sys, u[, t[, x0]])`).
/// @param sys   LTI model (or `num` / `A` matrix in matrix forms).
/// @param u     Input samples array (or `den` / `B` in matrix forms).
/// @param t     Time grid vector (or `u` / `C` in matrix forms).
/// @param x0    Initial state vector (or `t` / `D` in matrix forms).
/// @param opts  Trailing simulation/matrix-form arguments.
/// @param outs  Output slice `[y[, t[, x]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void lsim(const Value &sys, const Value &u, const Value &t, const Value &x0, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model.
/// @param u     Input samples array.
/// @param t     Time grid vector.
/// @param x0    Initial state vector.
/// @param opts  Trailing simulation/matrix-form arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Simulated output array `y`.
[[nodiscard]] inline Value lsim(const Value &sys, const Value &u, const Value &t = Value(), const Value &x0 = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; lsim(sys, u, t, x0, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref lsim returning `[y, t]` or `[y, t, x]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   LTI model.
/// @param u     Input samples array.
/// @param t     Time grid vector.
/// @param x0    Initial state vector.
/// @param opts  Trailing simulation/matrix-form arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[y, t]` or `[y, t, x]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> lsim(const Value &sys, const Value &u, const Value &t = Value(), const Value &x0 = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; lsim(sys, u, t, x0, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Frequency-Domain Responses ───────────────────────────────────────────────

/// @brief Evaluate transfer function at a single frequency (`evalfr(sys, f)`).
/// @param sys  LTI model (`tf`, `zpk`, or `ss`).
/// @param f    Frequency scalar in rad/s.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Complex scalar response `H`.
[[nodiscard]] NUMKIT_CONTROL_API Value evalfr(const Value &sys, const Value &f, keel::Allocator *mr = nullptr);

/// @brief Evaluate frequency response over a frequency vector (`[H, wout] = freqresp(sys[, w])`).
/// @param sys   LTI model (`tf`, `zpk`, `ss`, or `frd`).
/// @param w     Optional frequency vector in rad/s (auto-generated when empty/unset).
/// @param opts  Optional trailing arguments.
/// @param outs  Output slice `[H[, wout]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void freqresp(const Value &sys, const Value &w, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, `ss`, or `frd`).
/// @param w     Optional frequency vector in rad/s (auto-generated when empty/unset).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Frequency response array `H`.
[[nodiscard]] inline Value freqresp(const Value &sys, const Value &w = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; freqresp(sys, w, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref freqresp returning `[H, wout]`.
/// @tparam N    Output arity (`2`).
/// @param sys   LTI model (`tf`, `zpk`, `ss`, or `frd`).
/// @param w     Optional frequency vector in rad/s (auto-generated when empty/unset).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[H, wout]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> freqresp(const Value &sys, const Value &w = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; freqresp(sys, w, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Bode magnitude and phase response (`[mag, phase, w] = bode(sys[, w])`).
/// @param sys   LTI model (or numerator polynomial when \p w is denominator).
/// @param w     Frequency vector, denominator polynomial, or empty/unset.
/// @param opts  Optional frequency vector (in polynomial form) or trailing options.
/// @param outs  Output slice `[mag[, phase[, w]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void bode(const Value &sys, const Value &w, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (or numerator polynomial when \p w is denominator).
/// @param w     Frequency vector, denominator polynomial, or empty/unset.
/// @param opts  Optional trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Linear magnitude array `mag`.
[[nodiscard]] inline Value bode(const Value &sys = Value(), const Value &w = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; bode(sys, w, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref bode returning `[mag, phase]` or `[mag, phase, w]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   LTI model (or numerator polynomial when \p w is denominator).
/// @param w     Frequency vector, denominator polynomial, or empty/unset.
/// @param opts  Optional trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[mag, phase]` or `[mag, phase, w]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> bode(const Value &sys = Value(), const Value &w = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; bode(sys, w, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Nyquist frequency response (`[re, im, w] = nyquist(sys[, w])`).
/// @param sys   LTI model (or numerator polynomial when \p w is denominator).
/// @param w     Frequency vector, denominator polynomial, or empty/unset.
/// @param opts  Optional trailing options.
/// @param outs  Output slice `[re[, im[, w]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void nyquist(const Value &sys, const Value &w, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (or numerator polynomial when \p w is denominator).
/// @param w     Frequency vector, denominator polynomial, or empty/unset.
/// @param opts  Optional trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Real-part vector `re`.
[[nodiscard]] inline Value nyquist(const Value &sys = Value(), const Value &w = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; nyquist(sys, w, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref nyquist returning `[re, im]` or `[re, im, w]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param sys   LTI model (or numerator polynomial when \p w is denominator).
/// @param w     Frequency vector, denominator polynomial, or empty/unset.
/// @param opts  Optional trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[re, im]` or `[re, im, w]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> nyquist(const Value &sys = Value(), const Value &w = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; nyquist(sys, w, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Evans root locus of an LTI model (`[r, k] = rlocus(sys[, k])`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param k     Optional vector of loop gains (auto sweep when empty/unset).
/// @param opts  Optional trailing options.
/// @param outs  Output slice `[r[, k]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void rlocus(const Value &sys, const Value &k, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param k     Optional vector of loop gains (auto sweep when empty/unset).
/// @param opts  Optional trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Complex matrix of closed-loop roots `r`.
[[nodiscard]] inline Value rlocus(const Value &sys = Value(), const Value &k = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; rlocus(sys, k, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref rlocus returning `[r, k]`.
/// @tparam N    Output arity (`2`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param k     Optional vector of loop gains (auto sweep when empty/unset).
/// @param opts  Optional trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[r, k]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> rlocus(const Value &sys = Value(), const Value &k = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; rlocus(sys, k, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Steady-State, Stability Margins & Norms ──────────────────────────────────

/// @brief DC steady-state gain of an LTI model (`dcgain(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar steady-state gain.
[[nodiscard]] NUMKIT_CONTROL_API Value dcgain(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Gain and phase stability margins (`[Gm, Pm, Wcg, Wcp] = margin(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param outs  Output slice `[Gm[, Pm[, Wcg[, Wcp]]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void margin(const Value &sys, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Gain margin `Gm`.
[[nodiscard]] inline Value margin(const Value &sys = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; margin(sys, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref margin returning `[Gm, Pm]`, `[Gm, Pm, Wcg]`, or `[Gm, Pm, Wcg, Wcp]`.
/// @tparam N    Output arity in `[2, 4]`.
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple of stability margins and crossover frequencies.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> margin(const Value &sys = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; margin(sys, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Step-response transient metrics struct (`stepinfo(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional Name-Value arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Struct containing `RiseTime`, `SettlingTime`, `Overshoot`, `Peak`, and related metrics.
[[nodiscard]] NUMKIT_CONTROL_API Value stepinfo(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief All open-loop stability margins struct (`allmargin(sys)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Struct with margin arrays and closed-loop `Stable` flag.
[[nodiscard]] NUMKIT_CONTROL_API Value allmargin(const Value &sys, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief H-infinity norm and peak frequency of an LTI model (`[g, fpeak] = hinfnorm(sys[, tol[, opt]])`).
/// @param sys   LTI model (`tf`, `zpk`, `ss`) or static gain scalar.
/// @param tol   Optional relative tolerance (`> 0`).
/// @param opt   Optional solver options argument.
/// @param outs  Output slice `[g[, fpeak]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void hinfnorm(const Value &sys, const Value &tol, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys  LTI model (`tf`, `zpk`, `ss`) or static gain scalar.
/// @param tol  Optional tolerance argument.
/// @param opt  Optional solver options argument.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Scalar peak gain (or `[g, g, 0]` for scalar static input).
[[nodiscard]] inline Value hinfnorm(const Value &sys, const Value &tol = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value out; hinfnorm(sys, tol, opt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref hinfnorm returning `[g, fpeak]`.
/// @tparam N    Output arity (`2`).
/// @param sys   LTI model (`tf`, `zpk`, `ss`) or static gain scalar.
/// @param tol   Optional tolerance argument.
/// @param opt   Optional solver options argument.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[g, fpeak]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> hinfnorm(const Value &sys, const Value &tol = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; hinfnorm(sys, tol, opt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Sample-Time Discretization ───────────────────────────────────────────────

/// @brief Convert continuous LTI model or `(A, B)` to discrete time (`c2d(sys, Ts[, method])`).
/// @param sys     Continuous LTI model or state matrix `A`.
/// @param ts      Sample time (or input matrix `B` when converting `(A, B, Ts)`).
/// @param method  Discretization method (`"zoh"`, `"foh"`, `"tustin"`), or `Ts` when \p sys is `A`.
/// @param outs    Output slice `[sysd[, G]]` or `[Ad, Bd]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void c2d(const Value &sys, const Value &ts, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys     Continuous LTI model or state matrix `A`.
/// @param ts      Sample time (or input matrix `B`).
/// @param method  Discretization method name or `Ts`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Discretized LTI model (or `Ad`).
[[nodiscard]] inline Value c2d(const Value &sys, const Value &ts, const Value &method = Value(), keel::Allocator *mr = nullptr) {
    Value out; c2d(sys, ts, method, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref c2d returning `[sysd, G]` or `[Ad, Bd]`.
/// @tparam N      Output arity (`2`).
/// @param sys     Continuous LTI model or state matrix `A`.
/// @param ts      Sample time (or input matrix `B`).
/// @param method  Discretization method name or `Ts`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[sysd, G]` or `[Ad, Bd]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> c2d(const Value &sys, const Value &ts, const Value &method = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; c2d(sys, ts, method, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Convert discrete LTI model to continuous time (`d2c(sys[, method])`).
/// @param sys     Discrete LTI model (`Ts > 0`).
/// @param method  Conversion method (`"zoh"` or `"tustin"`).
/// @param opt     Optional trailing argument.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Continuous LTI model.
[[nodiscard]] NUMKIT_CONTROL_API Value d2c(const Value &sys, const Value &method = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr);

// ── State-Space Design, Lyapunov & Riccati ───────────────────────────────────

/// @brief Controllability matrix (`ctrb(sys)` or `ctrb(A, B)`).
/// @param aOrSys  State matrix `A` or LTI model.
/// @param b       Input matrix `B` when \p aOrSys is `A`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Controllability matrix `n x (n * m)`.
[[nodiscard]] NUMKIT_CONTROL_API Value ctrb(const Value &aOrSys, const Value &b = Value(), keel::Allocator *mr = nullptr);

/// @brief Observability matrix (`obsv(sys)` or `obsv(A, C)`).
/// @param aOrSys  State matrix `A` or LTI model.
/// @param c       Output matrix `C` when \p aOrSys is `A`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Observability matrix `(n * p) x n`.
[[nodiscard]] NUMKIT_CONTROL_API Value obsv(const Value &aOrSys, const Value &c = Value(), keel::Allocator *mr = nullptr);

/// @brief Controllability or observability Gramian (`gram(sys, type)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param type  Gramian kind (`'c'` or `'o'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Symmetric `n x n` Gramian matrix.
[[nodiscard]] NUMKIT_CONTROL_API Value gram(const Value &sys, const Value &type, keel::Allocator *mr = nullptr);

/// @brief Steady-state output and state noise covariance (`[P, Q] = covar(sys, W)`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param w     White-noise intensity scalar or `m x m` matrix.
/// @param opts  Optional trailing arguments.
/// @param outs  Output slice `[P[, Q]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void covar(const Value &sys, const Value &w, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param w     White-noise intensity scalar or `m x m` matrix.
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Output covariance matrix `P`.
[[nodiscard]] inline Value covar(const Value &sys, const Value &w, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; covar(sys, w, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref covar returning `[P, Q]`.
/// @tparam N    Output arity (`2`).
/// @param sys   LTI model (`tf`, `zpk`, or `ss`).
/// @param w     White-noise intensity scalar or `m x m` matrix.
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[P, Q]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> covar(const Value &sys, const Value &w, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; covar(sys, w, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief SISO pole placement via Ackermann's formula (`acker(A, B, p)`).
/// @param a   State matrix (`n x n`).
/// @param b   Input vector (`n x 1`).
/// @param p   Desired closed-loop poles vector (length `n`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Feedback gain row `K` (`1 x n`).
[[nodiscard]] NUMKIT_CONTROL_API Value acker(const Value &a, const Value &b, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Pole-placement gain assignment (`[K, prec] = place(A, B, p)`).
/// @param a     State matrix (`n x n`).
/// @param b     Input matrix (`n x m`).
/// @param p     Desired closed-loop poles vector (length `n`).
/// @param outs  Output slice `[K[, prec]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void place(const Value &a, const Value &b, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   State matrix (`n x n`).
/// @param b   Input matrix (`n x m`).
/// @param p   Desired closed-loop poles vector (length `n`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Feedback gain matrix `K` (`m x n`).
[[nodiscard]] inline Value place(const Value &a, const Value &b, const Value &p, keel::Allocator *mr = nullptr) {
    Value out; place(a, b, p, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref place returning `[K, prec]`.
/// @tparam N  Output arity (`2`).
/// @param a   State matrix (`n x n`).
/// @param b   Input matrix (`n x m`).
/// @param p   Desired closed-loop poles vector (length `n`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[K, prec]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> place(const Value &a, const Value &b, const Value &p, keel::Allocator *mr = nullptr) {
    Value buf[N]; place(a, b, p, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Solve continuous-time Lyapunov equation `A*X + X*A^T + Q = 0` (`lyap(A, Q)`).
/// @param a     State matrix (`n x n`).
/// @param q     Right-hand side matrix (`n x n`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Solution matrix `X` (`n x n`).
[[nodiscard]] NUMKIT_CONTROL_API Value lyap(const Value &a, const Value &q, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Solve discrete-time Stein equation `A*X*A^T - X + Q = 0` (`dlyap(A, Q)`).
/// @param a     State matrix (`n x n`).
/// @param q     Right-hand side matrix (`n x n`).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Solution matrix `X` (`n x n`).
[[nodiscard]] NUMKIT_CONTROL_API Value dlyap(const Value &a, const Value &q, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Solve continuous algebraic Riccati equation (`[X, L, G] = care(A, B, Q[, R])`).
/// @param a     State matrix (`n x n`).
/// @param b     Input matrix (`n x m`).
/// @param q     State-weight matrix (`n x n`).
/// @param r     Input-weight matrix (`m x m`, identity when unset/empty).
/// @param opts  Optional trailing arguments.
/// @param outs  Output slice `[X[, L[, G]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void care(const Value &a, const Value &b, const Value &q, const Value &r, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     State matrix (`n x n`).
/// @param b     Input matrix (`n x m`).
/// @param q     State-weight matrix (`n x n`).
/// @param r     Input-weight matrix (`m x m`, identity when unset/empty).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Stabilizing Riccati solution `X`.
[[nodiscard]] inline Value care(const Value &a, const Value &b, const Value &q, const Value &r = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; care(a, b, q, r, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref care returning `[X, L]` or `[X, L, G]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param a     State matrix (`n x n`).
/// @param b     Input matrix (`n x m`).
/// @param q     State-weight matrix (`n x n`).
/// @param r     Input-weight matrix (`m x m`, identity when unset/empty).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[X, L]` or `[X, L, G]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> care(const Value &a, const Value &b, const Value &q, const Value &r = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; care(a, b, q, r, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Solve discrete algebraic Riccati equation (`[X, L, G] = dare(A, B, Q[, R])`).
/// @param a     State matrix (`n x n`).
/// @param b     Input matrix (`n x m`).
/// @param q     State-weight matrix (`n x n`).
/// @param r     Input-weight matrix (`m x m`, identity when unset/empty).
/// @param opts  Optional trailing arguments.
/// @param outs  Output slice `[X[, L[, G]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void dare(const Value &a, const Value &b, const Value &q, const Value &r, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     State matrix (`n x n`).
/// @param b     Input matrix (`n x m`).
/// @param q     State-weight matrix (`n x n`).
/// @param r     Input-weight matrix (`m x m`, identity when unset/empty).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Stabilizing Riccati solution `X`.
[[nodiscard]] inline Value dare(const Value &a, const Value &b, const Value &q, const Value &r = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; dare(a, b, q, r, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref dare returning `[X, L]` or `[X, L, G]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param a     State matrix (`n x n`).
/// @param b     Input matrix (`n x m`).
/// @param q     State-weight matrix (`n x n`).
/// @param r     Input-weight matrix (`m x m`, identity when unset/empty).
/// @param opts  Optional trailing arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[X, L]` or `[X, L, G]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> dare(const Value &a, const Value &b, const Value &q, const Value &r = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; dare(a, b, q, r, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Linear-quadratic regulator design (`[K, S, P] = lqr(A, B, Q, R[, N])` or `lqr(sys, Q, R[, N])`).
/// @param aOrSys  State matrix `A` or continuous LTI model.
/// @param bOrQ    Input matrix `B` or state-weight `Q`.
/// @param qOrR    State-weight `Q` or input-weight `R`.
/// @param rOrN    Input-weight `R` or cross-coupling `N`.
/// @param nOpt    Optional cross-coupling `N`.
/// @param outs    Output slice `[K[, S[, P]]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void lqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR, const Value &rOrN, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param aOrSys  State matrix `A` or continuous LTI model.
/// @param bOrQ    Input matrix `B` or state-weight `Q`.
/// @param qOrR    State-weight `Q` or input-weight `R`.
/// @param rOrN    Input-weight `R` or cross-coupling `N`.
/// @param nOpt    Optional cross-coupling `N`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Optimal state-feedback gain `K`.
[[nodiscard]] inline Value lqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR, const Value &rOrN = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value out; lqr(aOrSys, bOrQ, qOrR, rOrN, nOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref lqr returning `[K, S]` or `[K, S, P]`.
/// @tparam N      Output arity in `[2, 3]`.
/// @param aOrSys  State matrix `A` or continuous LTI model.
/// @param bOrQ    Input matrix `B` or state-weight `Q`.
/// @param qOrR    State-weight `Q` or input-weight `R`.
/// @param rOrN    Input-weight `R` or cross-coupling `N`.
/// @param nOpt    Optional cross-coupling `N`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[K, S]` or `[K, S, P]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> lqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR, const Value &rOrN = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; lqr(aOrSys, bOrQ, qOrR, rOrN, nOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Discrete linear-quadratic regulator design (`[K, S, P] = dlqr(A, B, Q, R[, N])` or `dlqr(sys, Q, R[, N])`).
/// @param aOrSys  Discrete state matrix `A` or LTI model.
/// @param bOrQ    Input matrix `B` or state-weight `Q`.
/// @param qOrR    State-weight `Q` or input-weight `R`.
/// @param rOrN    Input-weight `R` or cross-coupling `N`.
/// @param nOpt    Optional cross-coupling `N`.
/// @param outs    Output slice `[K[, S[, P]]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_CONTROL_API void dlqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR, const Value &rOrN, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param aOrSys  Discrete state matrix `A` or LTI model.
/// @param bOrQ    Input matrix `B` or state-weight `Q`.
/// @param qOrR    State-weight `Q` or input-weight `R`.
/// @param rOrN    Input-weight `R` or cross-coupling `N`.
/// @param nOpt    Optional cross-coupling `N`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Optimal state-feedback gain `K`.
[[nodiscard]] inline Value dlqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR, const Value &rOrN = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value out; dlqr(aOrSys, bOrQ, qOrR, rOrN, nOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref dlqr returning `[K, S]` or `[K, S, P]`.
/// @tparam N      Output arity in `[2, 3]`.
/// @param aOrSys  Discrete state matrix `A` or LTI model.
/// @param bOrQ    Input matrix `B` or state-weight `Q`.
/// @param qOrR    State-weight `Q` or input-weight `R`.
/// @param rOrN    Input-weight `R` or cross-coupling `N`.
/// @param nOpt    Optional cross-coupling `N`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[K, S]` or `[K, S, P]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> dlqr(const Value &aOrSys, const Value &bOrQ, const Value &qOrR, const Value &rOrN = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; dlqr(aOrSys, bOrQ, qOrR, rOrN, nOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @}
} // namespace numkit::control

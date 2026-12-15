// Engine-free C++20 Value API smoke and contract tests for numkit::control.

#include <numkit/control.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>

namespace {

using numkit::Value;
using numkit::ValueType;

Value makeRow(std::initializer_list<double> xs)
{
    Value v = Value::matrix(1u, xs.size(), ValueType::DOUBLE);
    double *d = v.dataMut<keel::f64>();
    std::size_t i = 0;
    for (double x : xs) d[i++] = x;
    return v;
}

Value makeCol(std::initializer_list<double> xs)
{
    Value v = Value::matrix(xs.size(), 1u, ValueType::DOUBLE);
    double *d = v.dataMut<keel::f64>();
    std::size_t i = 0;
    for (double x : xs) d[i++] = x;
    return v;
}

Value makeMat2x2(double a00, double a01, double a10, double a11)
{
    Value m = Value::matrix(2u, 2u, ValueType::DOUBLE);
    double *d = m.dataMut<keel::f64>();
    d[0] = a00;
    d[1] = a10;
    d[2] = a01;
    d[3] = a11;
    return m;
}

TEST(ControlCppApiTest, LtiConstructorsAndExtractors)
{
    namespace ctrl = numkit::control;
    const Value num = makeRow({1.0});
    const Value den = makeRow({1.0, 3.0, 2.0});
    const Value G = ctrl::tf(num, den);
    EXPECT_TRUE(ctrl::isct(G).toBool());
    EXPECT_FALSE(ctrl::isdt(G).toBool());
    EXPECT_TRUE(ctrl::issiso(G).toBool());
    EXPECT_TRUE(ctrl::isproper(G).toBool());
    EXPECT_TRUE(ctrl::isstable(G).toBool());
    EXPECT_EQ(ctrl::order(G).toScalar(), 2.0);
    EXPECT_FALSE(ctrl::isstatic(G).toBool());

    const Value vOpt = Value::fromString("v");
    auto [nOut, dOut] = ctrl::tfdata<2>(G, {&vOpt, 1u});
    EXPECT_EQ(nOut.numel(), 3u);
    EXPECT_NEAR(nOut.data<keel::f64>()[2], 1.0, 1e-12);
    EXPECT_EQ(dOut.numel(), 3u);
    EXPECT_NEAR(dOut.data<keel::f64>()[2], 2.0, 1e-12);

    const Value Z = ctrl::zpk(makeCol({-5.0}), makeCol({-1.0, -2.0}), Value::scalar(2.0));
    auto [zOut, pOut, kOut] = ctrl::zpkdata<3>(Z, {&vOpt, 1u});
    EXPECT_EQ(zOut.numel(), 1u);
    EXPECT_EQ(pOut.numel(), 2u);
    EXPECT_NEAR(kOut.toScalar(), 2.0, 1e-12);

    const Value A = makeMat2x2(0.0, 1.0, -2.0, -3.0);
    const Value B = makeCol({0.0, 1.0});
    const Value C = makeRow({1.0, 0.0});
    const Value D = Value::scalar(0.0);
    const Value S = ctrl::ss(A, B, C, D);
    auto [aOut, bOut, cOut, dOutS] = ctrl::ssdata<4>(S);
    EXPECT_EQ(aOut.dims().rows(), 2u);
    EXPECT_EQ(bOut.dims().rows(), 2u);
    EXPECT_EQ(cOut.dims().cols(), 2u);
    EXPECT_NEAR(dOutS.toScalar(), 0.0, 1e-12);

    const Value Gd = ctrl::filt(makeRow({0.5, 0.5}), makeRow({1.0, -0.5}), Value::scalar(0.1));
    EXPECT_TRUE(ctrl::isdt(Gd).toBool());

    const Value F = ctrl::frd(makeCol({1.0, 0.5}), makeCol({0.1, 1.0}));
    auto [respF, freqF] = ctrl::frdata<2>(F, {&vOpt, 1u});
    EXPECT_EQ(respF.numel(), 2u);
    EXPECT_NEAR(freqF.data<keel::f64>()[1], 1.0, 1e-12);

    auto [n2, d2] = ctrl::ord2<2>(Value::scalar(2.0), Value::scalar(0.5));
    EXPECT_NEAR(n2.toScalar(), 1.0, 1e-12);
    EXPECT_EQ(d2.numel(), 3u);

    auto [a2, b2, c2, d2m] = ctrl::ord2<4>(Value::scalar(2.0), Value::scalar(0.5));
    EXPECT_EQ(a2.dims().rows(), 2u);
    EXPECT_EQ(b2.dims().rows(), 2u);
    EXPECT_EQ(c2.dims().cols(), 2u);
    EXPECT_EQ(d2m.numel(), 1u);
}

TEST(ControlCppApiTest, ConversionsAndInterconnections)
{
    namespace ctrl = numkit::control;
    const Value num = makeRow({1.0, 2.0});
    const Value den = makeRow({1.0, 3.0, 2.0});
    auto [a, b, c, d] = ctrl::tf2ss<4>(num, den);
    auto [n2, d2] = ctrl::ss2tf<2>(a, b, c, d);
    EXPECT_NEAR(d2.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_NEAR(n2.data<keel::f64>()[n2.numel() - 1u], 2.0, 1e-12);

    auto [z, p, k] = ctrl::tf2zp<3>(num, den);
    auto [nr, dr] = ctrl::zp2tf<2>(z, p, k);
    EXPECT_NEAR(nr.data<keel::f64>()[nr.numel() - 1u], 2.0, 1e-12);
    EXPECT_EQ(dr.numel(), 3u);

    const Value G = ctrl::tf(num, den);
    const Value Gm = ctrl::minreal(G);
    EXPECT_EQ(ctrl::order(Gm).toScalar(), 1.0);

    const Value sys = ctrl::ss(makeMat2x2(-1.0, 0.0, 0.0, -10.0),
                               makeCol({1.0, 1.0}),
                               makeRow({1.0, 1.0}),
                               Value::scalar(0.0));
    const Value sim = ctrl::ss2ss(sys, makeMat2x2(2.0, 0.0, 0.0, 3.0));
    EXPECT_EQ(ctrl::order(sim).toScalar(), 2.0);
    const Value red = ctrl::modred(sys, makeRow({2.0}));
    EXPECT_EQ(ctrl::order(red).toScalar(), 1.0);

    const Value poles = ctrl::pole(G);
    const Value zeros = ctrl::zero(G);
    const Value tz = ctrl::tzero(G);
    EXPECT_EQ(poles.numel(), 2u);
    EXPECT_EQ(zeros.numel(), 1u);
    EXPECT_EQ(tz.numel(), 1u);

    auto [wn, zeta, pDamp] = ctrl::damp<3>(ctrl::tf(makeRow({4.0}), makeRow({1.0, 2.0, 4.0})));
    EXPECT_EQ(wn.numel(), 2u);
    EXPECT_EQ(zeta.numel(), 2u);
    EXPECT_EQ(pDamp.numel(), 2u);

    auto [pzP, pzZ] = ctrl::pzmap<2>(G);
    EXPECT_EQ(pzP.numel(), 2u);
    EXPECT_EQ(pzZ.numel(), 1u);

    const Value G1 = ctrl::tf(makeRow({1.0}), makeRow({1.0, 1.0}));
    const Value G2 = ctrl::tf(makeRow({2.0}), makeRow({1.0, 3.0}));
    EXPECT_NEAR(ctrl::dcgain(ctrl::series(G1, G2)).toScalar(), 2.0 / 3.0, 1e-12);
    EXPECT_NEAR(ctrl::dcgain(ctrl::parallel(G1, G2)).toScalar(), 1.0 + 2.0 / 3.0, 1e-12);
    EXPECT_NEAR(ctrl::dcgain(ctrl::feedback(G1, Value::scalar(1.0))).toScalar(), 0.5, 1e-12);
}

TEST(ControlCppApiTest, ResponsesFrequencyAnalysisDiscretizeAndStateSpace)
{
    namespace ctrl = numkit::control;
    const Value G = ctrl::tf(makeRow({1.0}), makeRow({1.0, 1.0}));
    auto [ys, ts, xs] = ctrl::step<3>(G, makeCol({0.0, 1.0, 5.0}));
    EXPECT_EQ(ys.numel(), 3u);
    EXPECT_EQ(ts.numel(), 3u);
    EXPECT_EQ(xs.dims().rows(), 3u);
    EXPECT_NEAR(ys.data<keel::f64>()[1], 1.0 - std::exp(-1.0), 1e-9);

    auto [yi, ti] = ctrl::impulse<2>(G, makeCol({0.0, 1.0}));
    EXPECT_NEAR(yi.data<keel::f64>()[0], 1.0, 1e-9);
    EXPECT_NEAR(yi.data<keel::f64>()[1], std::exp(-1.0), 1e-9);
    EXPECT_EQ(ti.numel(), 2u);

    const Value S = ctrl::ss(Value::scalar(-2.0), Value::scalar(1.0), Value::scalar(1.0), Value::scalar(0.0));
    auto [yInit, tInit] = ctrl::initial<2>(S, makeCol({3.0}), makeCol({0.0, 0.5}));
    EXPECT_NEAR(yInit.data<keel::f64>()[0], 3.0, 1e-9);
    EXPECT_EQ(tInit.numel(), 2u);

    const Value tGrid = makeCol({0.0, 0.1, 0.2, 0.3});
    const Value uIn = makeCol({1.0, 1.0, 1.0, 1.0});
    auto [ySim, tSim, xSim] = ctrl::lsim<3>(G, uIn, tGrid);
    EXPECT_EQ(ySim.numel(), 4u);
    EXPECT_EQ(tSim.numel(), 4u);
    EXPECT_EQ(xSim.dims().rows(), 4u);

    EXPECT_NEAR(ctrl::evalfr(G, Value::scalar(0.0)).toScalar(), 1.0, 1e-12);
    const Value H = ctrl::freqresp(G, makeCol({0.0, 1.0}));
    EXPECT_EQ(H.numel(), 2u);

    auto [mag, phase, wBode] = ctrl::bode<3>(G, makeCol({1.0, 10.0}));
    EXPECT_EQ(mag.numel(), 2u);
    EXPECT_EQ(phase.numel(), 2u);
    EXPECT_EQ(wBode.numel(), 2u);

    auto [re, im, wNyq] = ctrl::nyquist<3>(G, makeCol({0.0, 1.0}));
    EXPECT_NEAR(re.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_NEAR(im.data<keel::f64>()[0], 0.0, 1e-12);
    EXPECT_EQ(wNyq.numel(), 2u);

    auto [rLoc, kLoc] = ctrl::rlocus<2>(G, makeRow({0.0, 1.0, 2.0}));
    EXPECT_EQ(rLoc.dims().rows(), 1u);
    EXPECT_EQ(rLoc.dims().cols(), 3u);
    EXPECT_EQ(kLoc.numel(), 3u);

    const Value G3 = ctrl::tf(makeRow({2.0}), makeRow({1.0, 3.0, 3.0, 1.0}));
    auto [gm, pm, wcg, wcp] = ctrl::margin<4>(G3);
    EXPECT_GT(gm.toScalar(), 1.0);
    EXPECT_TRUE(std::isfinite(pm.toScalar()));
    (void)wcg;
    (void)wcp;

    const Value si = ctrl::stepinfo(G);
    EXPECT_TRUE(numkit::structs::hasField(si, "SettlingTime"));
    const Value am = ctrl::allmargin(G3);
    EXPECT_TRUE(numkit::structs::hasField(am, "Stable"));
    EXPECT_NEAR(ctrl::hinfnorm(G).toScalar(), 1.0, 1e-6);

    const Value Gd = ctrl::c2d(G, Value::scalar(0.1));
    EXPECT_TRUE(ctrl::isdt(Gd).toBool());
    auto [gdSys, gMat] = ctrl::c2d<2>(S, Value::scalar(0.1));
    EXPECT_TRUE(ctrl::isdt(gdSys).toBool());
    EXPECT_EQ(gMat.dims().rows(), 1u);
    const Value Gc = ctrl::d2c(Gd);
    EXPECT_TRUE(ctrl::isct(Gc).toBool());

    const Value A = makeMat2x2(0.0, 1.0, -2.0, -3.0);
    const Value B = makeCol({0.0, 1.0});
    const Value C = makeRow({1.0, 0.0});
    EXPECT_EQ(ctrl::ctrb(A, B).dims().cols(), 2u);
    EXPECT_EQ(ctrl::obsv(A, C).dims().rows(), 2u);

    const Value S2 = ctrl::ss(A, B, C, Value::scalar(0.0));
    EXPECT_EQ(ctrl::gram(S2, Value::fromString("c")).dims().rows(), 2u);
    auto [Pcov, Qcov] = ctrl::covar<2>(S2, Value::scalar(1.0));
    EXPECT_EQ(Pcov.numel(), 1u);
    EXPECT_EQ(Qcov.dims().rows(), 2u);

    const Value kAck = ctrl::acker(A, B, makeRow({-4.0, -5.0}));
    const Value kPlc = ctrl::place(A, B, makeRow({-4.0, -5.0}));
    EXPECT_NEAR(kAck.data<keel::f64>()[0], 18.0, 1e-9);
    EXPECT_NEAR(kPlc.data<keel::f64>()[1], 6.0, 1e-9);

    const Value Xly = ctrl::lyap(A, numkit::createEye(2u));
    EXPECT_EQ(Xly.dims().rows(), 2u);
    const Value Xdl = ctrl::dlyap(makeMat2x2(0.5, 0.0, 0.0, 0.25), numkit::createEye(2u));
    EXPECT_NEAR(Xdl.data<keel::f64>()[0], 4.0 / 3.0, 1e-9);

    auto [Xc, Lc, GcRic] = ctrl::care<3>(A, B, numkit::createEye(2u), Value::scalar(1.0));
    EXPECT_EQ(Xc.dims().rows(), 2u);
    EXPECT_EQ(Lc.numel(), 2u);
    EXPECT_EQ(GcRic.dims().cols(), 2u);

    auto [Xd, Ld, GdRic] = ctrl::dare<3>(makeMat2x2(1.0, 0.1, 0.0, 1.0),
                                          makeCol({0.0, 0.1}),
                                          numkit::createEye(2u),
                                          Value::scalar(1.0));
    EXPECT_EQ(Xd.dims().rows(), 2u);
    EXPECT_EQ(Ld.numel(), 2u);
    EXPECT_EQ(GdRic.dims().cols(), 2u);

    auto [Klqr, Slqr, Plqr] = ctrl::lqr<3>(A, B, numkit::createEye(2u), Value::scalar(1.0));
    EXPECT_NEAR(Klqr.data<keel::f64>()[0], GcRic.data<keel::f64>()[0], 1e-12);
    EXPECT_NEAR(Slqr.data<keel::f64>()[0], Xc.data<keel::f64>()[0], 1e-12);
    EXPECT_EQ(Plqr.numel(), 2u);

    auto [Kdl, Sdl, Pdl] = ctrl::dlqr<3>(makeMat2x2(1.0, 0.1, 0.0, 1.0),
                                         makeCol({0.0, 0.1}),
                                         numkit::createEye(2u),
                                         Value::scalar(1.0));
    EXPECT_NEAR(Kdl.data<keel::f64>()[0], GdRic.data<keel::f64>()[0], 1e-12);
    EXPECT_EQ(Sdl.dims().rows(), 2u);
    EXPECT_EQ(Pdl.numel(), 2u);
}

} // namespace

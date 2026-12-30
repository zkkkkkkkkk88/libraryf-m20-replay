// Small deterministic regressions against the actual compiled library.
#include "core/lio/eskf.hpp"
#include "core/loop_closing/plane_fit.h"
#include <Eigen/Cholesky>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace lightning;

void expect(bool yes, const char* reason) {
    if (!yes) throw std::runtime_error(reason);
}

void motion() {
    NavState x;
    x.pos_ = Vec3d(2., -1., 6.);
    x.vel_ = Vec3d(-1.2, .5, .32);
    x.timestamp_ = 7.3;
    x.rot_ = SO3::exp(Vec3d(-.4,.1,.3));
    x.bg_ = Vec3d(.1, .2, .3);
    x.ba_ = Vec3d(-.8,.2,.5);
    const Vec3d rate(.32, -.05, .21);
    ESKF a(x), b(x);
    a.Coast(1.3, rate);
    const auto& y = a.GetX();
    expect((y.pos_-x.pos_-1.3*x.vel_).norm()<1.e-10, "gap acceleration");
    expect((y.vel_-x.vel_).norm()<1.e-10 && std::abs(y.timestamp_-8.6)<1.e-10, "gap duration/velocity");
    expect((y.bg_-x.bg_).norm()+(y.ba_-x.ba_).norm()<1.e-12, "bias changed");
    const auto& P = a.GetP();
    expect(P.allFinite() && (P-P.transpose()).norm()<1.e-9 && P.llt().info()==Eigen::Success, "covariance invalid");
    expect(P(2,2)>1. && P(4,4)>1., "missing uncertainty");
    for (int i=0;i<13;++i) b.Coast(.1, rate * std::exp(-.1*i/.18));
    b.Coast(-1., rate);
    b.Coast(std::numeric_limits<double>::quiet_NaN(), rate);
    expect((y.pos_-b.GetX().pos_).norm()<1.e-10, "split propagation");
    expect((y.rot_.inverse()*b.GetX().rot_).log().norm()<1.e-9, "decay not composable");
    expect((P-b.GetP()).norm()<1.e-9, "split covariance");
    std::cout << "PASS coast: uphill, body rate, bias, time, split propagation and positive covariance\n";
}

void add(PointCloudType& cloud, const Vec3d& v) {
    PointType p{};
    p.getVector3fMap()=v.cast<float>();
    cloud.push_back(p);
}

void planes(bool flat, const SO3& orientation, bool disjoint) {
    const SE3 truth(SO3::exp(Vec3d(.03,-.07,.19)), Vec3d(.62,-.44,.78));
    PointCloudType a,b;
    for (int face=0;face<(flat ? 1:3);++face) {
        for (int i=0;i<63;++i) for(int j=0;j<64;++j) {
            const double u=-4.+i*.139, v=-3.7+j*.135;
            const Vec3d p = orientation * (face==0 ? Vec3d(u,v,-1.8) :
                                          (face==1 ? Vec3d(5.1,u,v) : Vec3d(v,4.6,u)));
            const Vec3d noise = Vec3d(std::sin(i*3.+j),std::cos(j*2.-i),std::sin(j*5.+i*.1))*.007;
            add(a,p+noise);
            Vec3d q=truth.inverse()*p;
            if ((i+3*j)%11==0) q+=Vec3d(.73,-.3,.34);
            if (disjoint) q+=Vec3d(20.,17.,15.);
            add(b,q);
        }
    }
    SE3 guess(SO3::exp(Vec3d(.012,-.018,.016))*truth.so3(),truth.translation()+Vec3d(-.08,.09,.06));
    const auto initial=guess;
    int n=-1;
    double rms=-1;
    const bool ok=RefineLocalPlanes(a,b,guess,n,rms);
    const double dt=(guess.translation()-truth.translation()).norm();
    const double dr=(guess.so3().inverse()*truth.so3()).log().norm();
    if (flat || disjoint) {
        expect(!ok && (initial.matrix()-guess.matrix()).norm()==0., "unobservable or disjoint accepted");
        std::cout << "PASS rejected " << (flat?"single plane":"non-overlap") << " without writing a transform\n";
    } else {
        std::cout << "constraint " << ok << " inliers " << n << " rms_m " << rms
                  << " translation_m " << dt << " rotation_rad " << dr << '\n';
        expect(ok && dt < .012 && dr < .003, "large alignment error");
    }
}

int main() {
    try {
        motion();
        for(const auto& rot : {SO3(),SO3::exp(Vec3d(.49,-.65,.31))}) {
            planes(false,rot,false);
            planes(true,rot,false);
            planes(false,rot,true);
        }
        std::cout << "PASS all\n";
    } catch(const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }
}

// A sloped, non-zero-height sensor pair, with a moving foreground.
#include "core/loop_closing/far_motion.h"
#include <iostream>
#include <stdexcept>
#include <random>
using namespace lightning;
void check(bool ok, const char* issue) { if (!ok) throw std::runtime_error(issue); }
int main() {
    const SO3 axes = SO3::exp(Vec3d(0.16, -0.08, 0.10));
    const Vec3d up = axes * Vec3d::UnitZ();
    const SE3 actual(axes * SO3::exp(Vec3d(0.04, 0.02, 0.11)), axes * Vec3d(1.7,0.04,0.22));
    const SE3 seed(SO3::exp(up * (0.50*M_PI/180.)) * actual.so3(),
                   actual.translation() + axes*Vec3d(-1.18,0.44,0.));
    auto add=[](PointCloudType& cloud, const Vec3d& x) {
        PointType p{}; p.getVector3fMap() = x.cast<float>(); cloud.push_back(p);
    };
    PointCloudType a,b,single,other;
    std::mt19937 rng(101);
    auto uniform=[&](){ return std::generate_canonical<double,32>(rng); };
    for (int i=0; i<160; ++i) {
        const double angle = 6.28*uniform(), r = 15.+22.*uniform();
        const Vec3d p(r*std::cos(angle),r*std::sin(angle),3.+2.*uniform());
        add(a, actual*p); add(b,p);
        const Vec3d one(23.+uniform(),1.+uniform(),2.+uniform()*5.);
        add(single,actual*one); add(other,one);
        // Unrelated foreground is much denser.
        for(int k=0;k<6;++k) {
            add(a,axes*Vec3d(3.+uniform(),uniform(),uniform()));
            add(b,Vec3d(-3.-uniform(),-uniform(),uniform()));
        }
    }
    SE3 pose=seed;
    check(RefineFarMotion(a,b,up,pose),"recovery");
    check((pose.translation()-actual.translation()).norm()<.04,"bad translation");
    check((pose.so3().inverse()*actual.so3()).log().norm()<.001,"bad heading");
    check(std::abs(up.dot(pose.translation()-seed.translation()))<1.e-9,"vertical changed");
    check((pose.so3().inverse()*up-seed.so3().inverse()*up).norm()<1.e-9,"tilt changed");
    pose=actual;
    check(!RefineFarMotion(a,b,up,pose),"unnecessary correction");
    pose=seed;
    check(!RefineFarMotion(single,other,up,pose),"single sector moved a pose");
    check(!RefineFarMotion(a,b,Vec3d::Zero(),pose),"bad vertical accepted");
    check((pose.matrix()-seed.matrix()).norm()<1.e-10,"changed on rejection");
    std::cout<<"PASS far motion, slope, dense foreground, narrow sector, unchanged pose, invalid vertical\n";
}

// Extra partial-observation regression. Link to the actual built library.
#include "core/loop_closing/layer_fit.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace lightning;

static void require(bool v,const char* msg) {
    if (!v) throw std::runtime_error(msg);
}

static void test(double slope, double offset, double extent, const SO3& basis, bool expect) {
    PointCloudType a,b;
    auto add=[](PointCloudType& cloud, Vec3d pt) {
        PointType q{};
        q.getVector3fMap() = pt.cast<float>();
        cloud.push_back(q);
    };
    const Vec3d n=basis*Vec3d::UnitZ();
    for (int i=-60;i<60;++i) for (int j=-60;j<60;++j) {
        double x=(i+.5)*.119,y=(j+.5)*.119;
        if (std::abs(y)>extent) continue;
        Vec3d p(x,y,-.74+slope*x);
        add(a,basis*p);
        add(b,p);
    }
    const SE3 pred(basis*SO3::exp(Vec3d(.014,-.019,0)), n*offset);
    SE3 estimate=pred;
    Mat6d info=Mat6d::Zero();
    const bool valid=EstimateLayer(a,b,pred,n,estimate,info);
    require(expect==valid,"incorrect acceptance or rejection");
    if (!valid) {
        require((pred.matrix()-estimate.matrix()).norm()==0.0,"failure changed input");
        return;
    }
    require(estimate.translation().norm()<.025,"incorrect relative elevation");
    require((basis.inverse()*estimate.so3()).log().norm()<.005,"incorrect tilt");
    require(info.allFinite() && (info-info.transpose()).norm()<1.e-8,"invalid information");
    const Vec3d axis=estimate.so3().inverse()*n;
    require((info.bottomRightCorner<3,3>()*axis).norm()<.0001,"yaw spuriously constrained");
    require((info.topLeftCorner<3,3>()*(Mat3d::Identity()-axis*axis.transpose())).norm()<.0001,
            "tangential translation spuriously constrained");
}

int main() {
    for (const auto& R : {SO3(),SO3::exp(Vec3d(.13,-.21,.5))}) {
        test(0.,-.68,8,R,true);
        test(.045,.48,8,R,true);
        test(0.,.35,.45,R,false);
        test(0.,3.1,8,R,false);
    }
    std::cout<<"PASS relative height and tilt, sloping surfaces, narrow strips, separate decks, weak directions\n";
}

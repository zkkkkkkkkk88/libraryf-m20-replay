#include "core/loop_closing/loop_closing.h"
#include "core/loop_closing/plan_view.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <glog/logging.h>

using namespace lightning;
void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}

class Graph : public LoopClosing {
public:
    void run() {
        options_.with_height_=false;
        options_.verbose_=false;
        Init("");
        for (int i=0;i<7;++i) {
            NavState s;
            s.pos_=Vec3d(i,0.,.1*i);
            s.timestamp_=1.+i;
            s.grav_.vec_=Vec3d(0.,0.,-9.81);
            CloudPtr empty(new PointCloudType);
            cur_kf_=std::make_shared<Keyframe>(i,empty,s);
            all_keyframes_.push_back(cur_kf_);
            if (i==6) {
                candidates_.emplace_back(0,6);
                candidates_.back().Tij_=SE3(SO3(),Vec3d(-12.,0.,0.6));
            }
            PoseOptimization(last_kf_ ? last_kf_->GetLIOPose().inverse()*cur_kf_->GetLIOPose() : SE3());
            last_kf_=cur_kf_;
        }
        check(edge_loops_.size()==1 && edge_loops_[0]->Level()==1,"contradiction retained");
        check(!last_loop_kf_,"rejected constraint advanced cooldown");
        const auto n=optimizer_->ActiveEdges().size();
        for (auto& k : all_keyframes_)
            check((k->GetOptPose().translation()-k->GetLIOPose().translation()).norm()<1.e-6,
                  "export retains rejected edge");
        optimizer_->InitializeOptimization(-1);
        check(optimizer_->ActiveEdges().size()==n+1,"all levels");
        edge_loops_[0]->SetLevel(0);
        optimizer_->InitializeOptimization();
        check(optimizer_->ActiveEdges().size()==n+1,"edge not reactivated");
        optimizer_->Optimize(8);
        check((kf_vert_.back()->Estimate().translation()-last_kf_->GetLIOPose().translation()).norm()>.1,
              "reactivated constraint has no effect");
        edge_loops_[0]->SetLevel(1);
        optimizer_->InitializeOptimization();
        optimizer_->Optimize(20);
        check(optimizer_->ActiveEdges().size()==n,"inactivation failed");
        check((kf_vert_.back()->Estimate().translation()-last_kf_->GetLIOPose().translation()).norm()<1.e-5,
              "inactive Hessian block persisted");
        std::cout<<"PASS rejection, incremental levels, restored sloping trajectory and exported poses\n";
    }
};

void project() {
    PointCloudType a,b;
    auto add=[](PointCloudType& c, Vec3d p) {
        PointType q{};
        q.getVector3fMap()=p.cast<float>();
        c.push_back(q);
    };
    const SE3 truth(SO3::exp(Vec3d(0,0,.087)),Vec3d(2.8,-2.1,0.));
    for (int i=0;i<100;++i) {
        Vec3d x(10*std::sin(.731*i)+4*std::cos(.31*i),16*std::sin(.36*i),1.+i%4);
        add(a,truth*x);
        add(b,x);
    }
    SE3 guess;
    double score=0;
    check(PlanViewSeed(a,b,SE3(),Vec3d::UnitZ(),guess,score),"lost projected overlap");
    check((guess.translation()-truth.translation()).norm()<.40 &&
           (guess.so3().inverse()*truth.so3()).log().norm()<.025,"failed projected seed");
    b.clear();
    for (int i=0;i<5000;++i) add(b,Vec3d(i%50,i%19,-.6));
    check(!PlanViewSeed(a,b,SE3(),Vec3d::UnitZ(),guess,score),"flat floor supplied XY constraint");
    std::cout<<"PASS disjoint elevated features with known heading and translation, floor-only rejection\n";
}
int main(int argc,char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr=true;
    Graph test;
    test.run();
    project();
}

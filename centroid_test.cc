#include "utils/pointcloud_utils.h"
#include <cmath>
#include <iostream>
int main() {
    using namespace lightning;
    CloudPtr input(new PointCloudType);
    for (int i=0; i<8; ++i) {
        PointType p;
        p.getVector4fMap() << float(1+i*2)*0.125f, 0.125f, 0.125f, 1.f;
        p.intensity = float(i);
        p.timestamp = 1000.0 + i;
        input->push_back(p);
    }
    for (int trial=0; trial<50; ++trial) {
        auto vox = VoxelGrid(input, 1.0f);
        if (vox->size()!=2) return 1;
        for (int i=0; i<2; ++i) {
            auto& p=vox->points[i];
            if (p.timestamp!=0.0 || p.x!=0.5f+i || p.y!=0.125f || p.z!=0.125f ||
                p.intensity!=1.5f+i*4) return 2;
        }
        for (int i=0; i<8; ++i)
            if (input->points[i].timestamp!=1000.0+i) return 3;
    }
    std::cout << "PASS 50 runs: centroid XYZ and intensity, zero timestamps and unmodified inputs.\n";
}

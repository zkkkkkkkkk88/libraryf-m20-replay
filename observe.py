"""Optional post-save probe. Run on a disposable build tree, with the same observer on both versions."""
from pathlib import Path
import sys

p = Path(sys.argv[1])/'src/core/system/slam.cc'
s = p.read_text()
needle='    if (options_.with_gridmap_) {'
hook=r"""
    // Optional diagnostic, after the saved aggregate and place index are complete.
    // Stores body-frame returns and final map poses for independent pass scoring.
    if (const char* file = std::getenv("LLM_DIAG_KEYFRAMES")) {
        std::ofstream out(file, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        for (const auto &kf : lio_->GetAllKeyframes()) {
            const auto pose = options_.with_loop_closing_ ? kf->GetOptPose() : kf->GetLIOPose();
            const auto t = pose.translation();
            const auto q = pose.unit_quaternion();
            const auto cloud = kf->GetCloud();
            double h[9] = {double(cloud->size()), kf->GetState().timestamp_, t.x(), t.y(), t.z(),
                           q.x(), q.y(), q.z(), q.w()};
            out.write(reinterpret_cast<const char*>(h), sizeof(h));
            for (const auto &pt : cloud->points) {
                const float values[3] = {pt.x, pt.y, pt.z};
                out.write(reinterpret_cast<const char*>(values), sizeof(values));
            }
        }
        out.close();
    }

"""
if 'LLM_DIAG_KEYFRAMES' in s:
    raise SystemExit('probe already installed')
i=s.index(needle,s.index('GlobalLocalization::SaveIndex'))
p.write_text('#include <fstream>\n#include <cstdlib>\n'+s[:i]+hook+s[i:])

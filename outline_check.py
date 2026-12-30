"""Additional measurement of setback buildings. Independent of library_eval.

Uses the two outboard wings of each stepped face and one line on each
long side, in saved map coordinates. No normal or side length is shared
across faces. This local diagnostic is not a surveyed footprint.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from facade_check import line, WING_SEEDS
from library_eval import FACES, HEIGHTS
from mapio import map_path, read_pcd


def outline(xyz, height):
    band = xyz[(xyz[:, 2] >= height[0]) & (xyz[:, 2] < height[1])]
    result = dict(height_m=height, walls={}, reliable=False, rms_deg=None, ratio=None)
    normals, offsets = [], []
    for name, (axis, lo, hi, v0) in FACES.items():
        u, v, z = band[:, axis], band[:, 1-axis], band[:, 2]
        windows = list(WING_SEEDS.values()) if axis == 0 else [(lo+9, hi-9)]
        pieces, counts, reasons = [], [], []
        for start, end in windows:
            # One robust observation per supported metre. Fit each wing
            # independently before computing the long baseline through both.
            take = (abs(v-v0)<15)&(u>=start)&(u<end)
            rows = np.zeros((take.sum(), 5))
            rows[:, :3] = np.column_stack([u[take], v[take], z[take]])
            # PCD has no frame ID. No invented temporal support. Use only
            # the spatial inlier selection in facade_check.line here.
            fit, points = line(rows, name, (start,end))
            if fit.get('secondary_peak_ratio',1.)>=.85:
                reasons.append('competing_plane')
            block = []
            for j in range(start,end):
                q = points[(points[:, 0]>=j)&(points[:, 0]<j+1)]
                if len(q) >= 4 and np.ptp(q[:, 2]) >= 1.:
                    block.append(np.median(q[:, :2],axis=0))
            counts.append(len(block))
            if len(block)<max(6,(end-start)*.5) or len(points)<50:
                reasons.append('weak_support')
            pieces.extend(block)
        report = dict(regions_m=windows, bins_1m=counts, reasons=reasons)
        result['walls'][name] = report
        if len(pieces)<6:
            continue
        x,y = np.asarray(pieces).T
        k,d = np.polyfit(x,y,1)
        p90 = np.percentile(abs(k*x+d-y)/np.hypot(1.,k),90)
        if p90>.45:
            reasons.append('inconsistent_intercepts')
        if abs(k)>np.tan(np.deg2rad(20)):
            reasons.append('large_slope')
        report.update(p90_m=float(p90), direction_deg=float(np.rad2deg(np.arctan(k)) if axis==0
                      else 90-np.rad2deg(np.arctan(k))))
        normals.append([-k,1.] if axis==0 else [1.,-k])
        offsets.append(d)
    if len(normals)!=4:
        return result
    n,b = np.array(normals),np.array(offsets)
    corners=[]
    for j in range(4):
        pair=[j-1,j]
        if abs(np.linalg.det(n[pair]))<.3:
            return result
        corners.append(np.linalg.solve(n[pair],b[pair]))
    delta = np.roll(corners,-1,axis=0)-corners
    lengths = np.linalg.norm(delta,axis=1)
    if min(lengths)<1:
        return result
    unit = delta/lengths[:,None]
    errors = np.rad2deg(np.arcsin(np.clip((np.roll(unit,1,axis=0)*unit).sum(1),-1.,1.)))
    stats = dict(rms_deg=float(np.mean(errors**2)**.5), max_deg=float(abs(errors).max()),
                 angles_deg=(90.+errors).tolist(), lengths_m=lengths.tolist(),
                 ratio=float(max(lengths)/min(lengths)), intersections_xy_m=np.array(corners).tolist())
    if any(w['reasons'] for w in result['walls'].values()):
        result['untrusted_fit'] = stats
    else:
        result.update(stats,reliable=True)
    return result


def evaluate(folder):
    xyz = read_pcd(map_path(folder)/'global.pcd')
    return [outline(xyz,h) for h in HEIGHTS]


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    args=parser.parse_args()
    print(json.dumps({str(f):evaluate(f) for f in args.runs}, indent=2, allow_nan=False))


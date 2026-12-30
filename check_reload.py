"""Internal consistency only. Match poses on their unmodified sensor timestamps."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from mapio import scans


def stats(values):
    return dict(zip(('median', 'p90', 'p99', 'maximum'),
                    np.percentile(values, (50, 90, 99, 100)).tolist()))


def compare(mapping, localization):
    ref = np.array([[ts, *pose] for _, ts, pose, _ in scans(Path(mapping))])
    loc = np.loadtxt(Path(localization) / 'accepted.tum', ndmin=2)
    for table in (ref, loc):
        if table.shape[1] != 8 or len(table) < 2 or not np.isfinite(table).all():
            raise ValueError('Invalid trajectory')
        if (np.diff(table[:, 0]) <= 0).any():
            raise ValueError('Duplicate or out-of-order timestamp')
    k = np.searchsorted(loc[:, 0], ref[:, 0])
    left = np.clip(k-1, 0, len(loc)-1)
    right = np.clip(k, 0, len(loc)-1)
    idx = np.where(abs(loc[left, 0]-ref[:, 0]) < abs(loc[right, 0]-ref[:, 0]), left, right)
    delta = abs(loc[idx, 0]-ref[:, 0])
    keep = delta <= 1.e-6
    result = dict(map_keyframes=len(ref), accepted_records=len(loc),
                  time_tolerance_s=1.e-6, pairs=int(keep.sum()),
                  excluded_keyframes=int((~keep).sum()), aligned=False,
                  same_recording=True, independent_ground_truth=False)
    if keep.any():
        if len(np.unique(idx[keep])) != keep.sum():
            raise ValueError('Repeated timestamp match')
        a, b = ref[keep], loc[idx[keep]]
        d = np.linalg.norm(a[:, 1:4]-b[:, 1:4], axis=1)
        dr = Rotation.from_quat(a[:, 4:]).inv() * Rotation.from_quat(b[:, 4:])
        result.update(max_time_difference_s=float(max(delta[keep])),
                      translation_m=stats(d), rotation_deg=stats(np.degrees(dr.magnitude())),
                      matched_span_s=float(np.ptp(a[:, 0])),
                      largest_position_difference_at_s=float(a[d.argmax(), 0]-ref[0, 0]))
    return result


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python3 -B check_reload.py MAPPING_DIR LOCALIZATION_DIR')
    print(json.dumps(compare(*sys.argv[1:]), indent=2, allow_nan=False))

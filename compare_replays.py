"""Compare two runs using native logged sensor times, with no pose fitting."""
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from mapio import scans
from metrics import digest


def evidence(run):
    text = next((run / 'log').glob('*/details*')).read_text()
    lio = re.findall(r'LIO: create kf (.+)', text)
    decisions, old, pair = [], 0, None
    for line in text.splitlines():
        if 'aligning ' in line:
            pair = line.split('aligning ')[1]
        if 'loop outliers:' in line:
            rejected, total = map(int, line.split()[-1].split('/'))
            if total-rejected > old:
                decisions.append(pair)
            old = total-rejected
    hashes = {}
    if (run / 'release.sha256').exists():
        hashes['build_list_sha256'] = digest(run / 'release.sha256')
    else:
        meta = json.loads((run / 'run.json').read_text())
        hashes['library_sha256'] = meta['lib_sha256']
        hashes['executable_sha256'] = meta['exe_sha256']
    return dict(lio_logged_positions_sha256=hashlib.sha256(
                    '\n'.join(r.split(', kf opt pose:')[0] for r in lio).encode()).hexdigest(),
                accepted_loop_pairs=decisions, budget_triggers=text.count('Matching budget:'),
                settings_sha256=digest(run/'run.yaml'), **hashes)


def compare(first, second):
    result = {run.name: evidence(run) for run in (first, second)}
    times, shifts, theta = [], [], []
    same = 0
    for a, b in zip_longest(scans(first), scans(second)):
        if a is None or b is None or abs(a[1]-b[1]) > 1.e-6:
            return dict(result, timestamps_match=False, matched_prefix=len(times))
        times.append(abs(a[1]-b[1]))
        same += int(np.array_equal(a[3], b[3]))
        shifts.append(np.linalg.norm(a[2][:3]-b[2][:3]))
        rotation = Rotation.from_quat(a[2][3:]).inv()*Rotation.from_quat(b[2][3:])
        theta.append(np.degrees(rotation.magnitude()))
    result.update(timestamps_match=True, keyframes=len(times), same_scans=same,
                  largest_time_delta_s=max(times),
                  optimized_pos_p50_p90_max_m=np.percentile(shifts, [50, 90, 100]).tolist(),
                  optimized_angle_p50_p90_max_deg=np.percentile(theta, [50, 90, 100]).tolist())
    return result


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python3 -B compare_replays.py FIRST_RUN SECOND_RUN')
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False))

"""Read-only LibraryF return geometry diagnostics, from saved keyframes.

python3 -B return_check.py runs/lib-s18 runs/lib-v23 > returns.json

This uses library_eval.WINDOWS and the saved poses verbatim. No offset,
registration, resampling of poses or adjustment of pass coordinates is fitted.
A native 25 cm XY grid gives a bidirectional coverage test above the road.
An independent check uses isolated vertical clusters whose neighboring
clusters have compatible distances and bearings. Neither is ground truth.
Vegetation, occlusion, repeated patterns and different fields of view can
change the matches. A grid cell is not an independent landmark.

Along and left projections use the direction of travel on the first visit,
at the first-visit point's nearest pose, averaged over +/-3 keyframes.
A positive left value means the second observation lies left of the first.
Only JSON is written to stdout. Use the original evaluator for road height.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from library_eval import EPOCH, WINDOWS
from mapio import scans, world


XY_CELL, Z_CELL = .25, .40
MIN_PAIRS, MIN_SPAN, MIN_NEIGHBORS = 5, 12., 3
MAX_RANGE = 25.
NEAR = 1.


def stats(values):
    if not len(values):
        return None
    return dict(zip(('p10', 'p50', 'p90'), np.percentile(values, [10, 50, 90]).tolist()))


def collect(folder):
    visits = {key: [([], []), ([], [])] for key in WINDOWS}
    prev = -np.inf
    for i, ts, pose, body in scans(folder):
        if ts <= prev:
            raise ValueError('Nonmonotonic keyframe times')
        prev = ts
        for key, times in WINDOWS.items():
            for j, (lo, hi) in enumerate(times):
                if lo <= ts-EPOCH < hi:
                    parts, poses = visits[key][j]
                    poses.append(pose[:2])
                    pts = world(pose, body)
                    rel = pts-pose[:3]
                    d2 = np.sum(rel[:, :2]**2, axis=1)
                    # Height above the contemporaneous sensor in native Z,
                    # not a pass-height fit. Avoid road returns and the robot.
                    m = ((rel[:, 2] >= .30) & (rel[:, 2] < 4.50) &
                         (d2 >= 1.5**2) & (d2 < MAX_RANGE**2))
                    parts.append(np.column_stack((pts[m], np.full(m.sum(), i))))
    return visits


def vertical_cells(xyz):
    ij, ids, n = np.unique(np.floor(xyz[:, :2]/XY_CELL).astype(int), axis=0,
                           return_inverse=True, return_counts=True)
    ids = ids.reshape(-1)

    def distinct(v):
        rows = np.unique(np.column_stack((ids, v.astype(int))), axis=0)
        return np.bincount(rows[:, 0], minlength=len(ij))

    z = xyz[:, 2]
    z0, z1 = np.full(len(ij), np.inf), np.full(len(ij), -np.inf)
    np.minimum.at(z0, ids, z)
    np.maximum.at(z1, ids, z)
    use = ((distinct(np.floor(z/Z_CELL)) >= 4) & (n >= 10) &
           (distinct(xyz[:, 3]) >= 2) & (z1-z0 >= 1.5))
    return (ij[use]+.5)*XY_CELL


def isolated_columns(xyz, centers):
    # Dense, vertically extended, isolated cores. Keep one candidate per
    # local peak and reject cores whose upper and lower centers diverge.
    tree = cKDTree(xyz[:, :2])
    inner = tree.query_ball_point(centers, .35, return_length=True)
    outer = tree.query_ball_point(centers, .85, return_length=True)
    features = []
    for j in np.argsort(-inner, kind='stable'):
        if outer[j] > 1.65*inner[j] or inner[j] < 15:
            continue
        xy = centers[j]
        if any(np.linalg.norm(xy-p[:2]) < .85 for p in features):
            continue
        q = xyz[tree.query_ball_point(xy, .35)]
        xy = np.median(q[:, :2], axis=0)
        q = xyz[tree.query_ball_point(xy, .35)]
        frames = len(np.unique(q[:, 3]))
        if len(q) < 15 or frames < 3:
            continue
        if len(np.unique(np.floor(q[:, 2]/Z_CELL))) < 5 or np.ptp(q[:, 2]) < 1.6:
            continue
        h = np.median(q[:, 2])
        lo = np.median(q[q[:, 2] <= h, :2], axis=0)
        hi = np.median(q[q[:, 2] >= h, :2], axis=0)
        if np.linalg.norm(lo-hi) > .25:
            continue
        features.append(np.r_[np.median(q[:, :2], axis=0), len(q), frames])
    return np.array(features).reshape(-1, 4)


def get_features(visit):
    parts, poses = visit
    xyz = np.vstack(parts) if parts else np.empty((0, 4))
    cells = vertical_cells(xyz)
    columns = isolated_columns(xyz, cells)
    details = dict(keyframes=len(poses), elevated_points=len(xyz),
                   vertical_cells=len(cells), isolated_columns=len(columns))
    return details, cells, columns, np.asarray(poses).reshape(-1, 2)


def projections(first, second, poses):
    # All signs are second minus first, even for reverse nearest searches.
    k = cKDTree(poses).query(first)[1]
    h = poses[np.minimum(k+3, len(poses)-1)]-poses[np.maximum(k-3, 0)]
    length = np.linalg.norm(h, axis=1)
    ok = length > 1e-6
    t = h[ok]/length[ok, None]
    d = second[ok]-first[ok]
    along = np.sum(d*t, axis=1)
    left = d[:, 1]*t[:, 0]-d[:, 0]*t[:, 1]
    return dict(count=int(ok.sum()), along_signed_m=stats(along), left_signed_m=stats(left),
                along_abs_m=stats(abs(along)), lateral_abs_m=stats(abs(left)))


def footprint(source, target, poses, reverse):
    result = dict(source_cells=len(source), target_cells=len(target))
    if not len(source) or not len(target):
        return dict(result, reason='empty_visit')
    dist, j = cKDTree(target).query(source)
    a, b = (target[j], source) if reverse else (source, target[j])
    result.update(nearest_m=stats(dist), same_cell=int(np.sum(dist == 0)),
                  within_50cm=int(np.sum(dist <= .50)), within_1m=int(np.sum(dist <= NEAR)),
                  share_within_1m=float(np.mean(dist <= NEAR)),
                  nearest_vector_diagnostic=projections(a, b, poses))
    return result


def neighbors(p):
    dx = p[None, :, :2]-p[:, None, :2]
    return np.linalg.norm(dx, axis=-1), np.arctan2(dx[:, :, 1], dx[:, :, 0])


def structural_matches(a, b):
    # Vote using surrounding geometry only. Distance between proposed
    # centers is a broad search bound, never part of the vote or tie break.
    ra, ta = neighbors(a)
    rb, tb = neighbors(b)
    score = np.zeros((len(a), len(b)), dtype=int)
    for i, j in np.argwhere(np.linalg.norm(a[:, None, :2]-b[None, :, :2], axis=2) < MAX_RANGE):
        r, s = ra[i, :, None], rb[j, None, :]
        theta = ta[i, :, None]-tb[j, None, :]
        compatible = ((abs(r-s) < .5+.03*r) & (np.cos(theta) > np.cos(np.deg2rad(25))) &
                      (r >= 2) & (r <= MAX_RANGE) & (s >= 2) & (s <= MAX_RANGE))
        matching = maximum_bipartite_matching(csr_matrix(compatible), perm_type='column')
        score[i, j] = np.sum(matching >= 0)
    pairs = []
    for i, j in np.argwhere(score >= MIN_NEIGHBORS):
        if np.sum(score[:, j] >= score[i, j]) > 1 or np.sum(score[i] >= score[i, j]) > 1:
            continue
        pairs.append((i, j, int(score[i, j])))
    return pairs


def nearby_columns(a, b):
    """Descriptive only. The 1 m cutoff censors larger discrepancies."""
    if not len(a) or not len(b):
        return []
    forward = cKDTree(b[:, :2]).query(a[:, :2])
    reverse = cKDTree(a[:, :2]).query(b[:, :2])[1]
    return [(i, j, None) for i, (d, j) in enumerate(zip(*forward))
            if reverse[j] == i and d <= NEAR]


def pairs_report(a, b, poses, pairs, structural):
    samples = []
    for i, j, votes in pairs:
        samples.append(dict(first_xy_m=a[i, :2].tolist(), second_xy_m=b[j, :2].tolist(),
                            delta_xy_m=(b[j, :2]-a[i, :2]).tolist(),
                            frames=[int(a[i, 3]), int(b[j, 3])],
                            points=[int(a[i, 2]), int(b[j, 2])],
                            compatible_neighbors=votes))
    x = a[[i for i, _, _ in pairs], :2]
    y = b[[j for _, j, _ in pairs], :2]
    span = float(np.linalg.norm(x[None, :, :]-x[:, None, :], axis=-1).max()) if len(x) else 0.
    reasons = []
    if not structural:
        reasons.append('distance_selected_examples_only')
    if len(x) < MIN_PAIRS:
        reasons.append('few_pairs')
    if span < MIN_SPAN:
        reasons.append('short_baseline')
    return dict(count=len(pairs), first_visit_max_span_m=span, samples=samples,
                supported=not reasons, reasons=reasons,
                xy_distance_m=stats(np.linalg.norm(y-x, axis=1)),
                projections=projections(x, y, poses) if len(x) else None)


def evaluate(folder):
    result = dict(label=folder.name, regions={})
    for name, visits in collect(folder).items():
        (va, ca, a, pa), (vb, cb, b, _) = map(get_features, visits)
        result['regions'][name] = dict(
            visits=[va, vb], first_to_second=footprint(ca, cb, pa, False),
            second_to_first=footprint(cb, ca, pa, True),
            structural_pairs=pairs_report(a, b, pa, structural_matches(a, b), True),
            close_examples=pairs_report(a, b, pa, nearby_columns(a, b), False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    args = parser.parse_args()
    config = dict(
        epoch_s=EPOCH, windows_s=WINDOWS, xy_range_m=[1.5, MAX_RANGE],
        relative_height_m=[.3, 4.5], xy_cell_m=XY_CELL, z_bin_m=Z_CELL,
        cell_min_points=10, cell_min_frames=2, cell_min_z_bins=4, cell_min_span_z_m=1.5,
        core_radius_m=.35, isolation_radius_m=.85, max_outer_to_core=1.65,
        core_min_points=15, core_min_frames=3, core_min_z_bins=5, core_min_span_z_m=1.6,
        max_top_bottom_difference_m=.25, candidate_radius_m=MAX_RANGE,
        neighbor_range_m=[2, MAX_RANGE], neighbor_distance_tol_m='0.5 + 0.03 * first distance',
        neighbor_bearing_tol_deg=25, min_neighbors=MIN_NEIGHBORS, min_pairs=MIN_PAIRS,
        min_first_span_m=MIN_SPAN, close_example_radius_m=NEAR)
    print(json.dumps(dict(
        note='First and second are time windows, not identical paths. Bidirectional grid '
             'coverage and distance-selected examples are not estimates of motion error. '
             'Structural pairs require unique mutual best votes. They support only observed '
             'locations and can include trees, repeated structures or occlusions. Directional '
             'signs use second minus first, projected along and left of the first visit.',
        checks=config, runs=[evaluate(folder) for folder in args.folders]),
        indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

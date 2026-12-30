"""Read-only M20 LibraryF geometry checks. Python 3.10+, NumPy and SciPy.

python3 -B library_eval.py RUN [RUN ...] --out report.json

RUN is the parent of frames.bin and map/ (or data/map/). Only --out is
written. Omitting --out prints the JSON. Times are sensor seconds, and all
XYZ measurements use the native saved map axes. No per-pass or per-map fit
is applied to the data. The checks assume the original M20 orientation.

The four time windows and near-ground sample selection follow the published
experiment at github.com/YuGieGie/lightning-lm-deep-robotics/releases/tag/
libraryf-ba7d307893d1-retest. Wall search regions use the reference frame in
github.com/BryceWinston/libraryf-loop-study/blob/19ff086e787e8f16b747d2b453bfacb34d75dba0/library-compare.json.
Here the cell origin is fixed to the map origin. No poses have been shifted.
Support cuts are local diagnostic choices, not official award thresholds.
They do not test ground truth, causal tracking or physical robot performance.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from mapio import map_path, read_pcd, scans, world
from metrics import digest, poses


EPOCH = 1722373472.2853255
WINDOWS = {
    'upper_road': ((0, 122), (821, 933)),
    'upper_bend': ((122, 186), (752, 821)),
    'west': ((546, 605), (1000, 1057)),
    'final_return': ((433, 510), (1068, 1105)),
}
# Along-axis, nominal along-extent and cross-axis coordinate in metres.
FACES = {'south': (0, 0, 102, -218), 'east': (1, -218, -118, 102),
         'north': (0, 0, 102, -118), 'west': (1, -218, -118, 0)}
HEIGHTS = ((2, 14), (1, 18), (4, 12))
CELL = 0.50
MIN_POINTS = 5
MAX_THICKNESS = 0.28
MIN_SHARED = 100
MIN_COVER = 0.20
MIN_SPAN = 14.0


def summary(values):
    x = np.asarray(values, dtype=float)
    if not x.size:
        return None
    return dict(zip(('p50', 'p90', 'p99', 'max'),
                    np.percentile(x, [50, 90, 99, 100]).tolist()))


def wall_line(xy, spec):
    """Find a long, dense facade with independent direction and intercept.

    Weight the Hough votes by occupied height slices, capped per 2 m strip,
    so a single corner or vertical pole cannot determine a long wall.
    Refit with one robust observation per supported strip. Vertices are
    derived from the resulting lines only after fitting all four facades.
    """
    axis, lo, hi, cross = spec
    mid = (lo + hi) / 2
    u, v = xy[:, axis] - mid, xy[:, 1-axis] - cross
    half = (hi-lo) / 2 - 9
    select = (np.abs(u) < half) & (np.abs(v) < 15)
    u, v, z = u[select], v[select], xy[select, 2]
    blocks = int(half)
    info = dict(points=len(u), strips=blocks, reliable=False, reasons=[])
    reasons = info['reasons']
    if len(u) < 100:
        reasons.append('few_candidates')
        return info
    bin_id = np.floor((u + half) / 2).astype(int)
    # Each occupied 0.25 x 0.125 x 0.5 m voxel votes once per test slope.
    ui, vi = np.floor((u+half)*4).astype(int), np.floor((v+15)*8).astype(int)
    ids = np.unique(((ui*240+vi)*64 + np.floor(z*2).astype(int)))
    uu = (ids//64//240 + .5)/4 - half
    vv = ((ids//64)%240 + .5)/8 - 15
    strip = np.floor((uu + half)/2).astype(int)
    weights = 1./np.maximum(100, np.bincount(strip)[strip])
    best = -1
    for k in np.tan(np.deg2rad(np.arange(-22, 22.01, .25))):
        bins = np.floor((vv - k*uu + 33)*8).astype(int)
        h = gaussian_filter1d(np.bincount(bins, weights, minlength=528), 1.75)
        j = h.argmax()
        if h[j] > best:
            best, slope, bias = h[j], k, (j+.5)/8 - 33
    for radius in (1.1, .85, .65, .65):
        use = np.abs(v - slope*u - bias) <= radius
        counts = np.bincount(bin_id[use], minlength=blocks)
        good = np.flatnonzero(counts >= 7)
        if len(good) < 5:
            reasons.append('few_supporting_strips')
            return info
        # The median residual guards against windows, trees and poles.
        center = []
        for j in good:
            m = use & (bin_id == j)
            x = np.median(u[m])
            center.append([x, np.median(v[m] - slope*(u[m]-x))])
        a, b = np.asarray(center).T
        slope, bias = np.polyfit(a, b, 1)
    signed = (v - slope*u - bias) / np.hypot(1., slope)
    support = np.abs(signed) <= .65
    good = np.flatnonzero(np.bincount(bin_id[support], minlength=blocks) >= 7)
    cover = len(good)/blocks
    span = (np.ptp(good)+1)/blocks if len(good) else 0
    # Expose coherent parallel returns. A secondary peak may be glazing or
    # an adjacent structure; leave interpretation to the full-map review.
    hist = np.histogram(signed, np.arange(-20, 20.01, .25))[0]
    offset = np.arange(len(hist))*.25 - 19.875
    peaks = np.convolve(hist, np.ones(3), 'same')
    primary = peaks[np.abs(offset) < .5].max()
    secondary = np.where(np.abs(offset) > 1.2, peaks, 0)
    ratio = float(secondary.max()/max(primary, 1))
    if cover < .55 or span < .75:
        reasons.append('insufficient_wall_coverage')
    if support.mean() < .12:
        reasons.append('weak_dominant_plane')
    if ratio >= .85:
        reasons.append('ambiguous_parallel_surface')
    if abs(np.rad2deg(np.arctan(slope))) > 21.5 or abs(bias) > 14.5:
        reasons.append('near_search_limit')
    normal = np.array([-slope, 1.]) if axis == 0 else np.array([1., -slope])
    info.update(reliable=not reasons, supported_strips=len(good), coverage=cover,
                span_fraction=float(span), point_support=float(support.mean()),
                normal_xy=normal.tolist(), rhs_m=float(cross + bias - slope*mid),
                direction_deg=float(np.rad2deg(np.arctan2(-normal[0], normal[1])) % 180),
                inlier_abs_residual_m=summary(abs(signed[support])),
                all_roi_abs_residual_m=summary(abs(signed)),
                secondary_peak_ratio=ratio,
                secondary_offset_m=float(offset[secondary.argmax()]) if ratio else None)
    return info


def building(xyz, heights=HEIGHTS[0]):
    cloud = xyz[(xyz[:, 2] >= heights[0]) & (xyz[:, 2] < heights[1])]
    walls = {name: wall_line(cloud, spec) for name, spec in FACES.items()}
    result = dict(height_m=heights, walls=walls,
                  reliable=all(w['reliable'] for w in walls.values()),
                  corners=None, rms_deg=None, max_error_deg=None, length_ratio=None)
    if not all('normal_xy' in w for w in walls.values()):
        return result
    ns = np.array([w['normal_xy'] for w in walls.values()])
    bs = np.array([w['rhs_m'] for w in walls.values()])
    corners = []
    for i in range(4):
        pair = [i-1, i]
        if abs(np.linalg.det(ns[pair])) < .3:
            result.update(reliable=False, reason='ill_conditioned_corner')
            return result
        corners.append(np.linalg.solve(ns[pair], bs[pair]))
    corners = np.asarray(corners)
    edge = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edge, axis=1)
    if lengths.min() < 1 or lengths.max() > 200:
        result.update(reliable=False, reason='implausible_intersections')
        return result
    unit = edge / lengths[:, None]
    angles = np.rad2deg(np.arccos(np.clip((-np.roll(unit, 1, axis=0)*unit).sum(1), -1, 1)))
    err = angles - 90
    diagnostic = dict(corners=dict(zip(('SW', 'SE', 'NE', 'NW'),
                       [dict(xy_m=p.tolist(), degrees=float(a), error_deg=float(e))
                        for p, a, e in zip(corners, angles, err)])),
                      side_lengths_m=lengths.tolist(),
                      rms_deg=float(np.sqrt(np.mean(err**2))),
                      max_error_deg=float(max(abs(err))), length_ratio=float(lengths.max()/lengths.min()))
    if result['reliable']:
        result.update(diagnostic)
    else:
        result['untrusted_fit'] = diagnostic
    return result


def cell_table(points, scale=CELL):
    """Rows are 3-D world coordinates, columns in the result are z50, z90-z10, n."""
    if not len(points):
        return {}
    xy = np.floor(points[:, :2]/scale).astype(np.int64)
    order = np.lexsort((points[:, 2], xy[:, 1], xy[:, 0]))
    q = xy[order]
    z = points[order, 2]
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(q, axis=0), axis=1))+1]
    n = np.diff(np.r_[starts, len(z)])
    keep = n >= MIN_POINTS
    n, starts = n[keep], starts[keep]

    def percentile(f):
        at = starts + f*(n-1)
        i = np.floor(at).astype(int)
        return z[i] + (z[np.minimum(i+1, len(z)-1)]-z[i])*(at-i)

    return {tuple(k): (float(m), float(d), int(c))
            for k, m, d, c in zip(q[starts], percentile(.5),
                                  percentile(.9)-percentile(.1), n)}


def support(cells, totals, scale):
    ratio = [len(cells)/max(n, 1) for n in totals]
    span = np.ptp(np.asarray(cells), axis=0)*scale if cells else np.zeros(2)
    reasons = []
    if len(cells) < MIN_SHARED:
        reasons.append('few_cells')
    if min(ratio) < MIN_COVER:
        reasons.append('little_overlap')
    if max(span) < MIN_SPAN:
        reasons.append('short_overlap')
    return dict(cells=len(cells), share_of_each=ratio, xy_span_m=span.tolist(),
                reasons=reasons, reliable=not reasons)


def compare_cells(a, b, scale=CELL, keys=None):
    """Keep diagnostic errors visible even where coverage is too weak to score."""
    common = set(a) & set(b)
    if keys is not None:
        common &= keys
    all_keys = sorted(common)
    thin = [k for k in all_keys if max(a[k][1], b[k][1]) <= MAX_THICKNESS]
    totals = [len(a), len(b)]
    all_stats = support(all_keys, totals, scale)
    thin_stats = support(thin, totals, scale)
    dz = np.array([b[k][0]-a[k][0] for k in all_keys])
    thin_dz = np.array([b[k][0]-a[k][0] for k in thin])
    if len(thin) < .5*len(all_keys):
        thin_stats['reasons'].append('many_thick_cells')
        thin_stats['reliable'] = False
    ok = all_stats['reliable'] and thin_stats['reliable']
    return dict(reliable=ok, occupied=totals, shared=all_stats, thin_shared=thin_stats,
                abs_dz_m=summary(abs(dz)) if ok else None,
                thin_abs_dz_m=summary(abs(thin_dz)) if ok else None,
                diagnostic_abs_dz_m=summary(abs(dz)),
                diagnostic_thin_abs_dz_m=summary(abs(thin_dz)),
                median_signed_dz_m=float(np.median(dz)) if dz.size else None,
                cells_above_10cm=int(sum(abs(dz) > .10)),
                cells_above_25cm=int(sum(abs(dz) > .25)),
                within_pass_thickness_m=[summary([p[k][1] for k in all_keys]) for p in (a, b)])


def road_samples(folder, trajectory, epoch):
    samples = {region: [[], []] for region in WINDOWS}
    times = []
    for index, ts, pose, body in scans(folder, trajectory):
        t = float(ts - epoch)
        if times and t <= times[-1]:
            raise ValueError('Nonmonotonic keyframe times')
        times.append(t)
        for region, windows in WINDOWS.items():
            for j, (lo, hi) in enumerate(windows):
                if lo <= t < hi:
                    d2 = body[:, 0]**2 + body[:, 1]**2
                    pick = (d2 >= .5**2) & (d2 <= 8**2) & (body[:, 2] >= -2) & (body[:, 2] <= -.1)
                    if pick.any():
                        samples[region][j].append((t, world(pose, body[pick])))
    return np.array(times), samples


def road_report(samples, scale=CELL):
    descriptors, tables = [], []
    for visit in samples:
        pts = np.concatenate([x[1] for x in visit]) if visit else np.empty((0, 3))
        tables.append(cell_table(pts, scale))
        descriptors.append(dict(frames=len(visit), points=len(pts),
                                span_s=visit[-1][0]-visit[0][0] if visit else 0))
    result = compare_cells(*tables, scale=scale)
    result.update(visits=descriptors, cell_m=scale)
    if any(d['frames'] < 8 or d['span_s'] < 15 for d in descriptors):
        result.update(reliable=False, reason='few_keyframes_or_short_window',
                      abs_dz_m=None, thin_abs_dz_m=None)
    return result, tables


def evaluate(folder, epoch=EPOCH):
    folder = Path(folder)
    root = map_path(folder)
    trajectory = poses(root/'places.bin')
    xyz = read_pcd(root/'global.pcd')
    bands = [building(xyz, h) for h in HEIGHTS]
    times, samples = road_samples(folder, trajectory, epoch)
    road, tables = {}, {}
    for region, visits in samples.items():
        road[region], tables[region] = road_report(visits)
    trace = np.diff(trajectory[:, :3], axis=0)
    whole = bool(-2 <= times[0] < 5 and 1100 <= times[-1] < 1120)
    result = dict(label=folder.name, keyframes=len(times), map_points=len(xyz),
                  index_sha256=digest(root/'places.bin'), pcd_sha256=digest(root/'global.pcd'),
                  frame_range_s=[float(times[0]), float(times[-1])],
                  keyframe_step_m=summary(np.linalg.norm(trace, axis=1)),
                  keyframe_gap_s=summary(np.diff(times)), full_time_span=whole,
                  building=bands[0], building_sensitivity=bands[1:], road=road,
                  geometry_supported=bool(whole and bands[0]['reliable'] and
                                          all(r['reliable'] for r in road.values())))
    return result, tables


def report(folders, epoch=EPOCH):
    result = dict(epoch_s=epoch, intervals_s=WINDOWS, primary_cell_m=CELL,
                  minimum_points_per_pass=MIN_POINTS, max_within_pass_p90_p10_m=MAX_THICKNESS,
                  minimum_shared_cells=MIN_SHARED, min_pass_share=MIN_COVER,
                  min_xy_span_m=MIN_SPAN, runs=[])
    tables = []
    for folder in folders:
        trial, cells = evaluate(folder, epoch)
        result['runs'].append(trial)
        tables.append(cells)
    if len(tables) > 1:
        # Identical observed grid locations across ALL runs and both visits.
        # Do not recenter maps even when this means no common support.
        result['matched_locations'] = {}
        for region in WINDOWS:
            common = set.intersection(*(set(p) for d in tables for p in d[region]))
            rows = [compare_cells(*d[region], keys=common) for d in tables]
            ok = all(row['reliable'] and run['road'][region]['reliable']
                     for row, run in zip(rows, result['runs']))
            result['matched_locations'][region] = dict(cells=len(common), reliable=ok,
                abs_dz_m=[row['abs_dz_m'] for row in rows] if ok else None)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders', type=Path, nargs='+')
    p.add_argument('--epoch', type=float, default=EPOCH)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    data = report(args.folders, args.epoch)
    output = json.dumps(data, indent=2, allow_nan=False)
    if args.out:
        if args.out.suffix.lower() != '.json':
            p.error('--out needs a new .json file')
        with args.out.open('x', encoding='utf-8') as out:
            out.write(output+'\n')
        for r in data['runs']:
            print(r['label'], 'supported', r['geometry_supported'], 'corner RMS', r['building']['rms_deg'])
            for area, stats in r['road'].items():
                print(' ', area, stats['shared']['cells'], 'P90 m',
                      stats['abs_dz_m']['p90'] if stats['reliable'] else 'insufficient support')
    else:
        print(output)

"""Read-only, exploratory LibraryF facade checks on optimized keyframes.

Run python3 -B facade_check.py runs/lib-s18 runs/lib-q17 > report.json
from a directory with access to mapio and library_eval (same imports as the
existing evaluator). The only output is JSON on stdout. All coordinates stay
in the saved map frame. No keyframe, map, evaluation threshold or result is
modified. Use the original library_eval.py separately for the whole facade.

The nominal face regions, wing seed regions and time windows describe THIS
recording, not ground truth. Each region gets its own line fit. Longitudinal
wing limits are located from continuous support, not from a target gap, angle
or building size. A local line may also belong to a nearby structure. Reported
differences between visits do not establish 3-D point correspondence or motion.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from library_eval import EPOCH, FACES
from mapio import scans, world


# Each point row is (along, cross, height, keyframe index, sensor seconds).
WING_SEEDS = {'west': (9, 32), 'east': (81, 99)}
REVISITS = {
    'NW': ('west', (-135, -119), ((515, 532), (607, 624))),
    'NE': ('north', (80, 100), ((205, 255), (665, 692))),
}
RADIUS = .46
CO_POINTS, CO_HEIGHT, CO_COUNT = 12, 2., 3
CELL_SIZE, CELL_POINTS, SHARED_MIN = 1., 2, 12
MIN_BINS, MIN_FRAMES, MIN_POINTS = 5, 3, 50


def quantiles(values):
    if not len(values):
        return None
    return dict(zip(('p10', 'p50', 'p90'), np.percentile(values, [10, 50, 90]).tolist()))


def extent(values):
    return [float(values.min()), float(values.max())] if len(values) else None


def collect(run):
    faces = {f: [] for f in FACES}
    last = -np.inf
    for i, ts, pose, body in scans(run):
        if ts <= last:
            raise ValueError('Nonmonotonic keyframe times')
        last = ts
        xyz = world(pose, body)
        xyz = xyz[(xyz[:, 2] >= 2) & (xyz[:, 2] < 14)]
        for face, (a, lo, hi, cross) in FACES.items():
            u, v, z = xyz[:, a], xyz[:, 1-a], xyz[:, 2]
            m = (u >= lo-15) & (u < hi+15) & (abs(v-cross) < 15.)
            n = m.sum()
            if n:
                faces[face].append(np.column_stack(
                    (u[m], v[m], z[m], np.full(n, i), np.full(n, ts-EPOCH))))
    return {key: np.concatenate(parts) if parts else np.empty((0, 5))
            for key, parts in faces.items()}


def initial_line(rows, start, origin, cross):
    # Occupied voxels vote once per angle. Cap weight per 2 m strip.
    cells = np.unique(np.floor((rows[:, :3]-[start, cross, 0])*[4, 8, 2])
                      .astype(int), axis=0)
    u = (cells[:, 0]+.5)/4 + start-origin
    v = (cells[:, 1]+.5)/8
    strip = cells[:, 0]//8
    weight = 1./np.maximum(80, np.bincount(strip)[strip])
    best = -1
    for k in np.tan(np.deg2rad(np.arange(-22., 22.01, .25))):
        ids = np.floor((v-k*u+48)*8).astype(int)
        hist = gaussian_filter1d(np.bincount(ids, weight, minlength=768), 1.75)
        j = hist.argmax()
        if hist[j] > best:
            best, slope, base = hist[j], k, cross+(j+.5)/8-48
    return slope, base


def line(rows, face, bounds, time=None):
    axis, _, _, cross = FACES[face]
    start, stop = bounds
    origin = (start+stop)/2
    take = (rows[:, 0] >= start) & (rows[:, 0] < stop)
    if time:
        take &= (rows[:, 4] >= time[0]) & (rows[:, 4] < time[1]) & (rows[:, 2] < 10)
    r = rows[take]
    reasons = []
    info = dict(along_m=bounds, time_window_s=time, candidates=len(r),
                supported=False, reasons=reasons)
    if len(r) < MIN_POINTS:
        reasons.append('few_candidates')
        return info, r[:0]
    u, v, z, _, _ = r.T
    slope, base = initial_line(r, start, origin, cross)
    # Fit one median per vertically supported 1 m bin.
    for tol in (.65, .50, RADIUS):
        sel = abs(v-slope*(u-origin)-base) <= tol
        bins = []
        for j in np.unique(np.floor(u[sel])):
            m = sel & (u >= j) & (u < j+1)
            if m.sum() >= 4 and np.ptp(z[m]) >= 1:
                dx = np.median(u[m])-origin
                bins.append([dx, np.median(v[m]-slope*(u[m]-origin-dx))])
        if len(bins) < MIN_BINS:
            reasons.append('few_vertical_bins')
            return info, r[:0]
        slope, base = np.polyfit(*np.array(bins).T, 1)

    signed = (v-base-slope*(u-origin))/np.hypot(1., slope)
    mask = abs(signed) <= RADIUS
    hits = r[mask]
    frames = np.unique(hits[:, 3])
    theta = np.rad2deg(np.arctan(slope))
    hist, edges = np.histogram(signed, np.arange(-30, 30.1, .125))
    smooth = np.convolve(hist, np.ones(7), 'same')
    offsets = abs((edges[1:]+edges[:-1])/2)
    ratio = smooth[offsets > 1.2].max()/max(1, smooth[offsets < .5].max())
    if len(hits) < MIN_POINTS or len(frames) < MIN_FRAMES:
        reasons.append('few_inliers_or_frames')
    if len(bins)/(stop-start) < .50:
        reasons.append('sparse_vertical_bins')
    if abs(theta) >= 21.5 or abs(base-cross) >= 14.5:
        reasons.append('near_search_boundary')
    if ratio >= .85:
        reasons.append('competing_parallel_peak')
    info.update(points=len(hits), frames=len(frames), kf=extent(hits[:, 3]),
                observed_s=extent(hits[:, 4]), vertical_bins_1m=len(bins),
                slope=float(slope), cross_at_along_midpoint_m=float(base),
                direction_deg=float(theta if axis == 0 else 90-theta),
                abs_residual_m=quantiles(abs(signed[mask])),
                secondary_peak_ratio=float(ratio), supported=not reasons)
    return info, hits


def wing(rows, face, side):
    """Find a connected run touching a seed. A single missing bin is allowed."""
    seed = WING_SEEDS[side]
    fit, _ = line(rows, face, seed)
    if 'slope' not in fit:
        return None
    u, v, z = rows[:, :3].T
    k, b = fit['slope'], fit['cross_at_along_midpoint_m']
    # Limit edge finding to the lower facade so the roofline is not
    # mistaken for a continuation of a wing across an observed step.
    use = (abs(v-b-k*(u-np.mean(seed))) <= RADIUS) & (z < 10)
    x = np.floor(u).astype(int)
    bins = []
    for j in np.unique(x[use]):
        h = z[use & (x == j)]
        if len(h) >= 5 and np.ptp(h) >= 1.5:
            bins.append(j)
    if not bins:
        return None
    groups = np.split(bins, np.flatnonzero(np.diff(bins) > 2)+1)

    def overlap(g):
        return int(np.sum((g >= seed[0]) & (g < seed[1])))

    g = max(groups, key=overlap)
    if overlap(g) < MIN_BINS or np.ptp(g) < 10:
        return None
    return [int(g[0]), int(g[-1])+1]


def same_frames(left, right):
    (a, x), (b, y) = left, right
    reasons = []
    if not a['supported'] or not b['supported']:
        reasons.append('unsupported_segment')
    # Compare raw medians and, separately, remove along-axis slope within
    # each frame at the middle of the search gap. Never translate either pass.
    seam = (a['along_m'][1]+b['along_m'][0])/2
    samples = []
    for i in np.intersect1d(x[:, 3], y[:, 3]):
        pair = [r[r[:, 3] == i] for r in (x, y)]
        n = [len(p) for p in pair]
        dz = [float(np.ptp(p[:, 2])) for p in pair]
        if min(n) < CO_POINTS or min(dz) < CO_HEIGHT:
            continue
        raw = [np.median(p[:, 1]) for p in pair]
        k = [a['slope'], b['slope']]
        at_seam = [np.median(p[:, 1]-m*(p[:, 0]-seam)) for m, p in zip(k, pair)]
        samples.append(dict(kf=int(i), t_s=float(pair[0][0, 4]), points=n,
                            height_span_m=dz, raw_delta_m=float(raw[1]-raw[0]),
                            at_seam_delta_m=float(at_seam[1]-at_seam[0])))
    if len(samples) < CO_COUNT:
        reasons.append('few_shared_frames')
    return dict(supported=not reasons, reasons=reasons, seam_x_m=seam,
                frames=len(samples), samples=samples,
                raw_delta_y_m=quantiles([p['raw_delta_m'] for p in samples]),
                at_seam_delta_y_m=quantiles([p['at_seam_delta_m'] for p in samples]))


def sections(rows, face):
    w, e = [wing(rows, face, side) for side in ('west', 'east')]
    out = dict(wing_support_x_m=dict(west=w, east=e))
    if not w or not e or e[0]-w[1] < 10:
        out.update(supported=False, reasons=['no_distinct_wing_intervals'])
        return out
    # The center of the north face has large gaps. Its observed west end is
    # a local segment only. It must not be treated as the full central wall.
    mid_end = e[0]-2 if face == 'south' else min(w[1]+13, e[0]-2)
    west = line(rows, face, (w[0]+4, w[1]-2))
    middle = line(rows, face, (w[1], mid_end))
    east = line(rows, face, (e[0]+1, e[1]-5))
    failed = [name for name, fit in zip(('west', 'middle', 'east'), (west, middle, east))
              if not fit[0]['supported']]
    out.update(supported=not failed, reasons=['unsupported_'+s for s in failed],
               west=west[0], middle=middle[0], east=east[0],
               west_to_middle=same_frames(west, middle))
    if face == 'south':
        out['middle_to_east'] = same_frames(middle, east)
    return out


def cell_medians(hits):
    groups = {}
    for u, v, z, _, _ in hits:
        key = (int(np.floor(u/CELL_SIZE)), int(np.floor(z/CELL_SIZE)))
        groups.setdefault(key, []).append(v)
    return {key: np.median(g) for key, g in groups.items() if len(g) >= CELL_POINTS}


def revisit(rows, face, bounds, times):
    visits = [line(rows, face, bounds, time) for time in times]
    a, b = [cell_medians(hits) for fit, hits in visits]
    keys = sorted(a.keys() & b.keys())
    span = np.ptp(keys, axis=0)*CELL_SIZE if keys else np.zeros(2)
    reasons = []
    if not all(fit['supported'] for fit, _ in visits):
        reasons.append('unsupported_visit')
    if len(keys) < SHARED_MIN or span[0] < 6 or span[1] < 2:
        reasons.append('small_or_short_overlap')
    return dict(face=face, cross_axis='x' if face == 'west' else 'y',
                visits=[fit for fit, _ in visits], cells=[len(a), len(b)],
                shared_cells=len(keys), along_z_span_m=span.tolist(),
                later_minus_earlier_m=quantiles([b[k]-a[k] for k in keys]),
                supported=not reasons, reasons=reasons)


def evaluate(run):
    faces = collect(run)
    native_roi = {}
    for key, (_, lo, hi, _) in FACES.items():
        r = faces[key]
        times = r[(r[:, 0] > lo+9) & (r[:, 0] < hi-9), 4]
        native_roi[key] = dict(points=len(times), observed_s=extent(times),
                               after_1000_s=int(np.sum(times >= 1000)))
    result = dict(label=run.name, keyframe_roi_counts=native_roi)
    for key, rows in faces.items():
        if key in ('south', 'north'):
            result[key] = sections(rows, key)
        else:
            result[key] = line(rows, key, (-209, -127))[0]
    result['revisits'] = {name: revisit(faces[key], key, bounds, times)
                          for name, (key, bounds, times) in REVISITS.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    config = dict(epoch_s=EPOCH, height_m=[2, 14], revisit_height_m=[2, 10],
                  wing_seed_x_m=WING_SEEDS, radius_m=RADIUS,
                  min_line_points=MIN_POINTS, min_line_frames=MIN_FRAMES,
                  min_vertical_bins=MIN_BINS, min_vertical_bin_share=.50,
                  same_frame_min_points_each=CO_POINTS, min_height_span_each_m=CO_HEIGHT,
                  min_shared_frames=CO_COUNT, cell_m=CELL_SIZE, min_points_per_cell=CELL_POINTS,
                  min_shared_cells=SHARED_MIN, min_shared_along_z_span_m=[6, 2])
    print(json.dumps(dict(
        note='Local support only. Read reasons before using diagnostic deltas. '
             'No full-wall score, cloud alignment, or ground truth.',
        checks=config, runs=[evaluate(run) for run in args.runs]),
        indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

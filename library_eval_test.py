"""Synthetic checks: python3 -B library_eval_test.py

If short LibraryF prefixes are available, pass their directories as arguments
for a read-only end-to-end check. No ROS node or mapping binary is started.
"""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

import library_eval as ev


def facade(seed=222):
    rng = np.random.default_rng(seed)
    segments = []
    for axis, lo, hi, cross in ev.FACES.values():
        pts = np.empty((2400, 3))
        pts[:, axis] = rng.uniform(lo, hi, len(pts))
        pts[:, 1-axis] = cross + rng.normal(0, .05, len(pts))
        pts[:, 2] = rng.uniform(2., 14., len(pts))
        segments.append(pts)
    return segments


def ground(offset=0.0, shift=0.0, layered=False):
    k = np.repeat(np.arange(360), 10)
    x = ((k % 60)-30)*ev.CELL + .19 + shift
    y = ((k // 60)-3)*ev.CELL + .21
    z = x*.05 + y*.02 + offset
    if layered:
        z[::2] += .6
    return np.column_stack((x, y, z))


class TestFacade(unittest.TestCase):
    def test_rotated_rectangle_with_outliers(self):
        pts = np.concatenate(facade())
        center = np.array([51., -168.])
        theta = np.deg2rad(4.)
        c, s = np.cos(theta), np.sin(theta)
        pts[:, :2] = (pts[:, :2]-center)@np.array([[c, s], [-s, c]]) + center
        rng = np.random.default_rng(12)
        clutter = rng.uniform([-14, -232, 2], [115, -104, 14], size=(6000, 3))
        result = ev.building(np.concatenate((pts, clutter)))
        self.assertTrue(result['reliable'])
        self.assertLess(result['rms_deg'], .1)
        self.assertAlmostEqual(result['length_ratio'], 1.02, delta=.003)

    def test_skew_not_rectified(self):
        pts = np.concatenate(facade())
        pts[:, 0] += .06*(pts[:, 1]+168.)
        result = ev.building(pts)
        self.assertTrue(result['reliable'])
        self.assertAlmostEqual(result['rms_deg'], np.rad2deg(np.arctan(.06)), delta=.08)
        self.assertEqual(len(result['corners']), 4)

    def test_incomplete_or_repeated_wall(self):
        walls = facade()
        for reduced in (walls[:-1], walls[:-1]+[walls[-1][walls[-1][:, 1] < -195]],
                        walls+[walls[-1]+[4., 0., 0.]]):
            result = ev.building(np.concatenate(reduced))
            self.assertFalse(result['reliable'])
            self.assertIsNone(result['rms_deg'])


class TestRoad(unittest.TestCase):
    def setUp(self):
        self.ref = ev.cell_table(ground())

    def test_height_is_not_aligned_away(self):
        result = ev.compare_cells(self.ref, ev.cell_table(ground(-.36)))
        self.assertTrue(result['reliable'])
        self.assertEqual(result['shared']['cells'], 360)
        self.assertAlmostEqual(result['abs_dz_m']['p90'], .36)
        self.assertAlmostEqual(result['median_signed_dz_m'], -.36)
        self.assertEqual(result['cells_above_25cm'], 360)

    def test_floor_negative_coordinates(self):
        self.assertIn((-30, -3), self.ref)
        self.assertEqual(len(self.ref), 360)
        self.assertEqual(len(ev.cell_table(ground()[:4])), 0)

    def test_weak_coverage(self):
        for data in (ground(shift=100), ground(shift=28), ground(layered=True),
                     ground()[:20], np.empty((0, 3))):
            result = ev.compare_cells(self.ref, ev.cell_table(data))
            self.assertFalse(result['reliable'])
            self.assertIsNone(result['abs_dz_m'])
            self.assertIsNone(result['thin_abs_dz_m'])
            json.dumps(result, allow_nan=False)

    def test_one_frame_cannot_score(self):
        case = [[(0., ground())], [(885., ground(.2))]]
        result, _ = ev.road_report(case)
        self.assertEqual(result['shared']['cells'], 360)
        self.assertFalse(result['reliable'])
        self.assertIsNone(result['abs_dz_m'])

    def test_same_cells_across_runs(self):
        result = ev.compare_cells(self.ref, ev.cell_table(ground(.2)),
                                  keys=set(list(self.ref)[:12]))
        self.assertEqual(result['shared']['cells'], 12)
        self.assertFalse(result['reliable'])


def check_prefix(paths):
    data = ev.report(paths)
    json.dumps(data, allow_nan=False)
    for trial in data['runs']:
        first = trial['road']['upper_road']
        if (trial['geometry_supported'] or trial['full_time_span']
                or first['visits'][0]['points'] == 0
                or any(part['abs_dz_m'] is not None or part['shared']['cells']
                       for part in trial['road'].values())):
            raise AssertionError('Unexpected prefix measurement: '+trial['label'])
        print(trial['label'], trial['keyframes'], 'frames,', first['occupied'][0],
              'outbound cells, no revisit score')


if __name__ == '__main__':
    if not unittest.main(argv=sys.argv[:1], exit=False).result.wasSuccessful():
        raise SystemExit(1)
    if len(sys.argv) > 1:
        check_prefix([Path(p) for p in sys.argv[1:]])

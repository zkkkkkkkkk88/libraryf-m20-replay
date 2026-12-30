"""Report measured field replay queue loss and matching load, without editing a run."""
from pathlib import Path
from datetime import datetime
import json
import re
import sys
import numpy as np


def summarize(folder):
    folder = Path(folder)
    metrics = json.loads((folder / 'metrics.json').read_text())
    audit = json.loads((folder / 'audit.json').read_text())
    logs = list((folder / 'log').glob('*/details.*'))
    if len(logs) != 1:
        raise ValueError('Expected one log from an isolated replay')
    log = logs[0].read_text(errors='replace')
    started = re.search(r'Log file created at: (\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)', log)
    first = re.search(r'^E(\d{4} \d\d:\d\d:\d\d\.\d+).*sensor input queue overflow:', log, re.M)
    age = None
    if first and started:
        t0 = datetime.strptime(started[1], '%Y/%m/%d %H:%M:%S')
        ts = datetime.strptime(str(t0.year) + first[1], '%Y%m%d %H:%M:%S.%f')
        if ts.month < t0.month:
            ts = ts.replace(year=t0.year+1)
        age = round((ts - t0).total_seconds(), 1)
    n = np.array([int(x) for x in re.findall(r'\[ mapping \]: In num: \d+ down (\d+)', log)])
    if len(n) == 0 or len(n) != metrics['updates']:
        raise ValueError('No point counts or incomplete logging')
    if not metrics['counts_reconcile'] or not metrics['player']['saved']:
        raise ValueError('Check sensor counts and SaveMap')
    return dict(run=folder.name, cpu=metrics['run']['cores'],
                received=metrics['received'], processed=metrics['worker'],
                lost_before_receiver=audit['dropped_before_receive'],
                lost_before_processing=audit['dropped_before_worker'],
                first_queue_overflow_approx_s_since_log_start=age,
                updates=metrics['updates'], zero_matches=metrics['zero_matches'],
                scan_points_p50_p90_max=np.percentile(n, [50, 90, 100]).round(1).tolist(),
                accepted_loops=metrics['active_loops'], gap_m=metrics['gap_m'],
                signed_height_m=metrics['dz_m'], player_late_p99_ms=metrics['player']['late_p99_ms'],
                player_late_max_ms=metrics['player']['late_max_ms'])


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python3 -B live_summary.py RUN [RUN ...]')
    print(json.dumps([summarize(d) for d in sys.argv[1:]], indent=2, allow_nan=False))

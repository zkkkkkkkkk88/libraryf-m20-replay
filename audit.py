"""Audit map tiles, the saved place index and point coordinates after replay."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
from mapio import read_pcd, map_path, scans
from metrics import digest, poses


def audit(folder, full=True):
    folder=Path(folder)
    root=map_path(folder)
    details=json.loads((folder/'metrics.json').read_text())
    old=details['poses_sha256']
    traj=poses(root/'places.bin')
    if old!=digest(root/'places.bin'):
        raise ValueError('Index changed')
    if details['pcd_sha256']!=digest(root/'global.pcd'):
        raise ValueError('Map changed')
    world=read_pcd(root/'global.pcd')
    if details['points']!=len(world) or details['poses']!=len(traj):
        raise ValueError('Output counts differ')
    result=dict(xyz_sha256=hashlib.sha256(world.tobytes()).hexdigest(),points=len(world))
    lines=(root/'index.txt').read_text().splitlines()
    split=lines.index('# functional points')
    ids=set()
    coords=set()
    n=0
    h=hashlib.sha256()
    for line in lines[1:split]:
        i,x,y,rel=line.split(maxsplit=3)
        if int(i) in ids or (int(x),int(y)) in coords:raise ValueError("Duplicate tile")
        if Path(rel).name!=i+'.pcd':raise ValueError('Tile id mismatch')
        ids.add(int(i))
        coords.add((int(x),int(y)))
        tile=root/(i+'.pcd')
        if not tile.exists():raise ValueError('Missing tile')
        if full:
            xyz=read_pcd(tile)
            if len(xyz)==0:raise ValueError("Empty tile")
            h.update(i.encode()+b'\0'+xyz.tobytes())
            n+=len(xyz)
    if not ids:raise ValueError('Empty map')
    if {p.name for p in root.glob('*.pcd')}!={str(i)+'.pcd' for i in ids}|{'global.pcd'}:
        raise ValueError('Index/directory mismatch')
    start=next(q for q in lines[split+1:] if q.startswith('start '))
    state=np.fromstring(start[6:],sep=' ')
    if len(state)!=7 or not np.isfinite(state).all() or abs(np.linalg.norm(state[3:])-1)>1.e-6:
        raise ValueError('Bad map start')
    result.update(tiles=len(ids),tile_points=n if full else None,tiles_sha256=h.hexdigest() if full else None,
                  pose_count=len(traj),start_distance_m=float(np.linalg.norm(state[:3]-traj[0,:3])))
    if (folder/'frames.bin').is_file():
        last=None
        count=0
        for i,ts,pose,pts in scans(folder,traj):
            if last is None:first=ts
            elif ts<=last:raise ValueError("Nonmonotonic keyframes")
            last=ts
            count+=len(pts)
        result.update(raw_points=count,first_stamp=first,last_stamp=last)
    txt=next((folder/'log').glob('*/details.*')).read_text(errors="replace")
    result.update(log_effect_samples=len(re.findall(r'\[ mapping \].*? effect num : (\d+)',txt)),
                  sync_queue_warnings=txt.count('synchronization queue overflow'),
                  dropped_before_worker=[int(a-b) for a,b in zip(details['received'],details['worker'])],
                  loop_trials=len(re.findall(r'aligning \d+ with \d+',txt)),
                  accepted_constraints=details['active_loops'],
                  coarse_rejected=txt.count('NDT below threshold'),
                  plane_rejected=txt.count('Weak plane support:'),
                  coast_s=sum(float(s) for s in re.findall(r'Coasting during IMU gap, seconds: ([0-9.eE+-]+)',txt)))
    if 'player' in details:
        player=details['player']
        if not player['saved']:raise ValueError("No confirmed SaveMap")
        result['dropped_before_receive']=[player['published'][key]-n for key,n in zip(['/LIDAR/POINTS','/IMU'],details['received'])]
    if not details['counts_reconcile']:raise ValueError('Input counts not reconciled')
    (folder/'audit.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs='+',type=Path)
    p.add_argument('--index-only',action='store_true')
    a=p.parse_args()
    for t in a.folders:
        r=audit(t,not a.index_only)
        print(t.name,r['tiles'],r['points'],r['tile_points'],r['xyz_sha256'][:14],round(r['coast_s'],3))

"""Read saved poses, count drops/corrections and validate map outputs."""
from pathlib import Path
import sys,re,math,struct,json,hashlib
import numpy as np

def digest(f):
    h=hashlib.sha256()
    with f.open("rb") as s:
        for a in iter(lambda:s.read(1024*1024),b""):h.update(a)
    return h.hexdigest()
def poses(p):
    b=p.read_bytes()
    magic,version,mark,n,fp=struct.unpack_from('<8sIIIQ',b)
    if (magic,version,mark)!=(b'LLMPLACE',1,0x01020304) or n<1 or len(b)!=28+n*4856:
        raise ValueError("unexpected places.bin")
    t=np.ndarray((n,7),dtype='<f8',buffer=b,offset=28,strides=(4856,8)).copy()
    if not np.isfinite(t).all() or np.max(abs(np.linalg.norm(t[:,3:],axis=1)-1))>1e-5:
        raise ValueError("invalid pose")
    return t
def metrics(folder):
    p=Path(folder)
    logfiles=list((p/'log').glob("*/details.*"))
    if len(logfiles)!=1:raise ValueError(f"{len(logfiles)} session logs")
    log=logfiles[0].read_text(errors='replace')
    con=(p/'console.txt').read_text(errors='replace')
    mp=p/'map' if (p/'map').exists() else p/'data/map'
    t=poses(mp/'places.bin')
    d=t[-1,:3]-t[0,:3]
    pairs=lambda pat,text:[int(i) for i in re.findall(pat,text)[-1]]
    rec=pairs(r'received (\d+)/(\d+)',con)
    seen=pairs(r'SLAM input: lidar=(\d+), imu=(\d+)',log)
    drops=sum(int(k) for k in re.findall(r'sensor input queue overflow: dropped (\d+)',log))
    matched=[int(k) for k in re.findall(r'\[ mapping \].*? effect num : (\d+)',log)]
    updates=int(re.findall(r'LIO updates (\d+)',con)[-1])
    lc=re.findall(r'loop outliers: (\d+)/(\d+)',log)
    active=int(lc[-1][1])-int(lc[-1][0]) if lc else 0
    pcd=mp/'global.pcd'
    with pcd.open('rb') as f: header=f.read(470).split(b'DATA ')[0]
    npt=int(re.search(rb'POINTS (\d+)',header)[1])
    gaps=np.linalg.norm(np.diff(t[:,:3],axis=0),axis=1)
    m=dict(poses=len(t),points=npt,gap_m=float(np.linalg.norm(d)),dz_m=float(d[2]),delta_xyz=d.tolist(),
       length_m=float(gaps.sum()),max_step_m=float(gaps.max(initial=0)),received=rec,worker=seen,
       dropped_after_receive=drops,counts_reconcile=(sum(rec)-sum(seen)==drops),updates=updates,
       zero_matches=matched.count(0),match_p5=int(np.percentile(matched,5)) if matched else None,
       active_loops=active,backward_rejected=log.count('lidar loop back, dt:')+log.count('Discard stale RoboSense'),
       overlaps_used=log.count('RoboSense overlap with new returns'),imu_issues=log.count('get abnormal dt:'),
       coast_count=log.count('Coasting during IMU gap'),sync_overflows=log.count('synchronization queue overflow'),
       pcd_sha256=digest(pcd),poses_sha256=digest(mp/'places.bin'),config_sha256=digest(p/'run.yaml'))
    for f in ['elapsed.txt','player.json','run.json']:
        if (p/f).exists():
            m[f.split('.')[0]] = json.loads((p/f).read_text())
    (p/'metrics.json').write_text(json.dumps(m,indent=2))
    return m

if __name__=="__main__":
    for f in sys.argv[1:]:
        m=metrics(f)
        print(Path(f).name, "poses %d pts %d end gap %.3f height %+.3f path %.1f maxstep %.2f"%tuple(m[k] for k in ['poses','points','gap_m','dz_m','length_m','max_step_m']))
        print("received/processed",m['received'],m['worker'],"updates/zero/loops",m['updates'],m['zero_matches'],m['active_loops'],"stale/overlap/coast",m["backward_rejected"],m['overlaps_used'],m['coast_count'],m.get('elapsed'))

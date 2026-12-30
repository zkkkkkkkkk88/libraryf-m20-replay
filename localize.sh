#!/usr/bin/env bash
# Run after sourcing ROS and the built Lightning-LM environment.
set -eo pipefail
exe=$1
map=$2
bag=$3
cfg=$4
out=$5
global=${6:-false}
cores=${7:-0,2,4,6}
test -x "$exe" && test -f "$map/places.bin" && test -f "$bag" && test -f "$cfg"
mkdir "$out"
cd "$out"
export ROS_LOG_DIR="$PWD/ros"
sha256sum "$map"/* > before.sha256
sha256sum "$exe" "$cfg" > inputs.sha256
/usr/bin/time -o elapsed.txt -f '{"wall":%e,"rss_kib":%M,"user":%U,"sys":%S}' taskset -c "$cores" "$exe" \
    --config "$cfg" --map_path "$map" --input_bag "$bag" --console=plain \
    --trajectory "$PWD/accepted.tum" --global_init="$global" >console.txt 2>&1 || { tail -7 console.txt; exit 1; }
sha256sum "$map"/* > after.sha256
cmp before.sha256 after.sha256
python3 - <<'PY'
import numpy as np, json
from pathlib import Path
t=np.loadtxt('accepted.tum',ndmin=2)
if t.shape[1]!=8 or not np.isfinite(t).all() or len(t)<2:raise ValueError('invalid or empty pose file')
norms=np.linalg.norm(t[:,4:],axis=1)
if np.max(abs(norms-1))>2e-5:raise ValueError('bad quaternion')
d=np.diff(t[:,0]); dt=t[-1,0]-t[0,0]
result=dict(samples=len(t),start=float(t[0,0]),duration_s=float(dt),max_interval_s=float(d.max()),
            non_increasing=int((d<=0).sum()),gap_m=float(np.linalg.norm(t[-1,1:4]-t[0,1:4])),
            max_step_m=float(np.linalg.norm(np.diff(t[:,1:4],axis=0),axis=1).max()),
            unchanged_map=True,elapsed=json.loads(Path('elapsed.txt').read_text()))
print(Path.cwd().name,result)
Path('metrics.json').write_text(json.dumps(result,indent=2))
PY

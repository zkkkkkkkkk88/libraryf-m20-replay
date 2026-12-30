"""Audit all fields of the static tile clouds from two unmodified output maps."""
from pathlib import Path
import sys,struct,json,hashlib
import numpy as np
from mapio import map_path,lzf_decode
from metrics import digest

def tile(path):
    with path.open("rb") as f:
        headers={}
        for _ in range(32):
            line=f.readline(512).decode("ascii").strip().split()
            if not line:break
            headers[line[0]]=line[1:]
            if line[0]=="DATA":break
        assert headers["FIELDS"]==["x","y","z","intensity","timestamp"]
        assert headers["DATA"]==["binary_compressed"] and headers["SIZE"]==["4"]*4+["8"]
        n=int(headers["POINTS"][0])
        size,raw=struct.unpack('<II',f.read(8))
        assert raw==24*n and raw<=1<<30
        data=lzf_decode(f.read(size),raw)
        assert not f.read(1)
    a=np.frombuffer(data,dtype='<f4',count=4*n)
    t=np.frombuffer(data,dtype='<f8',count=n,offset=16*n)
    return dict(n=n,nonfinite_xyzi=int(np.count_nonzero(~np.isfinite(a))),
                nonfinite_t=int(np.count_nonzero(~np.isfinite(t))),
                sha256=hashlib.sha256(data).hexdigest())

def compare(d1,d2):
    paths=[map_path(d) for d in [d1,d2]]
    name=lambda root: sorted(p.name for p in root.glob('*.pcd') if p.stem.isdigit())
    keys=name(paths[0])
    assert len(keys)>0 and keys==name(paths[1])
    out={k:[tile(root/k) for root in paths] for k in keys}
    ok=all(x==y and not x['nonfinite_xyzi'] and not x['nonfinite_t'] for x,y in out.values())
    files={k:[digest(p/k) for p in paths] for k in ['global.pcd','places.bin']}
    files['frames.bin']=[digest(p/'frames.bin') for p in [d1,d2]]
    return dict(all_tiles_finite_and_identical=ok,files_identical=all(x==y for x,y in files.values()),
                tiles=out,files=files)
if __name__=='__main__':
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))


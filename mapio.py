"""Read Lightning-LM output from a completed trial. No writes to the supplied map.

The PCD contains the voxelized world map. The optional probe contains individual
scans, before final voxelization, with their actual optimized poses. Never align
one pass of a route to the other inside the evaluator.
"""
import argparse
from pathlib import Path
import struct
import hashlib
import ctypes
import ctypes.util
import json
import numpy as np
from scipy.spatial.transform import Rotation
from metrics import poses


def lzf_decode(compressed,nbytes):
    # Ubuntu PCL 1.12. A small, portable reference decoder is used elsewhere.
    path=ctypes.util.find_library('pcl_io')
    if path:
        try:
            fn=getattr(ctypes.CDLL(path),'_ZN3pcl13lzfDecompressEPKvjPvj')
            fn.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_void_p,ctypes.c_uint]
            fn.restype=ctypes.c_uint
            buf=ctypes.create_string_buffer(nbytes)
            if fn(compressed,len(compressed),buf,nbytes)!=nbytes:
                raise ValueError('PCL decompression failed')
            return buf.raw
        except (OSError, AttributeError):
            pass
    i=0
    data=bytearray()
    while i<len(compressed):
        code=compressed[i]
        i+=1
        if code<32:
            data.extend(compressed[i:i+code+1])
            i+=code+1
        else:
            length=code>>5
            if length==7:
                length+=compressed[i]
                i+=1
            length+=2
            dist=((code&31)<<8)+compressed[i]+1
            i+=1
            if dist>len(data):raise ValueError('bad LZF back reference')
            begin=len(data)-dist
            if length<=dist:data.extend(data[begin:begin+length])
            else:data.extend((data[begin:]*(1+length//dist))[:length])
        if len(data)>nbytes:raise ValueError('bad LZF length')
    if len(data)!=nbytes or i!=len(compressed):raise ValueError('LZF size mismatch')
    return data


def read_pcd(path):
    h={}
    with path.open('rb') as f:
        for _ in range(32):
            line=f.readline(1024).decode("ascii").strip().split()
            if not line or line[0].startswith('#'):continue
            h[line[0]]=line[1:]
            if line[0]=='DATA':break
        if h['FIELDS'][:3]!=['x','y','z'] or h['TYPE'][:3]!=['F']*3 or h['SIZE'][:3]!=['4']*3:
            raise ValueError("Need float32 xyz in first three fields")
        if h['DATA']!=['binary_compressed'] or set(h['COUNT'])!={'1'}:
            raise ValueError("Need PCL binary_compressed format")
        n=int(h['POINTS'][0])
        size,raw=struct.unpack('<II',f.read(8))
        if raw!=n*sum(map(int,h['SIZE'])) or raw>1<<30 or size>1<<30:raise ValueError("Bad point count")
        compressed=f.read(size)
        if len(compressed)!=size or f.read(1):raise ValueError("PCD length mismatch")
        b=lzf_decode(compressed,raw)
        xyz=np.frombuffer(b,dtype='<f4',count=n*3).reshape(3,n).T.copy()
        if not np.isfinite(xyz).all():raise ValueError("Non-finite world points")
        return xyz


def map_path(folder):
    return folder/'map' if (folder/'map').is_dir() else folder/'data'/'map'


def scans(folder,traj=None):
    from_disk=poses(map_path(folder)/'places.bin') if traj is None else traj
    with (folder/'frames.bin').open('rb') as f:
        for i,pose in enumerate(from_disk):
            h=np.fromfile(f,dtype='<f8',count=9)
            if h.size!=9 or not np.isfinite(h).all() or not 0<h[0]<5e6 or h[0]!=int(h[0]):
                raise ValueError('Invalid keyframe')
            if not np.allclose(pose[:3],h[2:5],rtol=0,atol=1e-7) or abs(abs(pose[3:]@h[5:])-1)>1e-8:
                raise ValueError('Pose discrepancy at frame '+str(i))
            n=int(h[0])
            points=np.fromfile(f,dtype='<f4',count=n*3).reshape(n,3)
            if not np.isfinite(points).all():raise ValueError('Non-finite raw return')
            yield i,h[1],pose,points
        if f.read(1):raise ValueError('Unindexed keyframe data')


def world(pose,body):
    return (Rotation.from_quat(pose[3:]).apply(body)+pose[:3]).astype(np.float32)


def inspect(folder,out=None,thin=0):
    root=map_path(folder)
    traj=poses(root/'places.bin')
    xyz=read_pcd(root/'global.pcd')
    arrays={'xyz':xyz,'pose':traj}
    report={'map_xyz_sha256':hashlib.sha256(xyz.tobytes()).hexdigest(),
            'points':len(xyz),'keyframes':len(traj),'bounds':np.percentile(xyz,[0,1,99,100],axis=0).tolist()}
    if (folder/'frames.bin').is_file():
        frames=[]
        selected=[]
        at=[]
        n=0
        for i,ts,pose,body in scans(folder,traj):
            at.append(ts)
            n+=len(body)
            if thin>0:
                sub=body[::thin]
                frames.append(np.full(len(sub),i,dtype=np.int32))
                selected.append(world(pose,sub))
        if np.any(np.diff(at)<=0): raise ValueError("Keyframe timestamps not increasing")
        report.update(raw_points=n,first_stamp=at[0],last_stamp=at[-1])
        arrays['stamp']=np.array(at)
        if thin>0:
            arrays.update(raw_xyz=np.concatenate(selected),raw_index=np.concatenate(frames))
    if out:
        out.mkdir(exist_ok=True,parents=True)
        np.savez(out/(folder.name+'.npz'),**arrays)
        (out/(folder.name+'.json')).write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials",nargs='+',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--thin',type=int,default=0,help="optional raw point stride, use 1 for every point")
    a=p.parse_args()
    for t in a.trials:
        r=inspect(t,a.out,a.thin)
        print(t.name,r['points'],r['keyframes'],r['map_xyz_sha256'][:16],r.get('raw_points'),np.round(r['bounds'][1:3],1).tolist())

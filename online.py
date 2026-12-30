"""Isolated, real-time M20 CDR replay. Never connects to robot hardware.
Source the build environment. Use only on local recordings, in an unused ROS domain.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import numpy as np
import rclpy
from rclpy.qos import QoSProfile
try:
    from rclpy.qos import ReliabilityPolicy
except ImportError:
    from rclpy.qos import QoSReliabilityPolicy as ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2
from lightning.srv import SaveMap
from metrics import metrics, digest


def replay(args):
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not 1 <= int(os.environ.get("ROS_DOMAIN_ID","0")) <= 101:
        raise ValueError("Choose a private, unused local ROS domain first")
    xml=Path(os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'])
    if '127.0.0.1' not in xml.read_text() or '<useBuiltinTransports>false' not in xml.read_text():
        raise ValueError('Use the M20 replay kit loopback.xml')
    out=args.out.resolve()
    bag=args.bag.resolve()
    exe=args.exe.resolve()
    raw=args.config.read_text()
    if not exe.is_file() or not bag.is_file() or out.exists():
        raise ValueError("Executable and bag must exist, output must be new")
    out.mkdir(parents=True)
    prefix="/field_replay_"+str(os.getpid())
    stream={'/LIDAR/POINTS':(prefix+'/points',PointCloud2,16),'/IMU':(prefix+'/imu',Imu,1000)}
    for topic,(dest,_,_) in stream.items():
        if topic not in raw:raise ValueError('Need the M20 preset')
        raw=raw.replace(': '+topic,': '+dest)
    raw=raw.replace('livox_lidar_topic: /livox/lidar','livox_lidar_topic: '+prefix+'/unused').replace('with_ui: true','with_ui: false')
    raw=re.sub(r'skip_lidar_num: \d+',f'skip_lidar_num: {args.skip}',raw)
    if args.reliable:raw=raw.replace("sensor_qos: best_effort","sensor_qos: reliable")
    cfg=out/'run.yaml'
    cfg.write_text(raw)
    env=os.environ.copy()
    env.update(ROS_LOG_DIR=str(out/'ros'),LLM_DIAG_KEYFRAMES=str(out/'frames.bin'))
    test=dict(exe=exe.name,exe_sha256=digest(exe),config_sha256=digest(cfg),bag=bag.name,cores=args.cpus,
              skip=args.skip,domain=env["ROS_DOMAIN_ID"],reliable=args.reliable)
    lib=exe.parent/'liblightning.libs.so'
    if lib.is_file(): test["lib_sha256"]=digest(lib)
    (out/'run.json').write_text(json.dumps(test,indent=2))
    rclpy.init(args=[])
    node=rclpy.create_node('m20_test_player_'+str(os.getpid()))
    playback=None
    saved=False
    console=(out/'console.txt').open('wb')
    fifo=queue.Queue(600)
    def feed():
        try:
            db=sqlite3.connect(bag.as_uri()+'?mode=ro&immutable=1',uri=True)
            names=dict(db.execute("select id,name from topics"))
            if not all(x in names.values() for x in stream):raise ValueError("missing sensor stream")
            # Only the two native inputs are passed through, never reference transforms.
            for idx,ts,data in db.execute("SELECT topic_id,timestamp,data FROM messages ORDER BY timestamp,id"):
                if names[idx] in stream:fifo.put((names[idx],ts,data))
            db.close()
        except Exception as ex:
            fifo.put(ex)
        finally:
            fifo.put(None)
    try:
        qos=ReliabilityPolicy.RELIABLE if args.reliable else ReliabilityPolicy.BEST_EFFORT
        pubs={k:node.create_publisher(T,topic,QoSProfile(depth=d,reliability=qos)) for k,(topic,T,d) in stream.items()}
        service=node.create_client(SaveMap,"/lightning/save_map")
        if service.wait_for_service(timeout_sec=1.0):raise RuntimeError("Occupied domain")
        cmd=['taskset','-c',args.cpus,str(exe),'--config',str(cfg),'--console=plain']
        if not args.headless_only:cmd+=['--rviz']
        playback=subprocess.Popen(cmd,cwd=out,env=env,stdin=subprocess.DEVNULL,stdout=console,stderr=subprocess.STDOUT)
        threading.Thread(target=feed,daemon=True).start()
        def single_mapper():
            nodes=node.get_node_names_and_namespaces()
            if not (sum(name=="lightning_slam" for name,_ in nodes)==1 and
                    all(p.get_subscription_count()==1 for p in pubs.values()) and
                    all(node.count_publishers(s[0])==1 for s in stream.values())):
                raise RuntimeError("Test domain is not isolated")
        deadline=time.monotonic()+40
        while not service.service_is_ready() or not all(p.get_subscription_count()==1 for p in pubs.values()):
            if time.monotonic()>deadline or playback.poll() is not None:raise RuntimeError("mapper unavailable")
            time.sleep(.10)
        time.sleep(.6)
        single_mapper()
        started=None
        jitter=[]
        count={k:0 for k in pubs}
        report=-30
        while True:
            item=fifo.get(timeout=90)
            if item is None:break
            if isinstance(item,Exception):raise item
            k,ts,data=item
            if started is None:
                first=ts
                started=time.monotonic_ns()+400000000
            target=started+ts-first
            delay=(target-time.monotonic_ns())*1e-9
            if delay>0:time.sleep(delay)
            jitter.append((time.monotonic_ns()-target)*1e-6)
            pubs[k].publish(data)
            count[k]+=1
            duration=(ts-first)*1e-9
            if duration-report>=30:
                print(round(duration,1),count,flush=True)
                if playback.poll() is not None:raise RuntimeError("mapper exited early")
                report=duration
        wall=(time.monotonic_ns()-started)*1e-9
        stats=dict(duration=duration,wall_s=wall,published=count,late_p99_ms=float(np.percentile(jitter,99)),
                   late_max_ms=max(jitter),saved=False)
        (out/'player.json').write_text(json.dumps(stats,indent=2))
        time.sleep(3)
        single_mapper()
        request=SaveMap.Request()
        request.map_id='map'
        future=service.call_async(request)
        rclpy.spin_until_future_complete(node,future,timeout_sec=240.)
        if not future.done() or future.result().response!=0:raise RuntimeError('map service did not confirm success')
        saved=True
        stats['saved']=True
        (out/'player.json').write_text(json.dumps(stats,indent=2))
        print(stats,flush=True)
    finally:
        if playback and playback.poll() is None:
            playback.send_signal(signal.SIGINT)
            try:playback.wait(timeout=70)
            except subprocess.TimeoutExpired:
                playback.kill()
                playback.wait()
        console.close()
        node.destroy_node()
        rclpy.shutdown()
    if not saved or playback.returncode:raise RuntimeError("mapper did not shut down normally")
    result=metrics(out)
    print({k:result[k] for k in ('received','worker','updates','zero_matches','active_loops','gap_m','dz_m')})
    if result['received']!=list(count.values()) or result['worker']!=result['received']:
        print('WARNING: received and processed counts differ from published counts',file=sys.stderr)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('bag','exe','config','out'):parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--cpus',default='0,2,4,6')
    parser.add_argument('--skip',type=int,default=2)
    parser.add_argument('--reliable',action='store_true')
    parser.add_argument('--headless-only',action='store_true')
    replay(parser.parse_args())

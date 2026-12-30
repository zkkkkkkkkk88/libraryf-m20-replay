# M20 LibraryF 主楼轮廓与弯道回环复测

[云深处开源悬赏 3](https://developer.deeprobotics.cn/community/t/3-15-000-libraryf/338) 的离线申请材料。请求在未参与开发的实机数据上复测。基于 [Lightning-LM 9eb9f938](https://github.com/DeepRoboticsLab/lightning-lm-deep-robotics/tree/9eb9f9381ca5aea8d3d0008a3ca94e6265c9ecbf)，代码与测试由 AI 辅助完成。两版都在运行配置中设 `skip_lidar_num=2`、关闭界面，约 10 Hz 的雷达输入对应约 5 Hz 激光校正。直接运行仓库默认值 0 会改变实验条件。

**请先复现 [verify37 建图补丁](candidates/verify37.patch)。** 主楼和弯道来自同一张保存地图。两次全量运行均处理 11,098 帧雷达、213,167 条 IMU，得到 690 个关键帧、34 个完整回环。两次整图和 14 个地图分块逐字节相同。没有手工修形、分趟配准或事后调平。

| LibraryF 同视角测量 | 上游 9eb9f938 | verify37 |
|---|---:|---:|
| 主楼分段轮廓四角偏离直角的 RMS | 3.685° | 0.307° |
| 最长边与最短边的比值 | 1.1152 | 1.0138 |
| 上方弯道两趟共同格 | 127 | 1,554 |
| 弯道绝对高差中位数 / P90 | 重叠范围不足，未评分 | 1.03 / 3.48 厘米 |
| 西段 / 回程末段绝对高差 P90 | 重叠范围不足，未评分 | 3.99 / 4.36 厘米 |

## 同一张地图的两处对照

![主楼同尺度俯视，分段拟合](figures/03-outline.png)

主楼使用地图坐标 Z 为 2 至 14 米的点，将南北两翼与中间退台分开。按每米一票独立拟合两翼和长墙。高度改为 1 至 18 米、4 至 12 米，分段角偏差分别为 0.337° 和 0.279°。算法使用立面方向先验，这项角度测量无法单独证明建筑尺寸正确。南墙当作整条直线时支撑跨度为 66.7%，未达到本地 75% 的诊断条件，所以两版[整墙读数](figures/01-main-building.png)都保留为证据不足。西北角两趟复访的 X 向差值中位数约 +17.3 厘米，仍有局部残差。

![上方弯道两次经过的同位置剖面](figures/02-upper-bend.png)

弯道在录包第 122–186 秒、752–821 秒取近地观测。沿原地图坐标划分 0.5 米网格，每趟至少有 5 点才比较格内高度中位数。新版仍有 34 格高差超过 10 厘米，最大单格 44.5 厘米。侧视图保留非共同区域，另附[两趟覆盖和共同格高差](figures/05-bend-xy.png)。没有把重叠范围不足的上游结果折算为改善百分比。

## 主要改动

- 前端处理扫描跨帧重叠、陀螺仪积分和惯导间断，保留六自由度与原外参。M20 的点采样、滤波、陀螺仪噪声及回环检查间隔等配置有改动，见[上游运行配置](results/lib-ref/run.yaml)和[候选运行配置](results/lib-37/run.yaml)。
- 回环先检查立体结构的水平位移与航向，再检查局部平面及匹配支撑。用相对路面约束和惯导倾角控制高差，允许坡度变化。可靠回环与姿态分歧较大时局部降低倾角权重。结合重复立面约束和多方向的远处结构检查，限制不合理的姿态修正。
- 运行时未按 LibraryF 的时刻、场地坐标、角点或边长写入目标轨迹。评分脚本中的时间窗和取样区域只用于复测。[评分方法](library_eval.py)注明了参考的[时间窗与近地取样](https://github.com/YuGieGie/lightning-lm-deep-robotics/releases/tag/libraryf-ba7d307893d1-retest)和[墙体范围](https://github.com/BryceWinston/libraryf-loop-study/blob/19ff086e787e8f16b747d2b453bfacb34d75dba0/library-compare.json)。

## 复现 LibraryF

环境为 WSL 下的 Ubuntu 22.04 x86-64、ROS 2 Humble、PCL 1.12、Release、Python 3.10、NumPy、SciPy。按[上游文档](https://github.com/DeepRoboticsLab/lightning-lm-deep-robotics/blob/9eb9f9381ca5aea8d3d0008a3ca94e6265c9ecbf/README.md)准备编译依赖，另需 Git、GNU time、taskset、tar 和 unzip。链接时本机出现过 OpenCV 相关的 libtbb.so.2 与 libtbb.so.12 潜在冲突警告，编译及回放完成。实机平台依赖仍需复核。

从[官方 M20 数据入口](https://developer.deeprobotics.cn/docs/m20/examples/sdk-dev/perception-algorithm-example/)准备 LibraryF，从[官方室外复现材料](https://drive.google.com/drive/folders/1VJfzw4fBwy1AxBRRZuZHpM9jYuW4CPUp)准备 Field 数据和 kit/loopback.xml。只在离线测试机、未占用的 ROS 域和本机回环网络下使用。不要连接实机控制系统。以下在本仓库根目录的同一 Bash 会话运行。将三个输入路径及 CPU 编号换成本机实际值。工作目录自动新建，原始数据不写入仓库。

```bash
set -eo pipefail
HERE="$PWD"
LIBRARY=/absolute/path/to/libraryf_0.db3
FIELD=/absolute/path/to/field_0.db3
PROFILE=/absolute/path/to/kit/loopback.xml
WORK=$(mktemp -d "$HOME/m20-test.XXXXXXXX")
REPO="$WORK/upstream"
OUT="$WORK/run"
BASE=9eb9f9381ca5aea8d3d0008a3ca94e6265c9ecbf
CORES=0,2,4,6
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
export ROS_LOCALHOST_ONLY=1 FASTRTPS_DEFAULT_PROFILES_FILE="$PROFILE"
export CMAKE_BUILD_PARALLEL_LEVEL=2
sha256sum -c SHA256SUMS
git clone https://github.com/DeepRoboticsLab/lightning-lm-deep-robotics.git "$REPO"
git -C "$REPO" cat-file -e "$BASE^{commit}"
python3 -B -m unittest library_eval_test
bash replay_pair.sh "$REPO" "$LIBRARY" "$OUT" candidates/verify37.patch "$CORES" 2
python3 -B outline_check.py "$OUT/reference" "$OUT/candidate" > "$OUT/outline.json"
python3 -B facade_check.py "$OUT/reference" "$OUT/candidate" > "$OUT/facade.json"
python3 -B return_check.py "$OUT/reference" "$OUT/candidate" > "$OUT/return.json"
(
  cd "$OUT/src-candidate"
  source /opt/ros/humble/setup.bash
  source scripts/setup.bash
  bash "$HERE/verify_regressions.sh"
)
```

[replay_pair.sh](replay_pair.sh) 从指定提交分别归档原版与试验版，只对后者执行 git apply。两边都用 [observe.py](observe.py) 在地图保存后记录关键帧点和姿态用于评分。脚本会核对原始 db3 的 SHA-256，编译并运行两个版本，输出原始地图、frames.bin、运行配置、日志与 geometry.json。复测重复性可用新的 OUT 再跑一次，然后将两次 candidate 目录分别传给 compare_replays.py 和 tiles_check.py。本次本机重复测试使用相同的已编译程序，逻辑核分别为 0,2,4,6 和 1,3,9,11。

## Field 原速回放

```bash
bash replay_live.sh "$OUT/src-candidate" "$FIELD" "$PROFILE" "$WORK/field-one" 7 89
bash replay_live.sh "$OUT/src-candidate" "$FIELD" "$PROFILE" "$WORK/field-four" "$CORES" 90
python3 -B live_summary.py "$WORK/field-one" "$WORK/field-four"
python3 -B compare_replays.py "$WORK/field-one" "$WORK/field-four"
```

verify37 的单核、四核两次原速回放各约 357 秒。每次发出并处理 3,575 帧雷达、71,464 条 IMU，完成 1,785 次校正和 2 次回环。两次的 245 个关键帧观测、整图哈希一致。录包参与过开发，不能代替陌生环境的实机数据。

## 可选的同图重载定位

[adaptive39](candidates/adaptive39.patch) 是独立的完整补丁。相对 verify37 仅改动 lidar_loc.cc，限制相对于里程计预测的水平修正，并在多方向结构支持时允许更快恢复。**两份补丁不要叠加。** 这里重用 verify37 的地图和运行配置，未用 adaptive39 另做全套建图或 Field 测试。

```bash
mkdir "$WORK/src39"
git -C "$REPO" archive "$BASE" | tar -xf - -C "$WORK/src39"
(
  cd "$WORK/src39"
  git apply --check "$HERE/candidates/adaptive39.patch"
  git apply "$HERE/candidates/adaptive39.patch"
  python3 -B "$HERE/observe.py" "$PWD"
  source /opt/ros/humble/setup.bash
  bash scripts/build.sh
)
for n in 37 39; do (
  src="$OUT/src-candidate"
  if [ "$n" = 39 ]; then src="$WORK/src39"; fi
  cd "$src"
  source /opt/ros/humble/setup.bash
  source scripts/setup.bash
  export ROS_DOMAIN_ID=91
  bash "$HERE/localize.sh" "$PWD/install/lightning/lib/lightning/run_loc_offline" \
    "$OUT/candidate/map" "$LIBRARY" "$OUT/candidate/run.yaml" "$WORK/reload$n" false "$CORES"
  python3 -B "$HERE/check_reload.py" "$OUT/candidate" "$WORK/reload$n" > "$WORK/check$n.json"
); done
```

建图与定位使用同一录包，690 个关键帧中 621 个与定位输出时间戳完全相同，未插值或重新对齐。39 版位置差 P90 为 12.69 厘米，最大 0.925 米。37 版最大差较小，约 0.792 米，但相邻输出曾在 0.20 秒内变化 1.40 米。39 版限制了这类跳动。稀疏区的跨时段点云支持仍弱，初次匹配的 NDT 分数也不能代表修正后的置信度。以上仅反映同源估计的一致性，不能据此确定绝对定位误差。

## 请求实机复测

请重点验证未见场景的建图连续性、板端算力和消息积压、坡路与退台附近的误闭环、地图重载后经过稀疏区域时的位置跳动。尚未在机器人上验证。两套录包均无独立测绘真值。

[分段结果](results/outline.json) · [复访检查](results/facade.json) · [上游评分](results/lib-ref.json) · [建图评分](results/lib-37.json) · [重复性](results/repeat37.json) · [分块](results/tiles37.json) · [Field](results/field-37.json) · [重载定位](results/reloaded39.json)

源代码按 [BSD-3-Clause](LICENSE.txt) 发布，保留上游版权声明。仓库不分发原始录包、第三方依赖、地图、逐帧轨迹或编译产物。

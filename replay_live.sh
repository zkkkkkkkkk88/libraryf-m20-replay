#!/usr/bin/env bash
# Local M20 Field replay. Supply the organizer's loopback-only Fast DDS profile.
# Usage: bash replay_live.sh BUILT_TREE FIELD_DB3 LOOPBACK_XML NEW_DIR [CORE] [DOMAIN]
set -eo pipefail
if (( $# < 4 || $# > 6 )); then head -3 "$0"; exit 2; fi
here=$(cd "$(dirname "$0")"; pwd)
src=$(realpath "$1")
bag=$(realpath "$2")
profile=$(realpath "$3")
out=$(realpath -m "$4")
core=${5:-7}
domain=${6:-96}
test ! -e "$out" && test -d "$src" && test -f "$profile" || exit 3
echo "c055ac9532bcfda4afc98306590d3d73b5f53c6c048ef8cf5fd7bdd3bdc2cd99  $bag" | sha256sum -c -
cd "$src"
source /opt/ros/humble/setup.bash
source scripts/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="$domain" FASTRTPS_DEFAULT_PROFILES_FILE="$profile"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
python3 -B "$here/online.py" --bag "$bag" --exe "$src/install/lightning/lib/lightning/run_slam_online" \
    --config "$src/config/m20_pro.yaml" --out "$out" --cpus "$core" --skip 2
python3 -B "$here/audit.py" "$out"
python3 -B "$here/live_summary.py" "$out"

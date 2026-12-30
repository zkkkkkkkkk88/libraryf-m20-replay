#!/usr/bin/env bash
# Reproduce two offline runs. Run in a prepared Ubuntu 22.04/ROS Humble shell.
# Usage: bash replay_pair.sh REPO BAG.db3 NEW_DIRECTORY [PATCH] [CPU_LIST] [SKIP]
set -eo pipefail
if (( $# < 3 || $# > 6 )); then head -3 "$0"; exit 2; fi
base=9eb9f9381ca5aea8d3d0008a3ca94e6265c9ecbf
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$1")
bag=$(realpath "$2")
out=$(realpath -m "$3")
patch=$(realpath "${4:-$here/candidates/verify37.patch}")
cpus=${5:-0,2,4,6}
skip=${6:-2}
case "$skip" in 1|2) ;; *) echo "Use 1 for 10 Hz or 2 for 5 Hz" >&2; exit 2 ;; esac
test -f "$patch" && test -f "$bag" && test -e /opt/ros/humble/setup.bash || exit 3
git -C "$repo" cat-file -e "$base^{commit}"
if test -e "$out"; then echo "Output must be new" >&2; exit 4; fi
mkdir -p "$out"
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=89
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
sha256sum "$bag" "$patch" > "$out/input.sha256"
case $(cut -c1-64 "$out/input.sha256" | head -1) in
    2d94aebf7d43c017c54a88d80d1420b68a8a0a9e542e912e8ef21fccfe9834a0) kind=library;;
    c055ac9532bcfda4afc98306590d3d73b5f53c6c048ef8cf5fd7bdd3bdc2cd99) kind=field;;
    *) echo "Expected the complete public LibraryF or M20 field database" >&2; exit 5;;
esac
for version in reference candidate; do (
    src="$out/src-$version"
    run="$out/$version"
    mkdir "$src" "$run"
    git -C "$repo" archive "$base" | tar -x -C "$src"
    cd "$src"
    if test "$version" = candidate; then git apply --check "$patch"; git apply "$patch"; fi
    python3 -B "$here/observe.py" "$src"
    source /opt/ros/humble/setup.bash
    bash scripts/build.sh > "$out/build-$version.log" 2>&1
    source scripts/setup.bash
    exe="$src/install/lightning/lib/lightning/run_slam_offline"
    export ROS_LOG_DIR="$run/ros" LLM_DIAG_KEYFRAMES="$run/frames.bin"
    cd "$run"
    sed -e 's/^  with_ui: true/  with_ui: false/' -e "s/skip_lidar_num: 0/skip_lidar_num: $skip/" "$src/config/m20_pro.yaml" > run.yaml
    grep -q "^  skip_lidar_num: $skip$" run.yaml
    sha256sum "$exe" "$src/install/lightning/lib/liblightning.libs.so" run.yaml > release.sha256
    /usr/bin/time -o elapsed.txt -f '{"wall":%e,"rss_kib":%M,"user":%U,"sys":%S}' \
        taskset -c "$cpus" "$exe" --config "$run/run.yaml" --input_bag "$bag" \
        --map_path "$run/map" --console=plain > console.txt 2>&1
    python3 -B "$here/metrics.py" "$run"
    python3 -B "$here/audit.py" "$run"
); done
if test "$kind" = library; then
    python3 -B "$here/library_eval.py" "$out/reference" "$out/candidate" --out "$out/geometry.json"
fi

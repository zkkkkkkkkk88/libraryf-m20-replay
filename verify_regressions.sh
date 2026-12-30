#!/bin/bash
# From a built and sourced Lightning-LM checkout, outside live operation.
set -eo pipefail
here=$(cd "$(dirname "$0")";pwd)
flags=build/lightning/src/CMakeFiles/lightning.libs.dir/flags.make
mapfile -t includes < <(sed -n -e 's/^CXX_INCLUDES = //p' "$flags" | tr ' ' '\n' |grep -v '^$')
d=$(mktemp -d)
trap 'rm -f "$d/check"; rmdir "$d"' EXIT
for unit in verify_backend_test verify_far_test layer_test geometry_test centroid_test;do
  g++ -std=c++17 -fPIC -O1 -fopenmp -DPCL_NO_PRECOMPILE "${includes[@]}" "$here/$unit.cc" \
      -L"$PWD/install/lightning/lib" -llightning.libs -lmiao.core -lmiao.utils -lpcl_common -lglog -ltbb -o "$d/check"
  "$d/check"
done

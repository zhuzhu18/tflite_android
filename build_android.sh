#!/usr/bin/env bash

ANDROID_NDK_HOME="${ANDROID_NDK}"

build_dir="build_dir"

if [ ! -d ${build_dir} ];then
  mkdir -p ${build_dir}
fi

cd ${build_dir}
rm -rf *

# 执行 CMake 配置
echo "Configuring CMake for Android..."

cmake -DCMAKE_SYSTEM_NAME=Android \
      -DCMAKE_ANDROID_ARCH_ABI=arm64-v8a \
      -DCMAKE_ANDROID_NDK=$ANDROID_NDK_HOME \
      -DCMAKE_ANDROID_STL_TYPE=c++_shared \
      -DCMAKE_BUILD_TYPE=Release \
      -DANDROID=ON \
      ..
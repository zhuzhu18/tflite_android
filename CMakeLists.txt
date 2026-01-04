cmake_minimum_required(VERSION 3.31)
project(tflite_android C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
if(ANDROID)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++")
    set(ANDROID_STL_LIBRARIES
        libc++_shared.so
        libc++.so
    )
endif()

add_executable(tflite_android main_gpu.cpp)
target_include_directories(tflite_android PUBLIC include)

target_link_libraries(tflite_android
        ${ANDROID_STL_LIBRARIES}
        tensorflowlite
        tensorflowlite_gpu_delegate
)
target_link_directories(tflite_android PRIVATE lib)
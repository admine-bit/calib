cmake_minimum_required(VERSION 3.10)
project(CircleGridCalibration)

set(CMAKE_CXX_STANDARD 17)

# 查找OpenCV
find_package(OpenCV REQUIRED)

# 添加可执行文件
add_executable(circle_calibration main.cpp)

# 链接OpenCV库
target_link_libraries(circle_calibration ${OpenCV_LIBS})

# 添加文件系统库
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_link_libraries(circle_calibration stdc++fs)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # Windows下可能需要特殊处理
endif()
cmake_minimum_required(VERSION 3.10)

project(clpr_cpp_demo)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc freetype)

set(RKNN_API_INCLUDE_DIR "" CACHE PATH "Path to RKNN C API include directory")
set(RKNNRT_LIB "/usr/lib/librknnrt.so" CACHE FILEPATH "Path to librknnrt.so")

if(NOT RKNN_API_INCLUDE_DIR)
  message(FATAL_ERROR "Please set RKNN_API_INCLUDE_DIR to the RKNN C API include directory.")
endif()

if(NOT EXISTS "${RKNNRT_LIB}")
  message(FATAL_ERROR "RKNNRT_LIB does not exist: ${RKNNRT_LIB}")
endif()

add_executable(clpr_smoke main.cpp)

target_include_directories(clpr_smoke PRIVATE ${OpenCV_INCLUDE_DIRS} ${RKNN_API_INCLUDE_DIR})

target_link_libraries(clpr_smoke PRIVATE ${OpenCV_LIBS} ${RKNNRT_LIB})

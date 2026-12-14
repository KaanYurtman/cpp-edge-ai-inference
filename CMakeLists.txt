cmake_minimum_required(VERSION 3.14)
project(EdgeInference)
set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)
set(ONNXRUNTIME_DIR "${CMAKE_SOURCE_DIR}/onnxruntime")

include_directories(${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_DIR}/include)
add_executable(edge_infer src/main.cpp)
target_link_libraries(edge_infer ${OpenCV_LIBS} ${ONNXRUNTIME_DIR}/lib/libonnxruntime.so)
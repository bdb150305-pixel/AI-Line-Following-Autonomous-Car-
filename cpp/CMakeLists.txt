cmake_minimum_required(VERSION 3.10)
project(line_follower_vision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

add_executable(vision_node
    src/main.cpp
)

target_include_directories(vision_node PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(vision_node PRIVATE
    ${OpenCV_LIBS}
    Threads::Threads
)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "8.0")
  target_link_libraries(vision_node PRIVATE stdc++fs)
endif()
